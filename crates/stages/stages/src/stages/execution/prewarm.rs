//! Loads the state that upcoming blocks read into memory, ahead of their execution.

use alloy_consensus::BlockHeader;
use reth_evm::{ConfigureEvm, Evm};
use reth_primitives_traits::{Block, NodePrimitives, RecoveredBlock};
use reth_provider::{ProviderResult, StateProviderBox};
use reth_revm::{database::StateProviderDatabase, db::State};
use std::{
    fmt,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc, Mutex, PoisonError,
    },
};
use tracing::*;

/// Number of blocks, per prewarm thread, that are handed out ahead of the block being executed.
const LOOKAHEAD_PER_THREAD: u64 = 4;

/// Prewarming of the execution stage.
///
/// The stage executes one block at a time and reads state one value at a time. A value that is
/// not in memory makes it wait for the disk, and with a state much larger than memory these waits
/// take most of the time, while the disk could serve many reads at once.
///
/// With prewarming, other threads execute the next blocks before the stage gets to them and throw
/// the results away, so that the state those blocks read is in memory by then. They execute on
/// the last committed state, which is the state at the start of the batch and not the state the
/// block will really run on. A transaction can take another path there and leave values unread,
/// which the stage then reads itself. Prewarming reads only, so it cannot change what the stage
/// writes.
#[derive(Clone)]
pub struct ExecutionPrewarm {
    /// Makes a provider of the last committed state.
    state: Arc<dyn Fn() -> ProviderResult<StateProviderBox> + Send + Sync>,
    /// Number of threads that execute upcoming blocks.
    threads: usize,
}

impl ExecutionPrewarm {
    /// Creates the prewarming settings. `state` makes a provider of the last committed state, and
    /// is called on the prewarm threads, once per block. Zero `threads` turn prewarming off.
    pub fn new(
        state: impl Fn() -> ProviderResult<StateProviderBox> + Send + Sync + 'static,
        threads: usize,
    ) -> Self {
        Self { state: Arc::new(state), threads }
    }

    /// Number of threads that execute upcoming blocks.
    pub(super) const fn threads(&self) -> usize {
        self.threads
    }

    /// How many blocks ahead of the one being executed blocks are handed out for prewarming.
    ///
    /// Far enough for a block to be done before the stage gets to it, and near enough for what it
    /// read to still be in memory then.
    pub(super) const fn lookahead(&self) -> u64 {
        self.threads as u64 * LOOKAHEAD_PER_THREAD
    }
}

impl fmt::Debug for ExecutionPrewarm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExecutionPrewarm").field("threads", &self.threads).finish_non_exhaustive()
    }
}

/// The blocks waiting for a prewarm thread.
pub(super) struct PrewarmQueue<B: Block> {
    blocks: Mutex<mpsc::Receiver<Arc<RecoveredBlock<B>>>>,
    /// Number of the block the stage is executing.
    executing: AtomicU64,
    /// Set when the stage is done with the batch.
    stop: AtomicBool,
    /// Number of blocks that were prewarmed.
    prewarmed: AtomicU64,
    /// Number of blocks that were not, because the stage got to them before a thread did.
    late: AtomicU64,
}

impl<B: Block> PrewarmQueue<B> {
    /// Creates the queue and the sender of its blocks.
    pub(super) fn new() -> (mpsc::Sender<Arc<RecoveredBlock<B>>>, Self) {
        let (sender, blocks) = mpsc::channel();
        let queue = Self {
            blocks: Mutex::new(blocks),
            executing: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            prewarmed: AtomicU64::new(0),
            late: AtomicU64::new(0),
        };
        (sender, queue)
    }

    /// Number of blocks that were prewarmed, and number of blocks that were not because the stage
    /// got to them before a thread did. Many late blocks mean too few threads.
    pub(super) fn stats(&self) -> (u64, u64) {
        (self.prewarmed.load(Ordering::Relaxed), self.late.load(Ordering::Relaxed))
    }

    /// Pairs the sender with the queue, so that dropping it ends the prewarm threads.
    pub(super) const fn sender(
        &self,
        blocks: mpsc::Sender<Arc<RecoveredBlock<B>>>,
    ) -> PrewarmSender<'_, B> {
        PrewarmSender { blocks, queue: self }
    }

    /// Prewarms blocks from the queue until the stage is done with the batch.
    pub(super) fn run<E>(&self, evm_config: &E, prewarm: &ExecutionPrewarm)
    where
        E: ConfigureEvm<Primitives: NodePrimitives<Block = B>>,
    {
        loop {
            // The lock is held while waiting for a block: the other threads wait for one too.
            let block = self.blocks.lock().unwrap_or_else(PoisonError::into_inner).recv();
            let Ok(block) = block else { return };
            if self.stop.load(Ordering::Relaxed) {
                return
            }
            // The stage got there first.
            if block.header().number() <= self.executing.load(Ordering::Relaxed) {
                self.late.fetch_add(1, Ordering::Relaxed);
                continue
            }

            // Once the stage is past the block, the rest of it is of no use.
            let number = block.header().number();
            let stop = || {
                self.stop.load(Ordering::Relaxed) || self.executing.load(Ordering::Relaxed) > number
            };
            // Prewarming is an optimization: whatever goes wrong in it, the stage carries on and
            // reads what it needs itself.
            let prewarmed = catch_unwind(AssertUnwindSafe(|| {
                (prewarm.state)().map(|state| prewarm_block(evm_config, state, &block, stop))
            }));
            match prewarmed {
                Ok(Ok(executed)) => {
                    self.prewarmed.fetch_add(1, Ordering::Relaxed);
                    trace!(target: "sync::stages::execution::prewarm", number = block.header().number(), executed, "Prewarmed block")
                }
                Ok(Err(err)) => {
                    debug!(target: "sync::stages::execution::prewarm", number = block.header().number(), %err, "Failed to open state for prewarming")
                }
                Err(_) => {
                    debug!(target: "sync::stages::execution::prewarm", number = block.header().number(), "Prewarming of block panicked")
                }
            }
        }
    }
}

impl<B: Block> fmt::Debug for PrewarmQueue<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrewarmQueue")
            .field("executing", &self.executing)
            .field("stop", &self.stop)
            .field("prewarmed", &self.prewarmed)
            .field("late", &self.late)
            .finish_non_exhaustive()
    }
}

/// Hands blocks to the prewarm threads. Dropping it ends them.
#[derive(Debug)]
pub(super) struct PrewarmSender<'a, B: Block> {
    blocks: mpsc::Sender<Arc<RecoveredBlock<B>>>,
    queue: &'a PrewarmQueue<B>,
}

impl<B: Block> PrewarmSender<'_, B> {
    /// Queues a block for prewarming.
    pub(super) fn send(&self, block: &Arc<RecoveredBlock<B>>) {
        let _ = self.blocks.send(Arc::clone(block));
    }

    /// Tells the prewarm threads which block the stage is executing, so that they skip the
    /// blocks it has passed.
    pub(super) fn executing(&self, number: u64) {
        self.queue.executing.store(number, Ordering::Relaxed);
    }
}

impl<B: Block> Drop for PrewarmSender<'_, B> {
    fn drop(&mut self) {
        // Makes the threads leave the block they are in. Those waiting for a block return when
        // the sender is dropped, right after this.
        self.queue.stop.store(true, Ordering::Relaxed);
    }
}

/// Executes the transactions of a block on `state` and throws the results away, until `stop`
/// returns `true`. Returns the number of transactions that could be executed.
pub(super) fn prewarm_block<E>(
    evm_config: &E,
    state: StateProviderBox,
    block: &RecoveredBlock<<E::Primitives as NodePrimitives>::Block>,
    stop: impl Fn() -> bool,
) -> usize
where
    E: ConfigureEvm,
{
    let Ok(mut evm_env) = evm_config.evm_env(block.header()) else { return 0 };
    // On the state of an earlier block a sender can have another nonce, and less balance, than
    // when its transaction really runs.
    evm_env.cfg_env.disable_nonce_check = true;
    evm_env.cfg_env.disable_balance_check = true;

    // Keeps what the transactions of this block write, for the later ones to read.
    let mut db = State::builder().with_database(StateProviderDatabase::new(state)).build();
    let mut evm = evm_config.evm_with_env(&mut db, evm_env);

    let mut executed = 0;
    for tx in block.transactions_recovered() {
        if stop() {
            break
        }
        if evm.transact_commit(tx).is_ok() {
            executed += 1;
        }
    }
    executed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::execution::tests::factory_with_sanity_block;
    use reth_chainspec::ChainSpecBuilder;
    use reth_evm_ethereum::EthEvmConfig;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn queue_prewarms_only_blocks_the_stage_has_not_reached() {
        let (factory, block, _) = factory_with_sanity_block();
        let block = Arc::new(block.try_recover().unwrap());
        let evm_config =
            EthEvmConfig::new(Arc::new(ChainSpecBuilder::mainnet().berlin_activated().build()));
        // Counts the blocks that are prewarmed: the state is opened once for each.
        let opened = Arc::new(AtomicUsize::new(0));
        let prewarm = ExecutionPrewarm::new(
            {
                let opened = opened.clone();
                move || {
                    opened.fetch_add(1, Ordering::Relaxed);
                    factory.latest()
                }
            },
            1,
        );

        // Block 1 is ahead of the stage.
        let (sender, queue) = PrewarmQueue::new();
        sender.send(block.clone()).unwrap();
        drop(sender);
        queue.run(&evm_config, &prewarm);
        assert_eq!(opened.load(Ordering::Relaxed), 1);
        assert_eq!(queue.stats(), (1, 0));

        // The stage is executing block 1 itself.
        let (sender, queue) = PrewarmQueue::new();
        queue.executing.store(1, Ordering::Relaxed);
        sender.send(block.clone()).unwrap();
        drop(sender);
        queue.run(&evm_config, &prewarm);
        assert_eq!(opened.load(Ordering::Relaxed), 1);
        assert_eq!(queue.stats(), (0, 1));

        // The batch is over with the block still in the queue.
        let (sender, queue) = PrewarmQueue::new();
        let sender = queue.sender(sender);
        sender.send(&block);
        drop(sender);
        queue.run(&evm_config, &prewarm);
        assert_eq!(opened.load(Ordering::Relaxed), 1);
        assert_eq!(queue.stats(), (0, 0));
    }
}
