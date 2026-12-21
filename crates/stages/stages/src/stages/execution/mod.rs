use crate::stages::MERKLE_STAGE_DEFAULT_INCREMENTAL_THRESHOLD;
use alloy_consensus::BlockHeader;
use alloy_primitives::{Address, BlockNumber, B256};
use num_traits::Zero;
use reth_chainspec::{ChainSpecProvider, EthereumHardforks};
use reth_config::config::ExecutionConfig;
use reth_consensus::FullConsensus;
use reth_db::{static_file::HeaderMask, tables};
use reth_db_api::{transaction::DbTx, DatabaseError};
use reth_evm::{execute::Executor, metrics::ExecutorMetrics, ConfigureEvm};
use reth_execution_types::Chain;
use reth_exex::{ExExManagerHandle, ExExNotification, ExExNotificationSource};
use reth_primitives_traits::{format_gas_throughput, BlockBody, NodePrimitives};
use reth_provider::{
    providers::{StaticFileProvider, StaticFileWriter},
    BlockHashReader, BlockReader, DBProvider, EitherWriter, ExecutionOutcome, HeaderProvider,
    LatestStateProviderRef, OriginalValuesKnown, ProviderError, RocksDBProviderFactory,
    StageCheckpointReader, StageCheckpointWriter, StateWriteConfig, StateWriter,
    StaticFileProviderFactory, StatsReader, StoragePath, StorageSettingsCache, TransactionVariant,
};
use reth_revm::{database::StateProviderDatabase, db::states::reverts::Reverts};
use reth_stages_api::{
    BlockErrorKind, CheckpointBlockRange, EntitiesCheckpoint, ExecInput, ExecOutput,
    ExecutionCheckpoint, ExecutionStageThresholds, Stage, StageCheckpoint, StageError, StageId,
    UnwindInput, UnwindOutput,
};
use reth_static_file_types::StaticFileSegment;
use reth_trie_common::{HashedPostState, HashedPostStateSorted, KeccakKeyHasher};
use rust_eth_triedb::{get_global_triedb, triedb_manager::is_triedb_active};
use std::{
    cmp::{max, Ordering},
    collections::{BTreeMap, VecDeque},
    ops::RangeInclusive,
    sync::Arc,
    task::{ready, Context, Poll},
    time::{Duration, Instant},
};
use tracing::*;

use super::missing_static_data_error;

mod prewarm;
mod slot_preimages;

pub use prewarm::ExecutionPrewarm;
use prewarm::PrewarmQueue;

/// The default number of threads the execution stage reads with, when it saves a batch.
pub const EXECUTION_STAGE_DEFAULT_PREFETCH_THREADS: usize = 32;

/// The execution stage executes all transactions and
/// update history indexes.
///
/// Input tables:
/// - [`tables::CanonicalHeaders`] get next block to execute.
/// - [`tables::Headers`] get for revm environment variables.
/// - [`tables::BlockBodyIndices`] to get tx number
/// - [`tables::Transactions`] to execute
///
/// For state access [`LatestStateProviderRef`] provides us latest state and history state
/// For latest most recent state [`LatestStateProviderRef`] would need (Used for execution Stage):
/// - [`tables::PlainAccountState`]
/// - [`tables::Bytecodes`]
/// - [`tables::PlainStorageState`]
///
/// Tables updated after state finishes execution:
/// - [`tables::PlainAccountState`]
/// - [`tables::PlainStorageState`]
/// - [`tables::Bytecodes`]
/// - [`tables::AccountChangeSets`]
/// - [`tables::StorageChangeSets`]
///
/// With storage v2, once the history index has caught up with execution, it also updates
/// [`tables::AccountsHistory`] and [`tables::StoragesHistory`] and the checkpoints of their index
/// stages, so the index never lags behind the state.
///
/// For unwinds we are accessing:
/// - [`tables::BlockBodyIndices`] get tx index to know what needs to be unwinded
/// - [`tables::AccountsHistory`] to remove change set and apply old values to
/// - [`tables::PlainAccountState`] [`tables::StoragesHistory`] to remove change set and apply old
///   values to [`tables::PlainStorageState`]
// false positive, we cannot derive it if !DB: Debug.
#[derive(Debug)]
pub struct ExecutionStage<E>
where
    E: ConfigureEvm,
{
    /// The stage's internal block executor
    evm_config: E,
    /// The consensus instance for validating blocks.
    consensus: Arc<dyn FullConsensus<E::Primitives>>,
    /// The commit thresholds of the execution stage.
    thresholds: ExecutionStageThresholds,
    /// The highest threshold (in number of blocks) for switching between incremental
    /// and full calculations across [`super::MerkleStage`], [`super::AccountHashingStage`] and
    /// [`super::StorageHashingStage`]. This is required to figure out if can prune or not
    /// changesets on subsequent pipeline runs.
    external_clean_threshold: u64,
    /// Input for the post execute commit hook.
    /// Set after every [`ExecutionStage::execute`] and cleared after
    /// [`ExecutionStage::post_execute_commit`].
    post_execute_commit_input: Option<Chain<E::Primitives>>,
    /// Input for the post unwind commit hook.
    /// Set after every [`ExecutionStage::unwind`] and cleared after
    /// [`ExecutionStage::post_unwind_commit`].
    post_unwind_commit_input: Option<Chain<E::Primitives>>,
    /// Handle to communicate with `ExEx` manager.
    exex_manager_handle: ExExManagerHandle<E::Primitives>,
    /// Executor metrics.
    metrics: ExecutorMetrics,
    /// Number of threads that read the database pages a batch is saved to, and the history
    /// shards it is appended to, before they are written. Zero leaves all reads to the writes
    /// themselves, which do them one at a time.
    prefetch_threads: usize,
    /// Executes upcoming blocks on other threads, to load the state they read into memory.
    prewarm: Option<ExecutionPrewarm>,
}

impl<E> ExecutionStage<E>
where
    E: ConfigureEvm,
{
    /// Create new execution stage with specified config.
    pub fn new(
        evm_config: E,
        consensus: Arc<dyn FullConsensus<E::Primitives>>,
        thresholds: ExecutionStageThresholds,
        external_clean_threshold: u64,
        exex_manager_handle: ExExManagerHandle<E::Primitives>,
    ) -> Self {
        Self {
            external_clean_threshold,
            evm_config,
            consensus,
            thresholds,
            post_execute_commit_input: None,
            post_unwind_commit_input: None,
            exex_manager_handle,
            metrics: ExecutorMetrics::default(),
            prefetch_threads: EXECUTION_STAGE_DEFAULT_PREFETCH_THREADS,
            prewarm: None,
        }
    }

    /// Sets the number of threads the stage reads with when it saves a batch. Zero turns the
    /// parallel reads off.
    pub const fn with_prefetch_threads(mut self, threads: usize) -> Self {
        self.prefetch_threads = threads;
        self
    }

    /// Makes the stage execute upcoming blocks on other threads ahead of time, to load the state
    /// they read into memory.
    pub fn with_prewarm(mut self, prewarm: ExecutionPrewarm) -> Self {
        self.prewarm = Some(prewarm);
        self
    }

    /// Create an execution stage with the provided executor.
    ///
    /// The commit threshold will be set to [`MERKLE_STAGE_DEFAULT_INCREMENTAL_THRESHOLD`].
    pub fn new_with_executor(
        evm_config: E,
        consensus: Arc<dyn FullConsensus<E::Primitives>>,
    ) -> Self {
        Self::new(
            evm_config,
            consensus,
            ExecutionStageThresholds::default(),
            MERKLE_STAGE_DEFAULT_INCREMENTAL_THRESHOLD,
            ExExManagerHandle::empty(),
        )
    }

    /// Create new instance of [`ExecutionStage`] from configuration.
    pub fn from_config(
        evm_config: E,
        consensus: Arc<dyn FullConsensus<E::Primitives>>,
        config: ExecutionConfig,
        external_clean_threshold: u64,
    ) -> Self {
        Self::new(
            evm_config,
            consensus,
            config.into(),
            external_clean_threshold,
            ExExManagerHandle::empty(),
        )
        .with_prefetch_threads(config.prefetch_threads)
    }

    /// Returns whether we can perform pruning of [`tables::AccountChangeSets`] and
    /// [`tables::StorageChangeSets`].
    ///
    /// This function verifies whether the [`super::MerkleStage`] or Hashing stages will run from
    /// scratch. If at least one stage isn't starting anew, it implies that pruning of
    /// changesets cannot occur. This is determined by checking the highest clean threshold
    /// (`self.external_clean_threshold`) across the stages.
    ///
    /// Given that `start_block` changes with each checkpoint, it's necessary to inspect
    /// [`tables::AccountsTrie`] to ensure that [`super::MerkleStage`] hasn't
    /// been previously executed.
    fn can_prune_changesets(
        &self,
        provider: impl StatsReader,
        start_block: u64,
        max_block: u64,
    ) -> Result<bool, StageError> {
        // We can only prune changesets if we're not executing MerkleStage from scratch (by
        // threshold or first-sync)
        Ok(max_block - start_block > self.external_clean_threshold ||
            provider.count_entries::<tables::AccountsTrie>()?.is_zero())
    }

    /// Performs consistency check on static files.
    ///
    /// This function compares the highest receipt number recorded in the database with that in the
    /// static file to detect any discrepancies due to unexpected shutdowns or database rollbacks.
    /// **If the height in the static file is higher**, it rolls back (unwinds) the static file.
    /// **Conversely, if the height in the database is lower**, it triggers a rollback in the
    /// database (by returning [`StageError`]) until the heights in both the database and static
    /// file match.
    fn ensure_consistency<Provider>(
        &self,
        provider: &Provider,
        checkpoint: u64,
        unwind_to: Option<u64>,
    ) -> Result<(), StageError>
    where
        Provider: StaticFileProviderFactory
            + DBProvider
            + BlockReader
            + HeaderProvider
            + StorageSettingsCache,
    {
        // On old nodes, if there's any receipts pruning configured, receipts are written directly
        // to database and inconsistencies are expected.
        if EitherWriter::receipts_destination(provider).is_database() {
            return Ok(())
        }

        // Get next expected receipt number
        let next_receipt_num =
            provider.block_body_indices(checkpoint)?.map(|b| b.next_tx_num()).unwrap_or(0);

        let static_file_provider = provider.static_file_provider();

        // Get next expected receipt number in static files
        let next_static_file_receipt_num = static_file_provider
            .get_highest_static_file_tx(StaticFileSegment::Receipts)
            .map(|num| num + 1)
            .unwrap_or(0);

        // Get highest block number in static files for receipts
        let static_file_block_num = static_file_provider
            .get_highest_static_file_block(StaticFileSegment::Receipts)
            .unwrap_or(0);

        // Check if we had any unexpected shutdown after committing to static files, but
        // NOT committing to database.
        match static_file_block_num.cmp(&checkpoint) {
            // It can be equal when it's a chain of empty blocks, but we still need to update the
            // last block in the range.
            Ordering::Greater | Ordering::Equal => {
                let mut static_file_producer =
                    static_file_provider.latest_writer(StaticFileSegment::Receipts)?;
                static_file_producer.prune_receipts(
                    next_static_file_receipt_num.saturating_sub(next_receipt_num),
                    checkpoint,
                )?;
                // Since this is a database <-> static file inconsistency, we commit the change
                // straight away.
                static_file_producer.commit()?;
            }
            Ordering::Less => {
                // If we are already in the process of unwind, this might be fine because we will
                // fix the inconsistency right away.
                if let Some(unwind_to) = unwind_to &&
                    unwind_to <= static_file_block_num
                {
                    return Ok(())
                }

                // Otherwise, this is a real inconsistency - database has more blocks than static
                // files
                return Err(missing_static_data_error(
                    next_static_file_receipt_num.saturating_sub(1),
                    &static_file_provider,
                    provider,
                    StaticFileSegment::Receipts,
                )?)
            }
        }

        Ok(())
    }
}

impl<E, Provider> Stage<Provider> for ExecutionStage<E>
where
    E: ConfigureEvm,
    Provider: DBProvider
        + BlockReader<
            Block = <E::Primitives as NodePrimitives>::Block,
            Header = <E::Primitives as NodePrimitives>::BlockHeader,
        > + StaticFileProviderFactory<
            Primitives: NodePrimitives<BlockHeader: reth_db_api::table::Value>,
        > + StatsReader
        + BlockHashReader
        + StateWriter<Receipt = <E::Primitives as NodePrimitives>::Receipt>
        + StorageSettingsCache
        + StoragePath
        + StageCheckpointReader
        + StageCheckpointWriter
        + RocksDBProviderFactory
        + ChainSpecProvider<ChainSpec: EthereumHardforks>,
{
    /// Return the id of the stage
    fn id(&self) -> StageId {
        StageId::Execution
    }

    fn poll_execute_ready(
        &mut self,
        cx: &mut Context<'_>,
        _: ExecInput,
    ) -> Poll<Result<(), StageError>> {
        ready!(self.exex_manager_handle.poll_ready(cx));

        Poll::Ready(Ok(()))
    }

    /// Execute the stage
    fn execute(&mut self, provider: &Provider, input: ExecInput) -> Result<ExecOutput, StageError> {
        if input.target_reached() {
            return Ok(ExecOutput::done(input.checkpoint()))
        }

        let start_block = input.next_block();
        let max_block = input.target();
        let static_file_provider = provider.static_file_provider();

        self.ensure_consistency(provider, input.checkpoint().block_number, None)?;

        let db = StateProviderDatabase(LatestStateProviderRef::new(provider));
        let mut executor = self.evm_config.batch_executor(db);

        // Progress tracking
        let mut stage_progress = start_block;
        let mut stage_checkpoint = execution_checkpoint(
            &static_file_provider,
            start_block,
            max_block,
            input.checkpoint(),
        )?;

        let mut fetch_block_duration = Duration::default();
        let mut execution_duration = Duration::default();

        let mut last_block = start_block;
        let mut last_execution_duration = Duration::default();
        let mut last_cumulative_gas = 0;
        let mut last_log_instant = Instant::now();
        let log_duration = Duration::from_secs(10);

        debug!(target: "sync::stages::execution", start = start_block, end = max_block, "Executing range");

        // Execute block range
        let mut cumulative_gas = 0;
        let batch_start = Instant::now();

        let mut blocks = Vec::new();
        let mut results = Vec::new();

        let prewarm = self.prewarm.as_ref().filter(|prewarm| prewarm.threads() > 0);
        let evm_config = &self.evm_config;
        let (prewarm_blocks, prewarm_queue) = PrewarmQueue::new();
        std::thread::scope(|scope| -> Result<(), StageError> {
            // Dropped when the batch is over, however it ends, which ends the prewarm threads.
            let prewarm_blocks = prewarm_queue.sender(prewarm_blocks);
            // How many blocks ahead of the one being executed blocks are read, for the prewarm
            // threads to have them early. Without a thread to take them, none.
            let mut lookahead = 0;
            if let Some(prewarm) = prewarm {
                for _ in 0..prewarm.threads() {
                    let spawned = std::thread::Builder::new()
                        .name("exec-prewarm".to_string())
                        .spawn_scoped(scope, || prewarm_queue.run(evm_config, prewarm));
                    match spawned {
                        Ok(_) => lookahead = prewarm.lookahead(),
                        Err(err) => {
                            warn!(target: "sync::stages::execution", %err, "Failed to start a prewarm thread");
                            break
                        }
                    }
                }
            }

            let mut fetched = VecDeque::new();
            let mut next_fetch = start_block;
            for block_number in start_block..=max_block {
                // Fetch the block
                let fetch_block_start = Instant::now();

                let fetch_to = max_block.min(block_number.saturating_add(lookahead));
                while next_fetch <= fetch_to {
                    // we need the block's transactions but we don't need the transaction hashes
                    let block = provider
                        .recovered_block(next_fetch.into(), TransactionVariant::NoHash)?
                        .ok_or_else(|| ProviderError::HeaderNotFound(next_fetch.into()))?;
                    let block = Arc::new(block);
                    if next_fetch > block_number {
                        prewarm_blocks.send(&block);
                    }
                    fetched.push_back(block);
                    next_fetch += 1;
                }
                let block = fetched
                    .pop_front()
                    .ok_or_else(|| ProviderError::HeaderNotFound(block_number.into()))?;
                prewarm_blocks.executing(block_number);

                fetch_block_duration += fetch_block_start.elapsed();

                cumulative_gas += block.header().gas_used();

                // Configure the executor to use the current state.
                trace!(target: "sync::stages::execution", number = block_number, txs = block.body().transactions().len(), "Executing block");

                // Execute the block
                let execute_start = Instant::now();

                let result = self.metrics.metered_one(&block, |input| {
                    executor.execute_one(input).map_err(|error| StageError::Block {
                        block: Box::new(block.block_with_parent()),
                        error: BlockErrorKind::Execution(error),
                    })
                })?;

                if let Err(err) =
                    self.consensus.validate_block_post_execution(&block, &result, None)
                {
                    return Err(StageError::Block {
                        block: Box::new(block.block_with_parent()),
                        error: BlockErrorKind::Validation(err),
                    })
                }
                results.push(result);

                execution_duration += execute_start.elapsed();

                // Log execution throughput
                if last_log_instant.elapsed() >= log_duration {
                    info!(
                        target: "sync::stages::execution",
                        start = last_block,
                        end = block_number,
                        throughput = format_gas_throughput(cumulative_gas - last_cumulative_gas, execution_duration - last_execution_duration),
                        "Executed block range"
                    );

                    last_block = block_number + 1;
                    last_execution_duration = execution_duration;
                    last_cumulative_gas = cumulative_gas;
                    last_log_instant = Instant::now();
                }

                stage_progress = block_number;
                stage_checkpoint.progress.processed += block.header().gas_used();

                // If we have ExExes we need to save the block in memory for later
                if self.exex_manager_handle.has_exexs() {
                    blocks.push(Arc::unwrap_or_clone(block));
                }

                // Check if we should commit now
                if self.thresholds.is_end_of_batch(
                    block_number - start_block,
                    executor.size_hint() as u64,
                    cumulative_gas,
                    batch_start.elapsed(),
                ) {
                    break
                }
            }

            Ok(())
        })?;
        let (prewarmed_blocks, prewarm_late_blocks) = prewarm_queue.stats();

        // prepare execution output for writing
        let time = Instant::now();
        let mut state = ExecutionOutcome::from_blocks(
            start_block,
            executor.into_state().take_bundle(),
            results,
        );
        let write_preparation_duration = time.elapsed();

        // log the gas per second for the range we just executed
        debug!(
            target: "sync::stages::execution",
            start = start_block,
            end = stage_progress,
            throughput = format_gas_throughput(cumulative_gas, execution_duration),
            "Finished executing block range"
        );

        // Prepare the input for post execute commit hook, where an `ExExNotification` will be sent.
        //
        // Note: Since we only write to `blocks` if there are any ExExes, we don't need to perform
        // the `has_exexs` check here as well
        if !blocks.is_empty() {
            let previous_input = self.post_execute_commit_input.replace(Chain::new(
                blocks,
                state.clone(),
                BTreeMap::new(),
            ));

            if previous_input.is_some() {
                // Not processing the previous post execute commit input is a critical error, as it
                // means that we didn't send the notification to ExExes
                return Err(StageError::PostExecuteCommit(
                    "Previous post execute commit input wasn't processed",
                ))
            }
        }

        let time = Instant::now();

        if self.can_prune_changesets(provider, start_block, max_block)? {
            let prune_modes = provider.prune_modes_ref();

            // Iterate over all reverts and clear them if pruning is configured.
            for block_number in start_block..=max_block {
                let Some(reverts) =
                    state.bundle.reverts.get_mut((block_number - start_block) as usize)
                else {
                    break
                };

                // If both account history and storage history pruning is configured, clear reverts
                // for this block.
                if prune_modes
                    .account_history
                    .is_some_and(|m| m.should_prune(block_number, max_block)) &&
                    prune_modes
                        .storage_history
                        .is_some_and(|m| m.should_prune(block_number, max_block))
                {
                    reverts.clear();
                }
            }
        }

        // When using hashed state (storage.v2), inject plain storage-slot keys into wipe
        // reverts for self-destructed accounts. Without this, the changeset writer would only
        // see hashed slot keys (from `HashedStorages`) which pollutes the entire codebase.
        //
        // SELFDESTRUCT no longer destroys storage post-Cancun, so this is only needed for
        // pre-Cancun blocks. Post-Cancun we can remove the preimage db entirely.
        if provider.cached_storage_settings().use_hashed_state() {
            let start_header = provider
                .header_by_number(start_block)?
                .ok_or_else(|| ProviderError::HeaderNotFound(start_block.into()))?;

            let path = provider.storage_path().join("preimage");
            if !provider.chain_spec().is_cancun_active_at_timestamp(start_header.timestamp()) {
                slot_preimages::inject_plain_wipe_slots(&path, provider, &mut state)?;
            } else if path.exists() {
                // Post-Cancun: no more self-destructs, preimage db is no longer needed.
                let _ = std::fs::remove_dir_all(&path);
            }
        }

        // Write output. When `use_hashed_state` is enabled, `write_state` skips writing to
        // plain account/storage tables and only writes bytecodes and changesets. The hashed
        // state is then written separately below.
        provider.write_state(&state, OriginalValuesKnown::Yes, StateWriteConfig::default())?;
        let state_write_duration = time.elapsed();

        let mut hashed_state_prefetch_duration = Duration::default();
        let hashed_state_started_at = Instant::now();
        if provider.cached_storage_settings().use_hashed_state() {
            let hashed_state = state.hash_state_slow::<KeccakKeyHasher>().into_sorted();
            if self.prefetch_threads > 0 {
                // The write finds every value it replaces first, one after another, and most of
                // the pages they are on have to come from the disk.
                if let Err(err) =
                    prefetch_hashed_state(provider.tx_ref(), &hashed_state, self.prefetch_threads)
                {
                    warn!(target: "sync::stages::execution", %err, "Failed to prefetch hashed state");
                }
                hashed_state_prefetch_duration = hashed_state_started_at.elapsed();
            }
            provider.write_hashed_state(&hashed_state)?;
        }
        let hashed_state_write_duration =
            hashed_state_started_at.elapsed() - hashed_state_prefetch_duration;

        // Without this the index stages only cover these blocks at the end of the run, and until
        // then historical reads have to scan their changesets block by block.
        let history_index_started_at = Instant::now();
        if provider.cached_storage_settings().storage_v2 {
            index_history_in_lockstep(
                provider,
                start_block..=stage_progress,
                &state.bundle.reverts,
                self.prefetch_threads,
            )?;
        }

        info!(
            target: "sync::stages::execution",
            start = start_block,
            end = stage_progress,
            block_fetch = ?fetch_block_duration,
            execution = ?execution_duration,
            write_preparation = ?write_preparation_duration,
            state_write = ?state_write_duration,
            hashed_state_prefetch = ?hashed_state_prefetch_duration,
            hashed_state_write = ?hashed_state_write_duration,
            history_index = ?history_index_started_at.elapsed(),
            prewarmed_blocks,
            prewarm_late_blocks,
            "Executed batch"
        );

        if is_triedb_active() {
            let merkle_time = Instant::now();

            let mut triedb = get_global_triedb();
            let (latest_block_number, latest_state_root) =
                triedb.latest_persist_state().map_err(|e| StageError::Fatal(Box::new(e)))?;

            // Check for gap between triedb checkpoint and execution start block.
            // If triedb is behind where we're starting execution, we can't compute
            // correct state roots. Trigger an unwind to the triedb checkpoint.
            if start_block > 0 && latest_block_number < start_block - 1 {
                warn!(target: "sync::stages::execution",
                    "TrieDB is behind execution stage: triedb_block={}, execution_start_block={}. \
                    This indicates a gap that requires unwinding to triedb checkpoint.",
                    latest_block_number, start_block);
                return Err(StageError::TrieDBBehind {
                    triedb_block: latest_block_number,
                    execution_start_block: start_block,
                });
            }

            if latest_block_number < stage_progress {
                let root_hash = if start_block == 0 {
                    alloy_trie::EMPTY_ROOT_HASH
                } else {
                    // latest_block_number == start_block - 1 (guaranteed by check above)
                    // use the latest state root as parent for computing new states
                    latest_state_root
                };

                let validate_root = if stage_progress == 0 {
                    alloy_trie::EMPTY_ROOT_HASH
                } else {
                    let block_number = stage_progress;
                    let block = provider
                        .recovered_block(block_number.into(), TransactionVariant::NoHash)?
                        .ok_or_else(|| ProviderError::HeaderNotFound(block_number.into()))?;
                    block.header().state_root()
                };

                let hashed_post_state =
                    HashedPostState::from_bundle_state::<KeccakKeyHasher>(state.bundle.state());
                let triedb_hashed_post_state = hashed_post_state.to_triedb_hashed_post_state();

                info!(target: "sync::stages::execution",
                    "Begin update triedb, start={}, end={}, parent_root={:?}, target_root={:?}, accounts={}, storages={}",
                    start_block,
                    stage_progress,
                    root_hash,
                    validate_root,
                    hashed_post_state.accounts.len(),
                    hashed_post_state.storages.len(),
                );

                let (new_root, difflayer) = triedb
                    .intermediate_and_commit_hashed_post_state(
                        root_hash,
                        None,
                        &triedb_hashed_post_state,
                        None,
                    )
                    .map_err(|e| StageError::Fatal(Box::new(e)))?;

                if new_root != validate_root {
                    return Err(StageError::Fatal(Box::new(ProviderError::Database(DatabaseError::Other(format!("execution update triedb, start={}, end={}, new_root({:?}) != validate_root({:?})", start_block, stage_progress, new_root, validate_root))))));
                }
                triedb
                    .flush(stage_progress, new_root, &Some(difflayer))
                    .map_err(|e| StageError::Fatal(Box::new(e)))?;

                info!(target: "sync::stages::execution",
                    "End update triedb, start={}, end={}, parent_root={:?}, validate_root={:?}, update_triedb_time={:?}",
                    start_block,
                    stage_progress,
                    root_hash,
                    validate_root,
                    merkle_time.elapsed());
            } else {
                info!(target: "sync::stages::execution", "latest_block_number >= stage_progress skip update triedb, latest_block_number={}, stage_progress={}", latest_block_number, stage_progress);
            }
        }

        let done = stage_progress == max_block;
        Ok(ExecOutput {
            checkpoint: StageCheckpoint::new(stage_progress)
                .with_execution_stage_checkpoint(stage_checkpoint),
            done,
        })
    }

    fn post_execute_commit(&mut self) -> Result<(), StageError> {
        let Some(chain) = self.post_execute_commit_input.take() else { return Ok(()) };

        // NOTE: We can ignore the error here, since an error means that the channel is closed,
        // which means the manager has died, which then in turn means the node is shutting down.
        let _ = self.exex_manager_handle.send(
            ExExNotificationSource::Pipeline,
            ExExNotification::ChainCommitted { new: Arc::new(chain) },
        );

        Ok(())
    }

    /// Unwind the stage.
    fn unwind(
        &mut self,
        provider: &Provider,
        input: UnwindInput,
    ) -> Result<UnwindOutput, StageError> {
        let (range, unwind_to, _) =
            input.unwind_block_range_with_threshold(self.thresholds.max_blocks.unwrap_or(u64::MAX));
        if range.is_empty() {
            return Ok(UnwindOutput {
                checkpoint: input.checkpoint.with_block_number(input.unwind_to),
            })
        }

        reject_cancun_boundary_unwind(provider, input.checkpoint.block_number, unwind_to)?;

        self.ensure_consistency(provider, input.checkpoint.block_number, Some(unwind_to))?;

        // Unwind account and storage changesets, as well as receipts.
        //
        // This also updates `PlainStorageState` and `PlainAccountState`.
        let bundle_state_with_receipts = provider.take_state_above(unwind_to)?;

        if is_triedb_active() {
            let mut triedb = get_global_triedb();
            let (latest_block_number, latest_state_root) =
                triedb.latest_persist_state().map_err(|e| StageError::Fatal(Box::new(e)))?;

            if latest_block_number > unwind_to {
                let hashed_post_state = HashedPostState::from_bundle_state_to_unwind::<
                    KeccakKeyHasher,
                >(bundle_state_with_receipts.bundle.state());

                let triedb_hashed_post_state = hashed_post_state.to_triedb_hashed_post_state();
                let validate_root = if unwind_to == 0 {
                    alloy_trie::EMPTY_ROOT_HASH
                } else {
                    let block_number = unwind_to;
                    let block = provider
                        .recovered_block(block_number.into(), TransactionVariant::NoHash)?
                        .ok_or_else(|| ProviderError::HeaderNotFound(block_number.into()))?;
                    block.header().state_root()
                };

                info!(target: "sync::stages::execution", "Begin unwind execution update triedb, latest_block_number={}, unwind_to={}, latest_state_root={:?}, target_root={:?}, accounts={}, storages={}", latest_block_number, unwind_to, latest_state_root, validate_root, hashed_post_state.accounts.len(), hashed_post_state.storages.len());
                let (new_root, difflayer) = triedb
                    .intermediate_and_commit_hashed_post_state(
                        latest_state_root,
                        None,
                        &triedb_hashed_post_state,
                        None,
                    )
                    .map_err(|e| StageError::Fatal(Box::new(e)))?;
                info!(target: "sync::stages::execution", "End unwind execution update triedb, new_root={:?}, target_root={:?}", new_root, validate_root);

                if new_root != validate_root {
                    return Err(StageError::Fatal(Box::new(ProviderError::Database(DatabaseError::Other(format!("unwind execution update triedb, unwind_to={}, new_root({:?}) != validate_root({:?}), hashed_post_state={:?}", unwind_to, new_root, validate_root, hashed_post_state))))));
                }

                triedb
                    .flush(latest_block_number, new_root, &Some(difflayer))
                    .map_err(|e| StageError::Fatal(Box::new(e)))?;
            } else {
                warn!(
                    "latest_block_number <= unwind_to, latest_triedb_block_number={}, unwind_to={}",
                    latest_block_number, unwind_to
                );
            }
        }

        // Prepare the input for post unwind commit hook, where an `ExExNotification` will be sent.
        if self.exex_manager_handle.has_exexs() {
            // Get the blocks for the unwound range.
            let blocks = provider.recovered_block_range(range.clone())?;
            let previous_input = self.post_unwind_commit_input.replace(Chain::new(
                blocks,
                bundle_state_with_receipts,
                BTreeMap::new(),
            ));

            debug_assert!(
                previous_input.is_none(),
                "Previous post unwind commit input wasn't processed"
            );
            if let Some(previous_input) = previous_input {
                tracing::debug!(target: "sync::stages::execution", ?previous_input, "Previous post unwind commit input wasn't processed");
            }
        }

        // Update the checkpoint.
        let mut stage_checkpoint = input.checkpoint.execution_stage_checkpoint();
        if let Some(stage_checkpoint) = stage_checkpoint.as_mut() {
            for block_number in range {
                stage_checkpoint.progress.processed -= provider
                    .header_by_number(block_number)?
                    .ok_or_else(|| ProviderError::HeaderNotFound(block_number.into()))?
                    .gas_used();
            }
        }
        let checkpoint = if let Some(stage_checkpoint) = stage_checkpoint {
            StageCheckpoint::new(unwind_to).with_execution_stage_checkpoint(stage_checkpoint)
        } else {
            StageCheckpoint::new(unwind_to)
        };

        Ok(UnwindOutput { checkpoint })
    }

    fn post_unwind_commit(&mut self) -> Result<(), StageError> {
        let Some(chain) = self.post_unwind_commit_input.take() else { return Ok(()) };

        // NOTE: We can ignore the error here, since an error means that the channel is closed,
        // which means the manager has died, which then in turn means the node is shutting down.
        let _ = self.exex_manager_handle.send(
            ExExNotificationSource::Pipeline,
            ExExNotification::ChainReverted { old: Arc::new(chain) },
        );

        Ok(())
    }
}

/// Writes the history index for an executed batch in the same commit, as the live engine does for
/// every block it persists, and advances the history index stages' checkpoints with it.
///
/// Only index stages that are caught up with Execution are kept in lockstep. Stages that are
/// behind, and initial sync from genesis, are left to the index stages, which build the index in
/// bulk at the end of the run.
///
/// The existing shards of the changed accounts and slots are read on up to `threads` threads.
fn index_history_in_lockstep<Provider>(
    provider: &Provider,
    blocks: RangeInclusive<BlockNumber>,
    reverts: &Reverts,
    threads: usize,
) -> Result<(), StageError>
where
    Provider: StageCheckpointReader + StageCheckpointWriter + RocksDBProviderFactory,
{
    // Execution's checkpoint before this batch; zero means initial sync.
    let execution_checkpoint = blocks.start().saturating_sub(1);
    let in_lockstep = |id| -> Result<bool, StageError> {
        Ok(execution_checkpoint > 0 &&
            provider
                .get_stage_checkpoint(id)?
                .is_some_and(|checkpoint| checkpoint.block_number == execution_checkpoint))
    };
    let index_accounts = in_lockstep(StageId::IndexAccountHistory)?;
    let index_storages = in_lockstep(StageId::IndexStorageHistory)?;
    if !index_accounts && !index_storages {
        return Ok(())
    }

    // Plain reverts hold exactly the entries the changesets are written from, so the index
    // matches the changesets.
    let reverts = reverts.to_plain_state_reverts();
    // A single batch committed with the provider, after the static files that hold these blocks'
    // changesets. An auto-committing batch could persist index entries before their changesets;
    // the startup consistency check removes stray entries by walking changesets, so after a crash
    // those would stay, and re-executing the blocks would append them a second time.
    provider.with_rocksdb_batch(|mut batch| {
        if index_accounts {
            let mut account_history = BTreeMap::<Address, Vec<BlockNumber>>::new();
            for (block, accounts) in blocks.clone().zip(&reverts.accounts) {
                for (address, _) in accounts {
                    account_history.entry(*address).or_default().push(block);
                }
            }
            batch.append_account_history_shards(account_history, threads)?;
        }
        if index_storages {
            let mut storage_history = BTreeMap::<(Address, B256), Vec<BlockNumber>>::new();
            for (block, storages) in blocks.clone().zip(&reverts.storage) {
                for revert in storages {
                    for (slot, _) in &revert.storage_revert {
                        let key = B256::new(slot.to_be_bytes());
                        storage_history.entry((revert.address, key)).or_default().push(block);
                    }
                }
            }
            batch.append_storage_history_shards(storage_history, threads)?;
        }
        Ok(((), Some(batch.into_inner())))
    })?;

    let checkpoint = StageCheckpoint::new(*blocks.end());
    if index_accounts {
        provider.save_stage_checkpoint(StageId::IndexAccountHistory, checkpoint)?;
    }
    if index_storages {
        provider.save_stage_checkpoint(StageId::IndexStorageHistory, checkpoint)?;
    }
    Ok(())
}

/// Reads the pages of the hashed state tables that hold the entries `hashed_state` replaces into
/// memory, on up to `threads` threads.
fn prefetch_hashed_state<TX: DbTx>(
    tx: &TX,
    hashed_state: &HashedPostStateSorted,
    threads: usize,
) -> Result<(), DatabaseError> {
    let accounts = hashed_state
        .accounts()
        .iter()
        .map(|(hashed_address, _)| *hashed_address)
        .collect::<Vec<_>>();
    tx.prefetch::<tables::HashedAccounts>(&accounts, threads)?;

    let slots = hashed_state
        .account_storages()
        .iter()
        .flat_map(|(hashed_address, storage)| {
            storage
                .storage_slots_ref()
                .iter()
                .map(move |(hashed_slot, _)| (*hashed_address, *hashed_slot))
        })
        .collect::<Vec<_>>();
    tx.prefetch_dup::<tables::HashedStorages>(&slots, threads)
}

fn reject_cancun_boundary_unwind<Provider>(
    provider: &Provider,
    checkpoint_block: u64,
    unwind_to: u64,
) -> Result<(), StageError>
where
    Provider: HeaderProvider + ChainSpecProvider<ChainSpec: EthereumHardforks>,
{
    let checkpoint_header = provider
        .header_by_number(checkpoint_block)?
        .ok_or_else(|| ProviderError::HeaderNotFound(checkpoint_block.into()))?;
    let unwind_to_header = provider
        .header_by_number(unwind_to)?
        .ok_or_else(|| ProviderError::HeaderNotFound(unwind_to.into()))?;
    let checkpoint_is_cancun =
        provider.chain_spec().is_cancun_active_at_timestamp(checkpoint_header.timestamp());
    let unwind_to_is_cancun =
        provider.chain_spec().is_cancun_active_at_timestamp(unwind_to_header.timestamp());
    if checkpoint_is_cancun && !unwind_to_is_cancun {
        return Err(StageError::Fatal(
            std::io::Error::other(format!(
                "execution unwind across Cancun activation boundary is not allowed: checkpoint \
                 block #{checkpoint_block} (ts={}) is Cancun-active but unwind target \
                 #{unwind_to} (ts={}) is pre-Cancun",
                checkpoint_header.timestamp(),
                unwind_to_header.timestamp()
            ))
            .into(),
        ))
    }

    Ok(())
}

fn execution_checkpoint<N>(
    provider: &StaticFileProvider<N>,
    start_block: BlockNumber,
    max_block: BlockNumber,
    checkpoint: StageCheckpoint,
) -> Result<ExecutionCheckpoint, ProviderError>
where
    N: NodePrimitives<BlockHeader: reth_db_api::table::Value>,
{
    Ok(match checkpoint.execution_stage_checkpoint() {
        // If checkpoint block range fully matches our range,
        // we take the previously used stage checkpoint as-is.
        Some(stage_checkpoint @ ExecutionCheckpoint { block_range, .. })
            if block_range == CheckpointBlockRange::from(start_block..=max_block) =>
        {
            stage_checkpoint
        }
        // If checkpoint block range precedes our range seamlessly, we take the previously used
        // stage checkpoint and add the amount of gas from our range to the checkpoint total.
        Some(ExecutionCheckpoint {
            block_range: CheckpointBlockRange { to, .. },
            progress: EntitiesCheckpoint { processed, total },
        }) if to == start_block - 1 => ExecutionCheckpoint {
            block_range: CheckpointBlockRange { from: start_block, to: max_block },
            progress: EntitiesCheckpoint {
                processed,
                total: total + calculate_gas_used_from_headers(provider, start_block..=max_block)?,
            },
        },
        // If checkpoint block range ends on the same block as our range, we take the previously
        // used stage checkpoint.
        Some(ExecutionCheckpoint { block_range: CheckpointBlockRange { to, .. }, progress })
            if to == max_block =>
        {
            ExecutionCheckpoint {
                block_range: CheckpointBlockRange { from: start_block, to: max_block },
                progress,
            }
        }
        // If there's any other non-empty checkpoint, we calculate the remaining amount of total gas
        // to be processed not including the checkpoint range.
        Some(ExecutionCheckpoint { progress: EntitiesCheckpoint { processed, .. }, .. }) => {
            let after_checkpoint_block_number =
                calculate_gas_used_from_headers(provider, checkpoint.block_number + 1..=max_block)?;

            ExecutionCheckpoint {
                block_range: CheckpointBlockRange { from: start_block, to: max_block },
                progress: EntitiesCheckpoint {
                    processed,
                    total: processed + after_checkpoint_block_number,
                },
            }
        }
        // Otherwise, we recalculate the whole stage checkpoint including the amount of gas
        // already processed, if there's any.
        _ => {
            let genesis_block_number = provider.genesis_block_number();
            let processed = calculate_gas_used_from_headers(
                provider,
                genesis_block_number..=max(start_block - 1, genesis_block_number),
            )?;

            ExecutionCheckpoint {
                block_range: CheckpointBlockRange { from: start_block, to: max_block },
                progress: EntitiesCheckpoint {
                    processed,
                    total: processed +
                        calculate_gas_used_from_headers(provider, start_block..=max_block)?,
                },
            }
        }
    })
}

/// Calculates the total amount of gas used from the headers in the given range.
pub fn calculate_gas_used_from_headers<N>(
    provider: &StaticFileProvider<N>,
    range: RangeInclusive<BlockNumber>,
) -> Result<u64, ProviderError>
where
    N: NodePrimitives<BlockHeader: reth_db_api::table::Value>,
{
    debug!(target: "sync::stages::execution", ?range, "Calculating gas used from headers");

    let mut gas_total = 0;

    let start = Instant::now();

    for entry in provider.fetch_range_iter(
        StaticFileSegment::Headers,
        *range.start()..*range.end() + 1,
        |cursor, number| cursor.get_one::<HeaderMask<N::BlockHeader>>(number.into()),
    )? {
        if let Some(entry) = entry? {
            gas_total += entry.gas_used();
        }
    }

    let duration = start.elapsed();
    debug!(target: "sync::stages::execution", ?range, ?duration, "Finished calculating gas used from headers");

    Ok(gas_total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        stages::{
            IndexAccountHistoryStage, IndexStorageHistoryStage,
            MERKLE_STAGE_DEFAULT_REBUILD_THRESHOLD,
        },
        test_utils::TestStageDB,
    };
    use alloy_primitives::{address, hex_literal::hex, keccak256, Address, B256, U256};
    use alloy_rlp::Decodable;
    use assert_matches::assert_matches;
    use reth_chainspec::{ChainSpecBuilder, EthereumHardfork, ForkCondition};
    use reth_db_api::{
        models::{metadata::StorageSettings, AccountBeforeTx},
        transaction::{DbTx, DbTxMut},
    };
    use reth_db_common::init::init_genesis_with_settings;
    use reth_ethereum_consensus::EthBeaconConsensus;
    use reth_ethereum_primitives::Block;
    use reth_evm_ethereum::EthEvmConfig;
    use reth_primitives_traits::{Account, Block as _, Bytecode, SealedBlock, StorageEntry};
    use reth_provider::{
        test_utils::{
            create_test_provider_factory, create_test_provider_factory_with_chain_spec,
            MockNodeTypesWithDB,
        },
        AccountReader, BlockWriter, DatabaseProviderFactory, ProviderFactory, ReceiptProvider,
        StaticFileProviderFactory, TryIntoHistoricalStateProvider,
    };
    use reth_prune::PruneModes;
    use reth_prune_types::{PruneMode, ReceiptsLogPruneConfig};
    use reth_revm::{db::states::BundleState, state::AccountInfo};
    use reth_stages_api::StageUnitCheckpoint;
    use reth_testing_utils::generators;
    use std::{collections::BTreeMap, sync::atomic::AtomicBool};

    fn stage() -> ExecutionStage<EthEvmConfig> {
        let evm_config =
            EthEvmConfig::new(Arc::new(ChainSpecBuilder::mainnet().berlin_activated().build()));
        let consensus = Arc::new(EthBeaconConsensus::new(Arc::new(
            ChainSpecBuilder::mainnet().berlin_activated().build(),
        )));
        ExecutionStage::new(
            evm_config,
            consensus,
            ExecutionStageThresholds {
                max_blocks: Some(100),
                max_changes: None,
                max_cumulative_gas: None,
                max_duration: None,
            },
            MERKLE_STAGE_DEFAULT_REBUILD_THRESHOLD,
            ExExManagerHandle::empty(),
        )
    }

    #[test]
    fn execution_checkpoint_matches() {
        let factory = create_test_provider_factory();

        let previous_stage_checkpoint = ExecutionCheckpoint {
            block_range: CheckpointBlockRange { from: 0, to: 0 },
            progress: EntitiesCheckpoint { processed: 1, total: 2 },
        };
        let previous_checkpoint = StageCheckpoint {
            block_number: 0,
            stage_checkpoint: Some(StageUnitCheckpoint::Execution(previous_stage_checkpoint)),
        };

        let stage_checkpoint = execution_checkpoint(
            &factory.static_file_provider(),
            previous_stage_checkpoint.block_range.from,
            previous_stage_checkpoint.block_range.to,
            previous_checkpoint,
        );

        assert!(
            matches!(stage_checkpoint, Ok(checkpoint) if checkpoint == previous_stage_checkpoint)
        );
    }

    #[test]
    fn execution_checkpoint_precedes() {
        let factory = create_test_provider_factory();
        let provider = factory.provider_rw().unwrap();

        let mut genesis_rlp = hex!("f901faf901f5a00000000000000000000000000000000000000000000000000000000000000000a01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa045571b40ae66ca7480791bbb2887286e4e4c4b1b298b191c889d6959023a32eda056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421a056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421b901000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000083020000808502540be400808000a00000000000000000000000000000000000000000000000000000000000000000880000000000000000c0c0").as_slice();
        let genesis = SealedBlock::<Block>::decode(&mut genesis_rlp).unwrap();
        let mut block_rlp = hex!("f90262f901f9a075c371ba45999d87f4542326910a11af515897aebce5265d3f6acd1f1161f82fa01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa098f2dcd87c8ae4083e7017a05456c14eea4b1db2032126e27b3b1563d57d7cc0a08151d548273f6683169524b66ca9fe338b9ce42bc3540046c828fd939ae23bcba03f4e5c2ec5b2170b711d97ee755c160457bb58d8daa338e835ec02ae6860bbabb901000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000083020000018502540be40082a8798203e800a00000000000000000000000000000000000000000000000000000000000000000880000000000000000f863f861800a8405f5e10094100000000000000000000000000000000000000080801ba07e09e26678ed4fac08a249ebe8ed680bf9051a5e14ad223e4b2b9d26e0208f37a05f6e3f188e3e6eab7d7d3b6568f5eac7d687b08d307d3154ccd8c87b4630509bc0").as_slice();
        let block = SealedBlock::<Block>::decode(&mut block_rlp).unwrap();
        provider.insert_block(&genesis.try_recover().unwrap()).unwrap();
        provider.insert_block(&block.clone().try_recover().unwrap()).unwrap();
        provider
            .static_file_provider()
            .latest_writer(StaticFileSegment::Headers)
            .unwrap()
            .commit()
            .unwrap();
        provider.commit().unwrap();

        let previous_stage_checkpoint = ExecutionCheckpoint {
            block_range: CheckpointBlockRange { from: 0, to: 0 },
            progress: EntitiesCheckpoint { processed: 1, total: 1 },
        };
        let previous_checkpoint = StageCheckpoint {
            block_number: 1,
            stage_checkpoint: Some(StageUnitCheckpoint::Execution(previous_stage_checkpoint)),
        };

        let stage_checkpoint =
            execution_checkpoint(&factory.static_file_provider(), 1, 1, previous_checkpoint);

        assert_matches!(stage_checkpoint, Ok(ExecutionCheckpoint {
            block_range: CheckpointBlockRange { from: 1, to: 1 },
            progress: EntitiesCheckpoint {
                processed,
                total
            }
        }) if processed == previous_stage_checkpoint.progress.processed &&
            total == previous_stage_checkpoint.progress.total + block.gas_used);
    }

    #[test]
    fn execution_checkpoint_recalculate_full_previous_some() {
        let factory = create_test_provider_factory();
        let provider = factory.provider_rw().unwrap();

        let mut genesis_rlp = hex!("f901faf901f5a00000000000000000000000000000000000000000000000000000000000000000a01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa045571b40ae66ca7480791bbb2887286e4e4c4b1b298b191c889d6959023a32eda056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421a056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421b901000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000083020000808502540be400808000a00000000000000000000000000000000000000000000000000000000000000000880000000000000000c0c0").as_slice();
        let genesis = SealedBlock::<Block>::decode(&mut genesis_rlp).unwrap();
        let mut block_rlp = hex!("f90262f901f9a075c371ba45999d87f4542326910a11af515897aebce5265d3f6acd1f1161f82fa01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa098f2dcd87c8ae4083e7017a05456c14eea4b1db2032126e27b3b1563d57d7cc0a08151d548273f6683169524b66ca9fe338b9ce42bc3540046c828fd939ae23bcba03f4e5c2ec5b2170b711d97ee755c160457bb58d8daa338e835ec02ae6860bbabb901000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000083020000018502540be40082a8798203e800a00000000000000000000000000000000000000000000000000000000000000000880000000000000000f863f861800a8405f5e10094100000000000000000000000000000000000000080801ba07e09e26678ed4fac08a249ebe8ed680bf9051a5e14ad223e4b2b9d26e0208f37a05f6e3f188e3e6eab7d7d3b6568f5eac7d687b08d307d3154ccd8c87b4630509bc0").as_slice();
        let block = SealedBlock::<Block>::decode(&mut block_rlp).unwrap();
        provider.insert_block(&genesis.try_recover().unwrap()).unwrap();
        provider.insert_block(&block.clone().try_recover().unwrap()).unwrap();
        provider
            .static_file_provider()
            .latest_writer(StaticFileSegment::Headers)
            .unwrap()
            .commit()
            .unwrap();
        provider.commit().unwrap();

        let previous_stage_checkpoint = ExecutionCheckpoint {
            block_range: CheckpointBlockRange { from: 0, to: 0 },
            progress: EntitiesCheckpoint { processed: 1, total: 1 },
        };
        let previous_checkpoint = StageCheckpoint {
            block_number: 1,
            stage_checkpoint: Some(StageUnitCheckpoint::Execution(previous_stage_checkpoint)),
        };

        let stage_checkpoint =
            execution_checkpoint(&factory.static_file_provider(), 1, 1, previous_checkpoint);

        assert_matches!(stage_checkpoint, Ok(ExecutionCheckpoint {
            block_range: CheckpointBlockRange { from: 1, to: 1 },
            progress: EntitiesCheckpoint {
                processed,
                total
            }
        }) if processed == previous_stage_checkpoint.progress.processed &&
            total == previous_stage_checkpoint.progress.total + block.gas_used());
    }

    #[test]
    fn execution_checkpoint_recalculate_full_previous_none() {
        let factory = create_test_provider_factory();
        let provider = factory.provider_rw().unwrap();

        let mut genesis_rlp = hex!("f901faf901f5a00000000000000000000000000000000000000000000000000000000000000000a01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa045571b40ae66ca7480791bbb2887286e4e4c4b1b298b191c889d6959023a32eda056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421a056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421b901000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000083020000808502540be400808000a00000000000000000000000000000000000000000000000000000000000000000880000000000000000c0c0").as_slice();
        let genesis = SealedBlock::<Block>::decode(&mut genesis_rlp).unwrap();
        let mut block_rlp = hex!("f90262f901f9a075c371ba45999d87f4542326910a11af515897aebce5265d3f6acd1f1161f82fa01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa098f2dcd87c8ae4083e7017a05456c14eea4b1db2032126e27b3b1563d57d7cc0a08151d548273f6683169524b66ca9fe338b9ce42bc3540046c828fd939ae23bcba03f4e5c2ec5b2170b711d97ee755c160457bb58d8daa338e835ec02ae6860bbabb901000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000083020000018502540be40082a8798203e800a00000000000000000000000000000000000000000000000000000000000000000880000000000000000f863f861800a8405f5e10094100000000000000000000000000000000000000080801ba07e09e26678ed4fac08a249ebe8ed680bf9051a5e14ad223e4b2b9d26e0208f37a05f6e3f188e3e6eab7d7d3b6568f5eac7d687b08d307d3154ccd8c87b4630509bc0").as_slice();
        let block = SealedBlock::<Block>::decode(&mut block_rlp).unwrap();
        provider.insert_block(&genesis.try_recover().unwrap()).unwrap();
        provider.insert_block(&block.clone().try_recover().unwrap()).unwrap();
        provider
            .static_file_provider()
            .latest_writer(StaticFileSegment::Headers)
            .unwrap()
            .commit()
            .unwrap();
        provider.commit().unwrap();

        let previous_checkpoint = StageCheckpoint { block_number: 1, stage_checkpoint: None };

        let stage_checkpoint =
            execution_checkpoint(&factory.static_file_provider(), 1, 1, previous_checkpoint);

        assert_matches!(stage_checkpoint, Ok(ExecutionCheckpoint {
            block_range: CheckpointBlockRange { from: 1, to: 1 },
            progress: EntitiesCheckpoint {
                processed: 0,
                total
            }
        }) if total == block.gas_used);
    }

    /// Database with the genesis block and a block of one transaction, a call to a contract that
    /// writes a storage slot, and the state the block runs on. Returns the block and the code hash
    /// of the contract as well.
    pub(super) fn factory_with_sanity_block(
    ) -> (ProviderFactory<MockNodeTypesWithDB>, SealedBlock<Block>, B256) {
        let factory = create_test_provider_factory();
        let provider = factory.provider_rw().unwrap();
        let mut genesis_rlp = hex!("f901faf901f5a00000000000000000000000000000000000000000000000000000000000000000a01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa045571b40ae66ca7480791bbb2887286e4e4c4b1b298b191c889d6959023a32eda056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421a056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421b901000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000083020000808502540be400808000a00000000000000000000000000000000000000000000000000000000000000000880000000000000000c0c0").as_slice();
        let genesis = SealedBlock::<Block>::decode(&mut genesis_rlp).unwrap();
        let mut block_rlp = hex!("f90262f901f9a075c371ba45999d87f4542326910a11af515897aebce5265d3f6acd1f1161f82fa01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa098f2dcd87c8ae4083e7017a05456c14eea4b1db2032126e27b3b1563d57d7cc0a08151d548273f6683169524b66ca9fe338b9ce42bc3540046c828fd939ae23bcba03f4e5c2ec5b2170b711d97ee755c160457bb58d8daa338e835ec02ae6860bbabb901000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000083020000018502540be40082a8798203e800a00000000000000000000000000000000000000000000000000000000000000000880000000000000000f863f861800a8405f5e10094100000000000000000000000000000000000000080801ba07e09e26678ed4fac08a249ebe8ed680bf9051a5e14ad223e4b2b9d26e0208f37a05f6e3f188e3e6eab7d7d3b6568f5eac7d687b08d307d3154ccd8c87b4630509bc0").as_slice();
        let block = SealedBlock::<Block>::decode(&mut block_rlp).unwrap();
        provider.insert_block(&genesis.try_recover().unwrap()).unwrap();
        provider.insert_block(&block.clone().try_recover().unwrap()).unwrap();
        provider
            .static_file_provider()
            .latest_writer(StaticFileSegment::Headers)
            .unwrap()
            .commit()
            .unwrap();
        {
            let static_file_provider = provider.static_file_provider();
            let mut receipts_writer =
                static_file_provider.latest_writer(StaticFileSegment::Receipts).unwrap();
            receipts_writer.increment_block(0).unwrap();
            receipts_writer.commit().unwrap();
        }
        provider.commit().unwrap();

        // insert pre state
        let provider = factory.provider_rw().unwrap();

        let db_tx = provider.tx_ref();
        let acc1 = address!("0x1000000000000000000000000000000000000000");
        let acc2 = address!("0xa94f5374fce5edbc8e2a8697c15331677e6ebf0b");
        let code = hex!("5a465a905090036002900360015500");
        let balance = U256::from(0x3635c9adc5dea00000u128);
        let code_hash = keccak256(code);
        db_tx
            .put::<tables::PlainAccountState>(
                acc1,
                Account { nonce: 0, balance: U256::ZERO, bytecode_hash: Some(code_hash) },
            )
            .unwrap();
        db_tx
            .put::<tables::PlainAccountState>(
                acc2,
                Account { nonce: 0, balance, bytecode_hash: None },
            )
            .unwrap();
        db_tx.put::<tables::Bytecodes>(code_hash, Bytecode::new_raw(code.to_vec().into())).unwrap();
        provider.commit().unwrap();
        (factory, block, code_hash)
    }

    #[tokio::test]
    async fn sanity_execution_of_block() {
        let (factory, block, code_hash) = factory_with_sanity_block();
        let input = ExecInput { target: Some(1), checkpoint: None };

        // execute

        // If there is a pruning configuration, then it's forced to use the database.
        // This way we test both cases.
        let modes = [None, Some(PruneModes::default())];
        let random_filter = ReceiptsLogPruneConfig(BTreeMap::from([(
            Address::random(),
            PruneMode::Distance(100000),
        )]));

        // Tests node with database and node with static files
        for mut mode in modes {
            let mut provider = factory.database_provider_rw().unwrap();

            if let Some(mode) = &mut mode {
                // Simulating a full node where we write receipts to database
                mode.receipts_log_filter = random_filter.clone();
            }

            let mut execution_stage = stage();
            provider.set_prune_modes(mode.clone().unwrap_or_default());

            let output = execution_stage.execute(&provider, input).unwrap();
            provider.commit().unwrap();

            assert_matches!(output, ExecOutput {
                checkpoint: StageCheckpoint {
                    block_number: 1,
                    stage_checkpoint: Some(StageUnitCheckpoint::Execution(ExecutionCheckpoint {
                        block_range: CheckpointBlockRange {
                            from: 1,
                            to: 1,
                        },
                        progress: EntitiesCheckpoint {
                            processed,
                            total
                        }
                    }))
                },
                done: true
            } if processed == total && total == block.gas_used);

            {
                let provider = factory.provider().unwrap();

                // check post state
                let account1 = address!("0x1000000000000000000000000000000000000000");
                let account1_info =
                    Account { balance: U256::ZERO, nonce: 0x00, bytecode_hash: Some(code_hash) };
                let account2 = address!("0x2adc25665018aa1fe0e6bc666dac8fc2697ff9ba");
                let account2_info = Account {
                    balance: U256::from(0x1bc16d674ece94bau128),
                    nonce: 0x00,
                    bytecode_hash: None,
                };
                let account3 = address!("0xa94f5374fce5edbc8e2a8697c15331677e6ebf0b");
                let account3_info = Account {
                    balance: U256::from(0x3635c9adc5de996b46u128),
                    nonce: 0x01,
                    bytecode_hash: None,
                };

                // assert accounts
                assert!(matches!(
                    provider.basic_account(&account1),
                    Ok(Some(acc)) if acc == account1_info
                ));
                assert!(matches!(
                    provider.basic_account(&account2),
                    Ok(Some(acc)) if acc == account2_info
                ));
                assert!(matches!(
                    provider.basic_account(&account3),
                    Ok(Some(acc)) if acc == account3_info
                ));
                // assert storage
                // Get on dupsort would return only first value. This is good enough for this test.
                assert!(matches!(
                    provider.tx_ref().get::<tables::PlainStorageState>(account1),
                    Ok(Some(entry)) if entry.key == B256::with_last_byte(1) && entry.value == U256::from(2)
                ));
            }

            let mut provider = factory.database_provider_rw().unwrap();
            let mut stage = stage();
            provider.set_prune_modes(mode.unwrap_or_default());

            let _result = stage
                .unwind(
                    &provider,
                    UnwindInput { checkpoint: output.checkpoint, unwind_to: 0, bad_block: None },
                )
                .unwrap();
            provider.commit().unwrap();
        }
    }

    #[tokio::test]
    async fn sanity_execute_unwind() {
        let factory = create_test_provider_factory();
        let provider = factory.provider_rw().unwrap();
        let input = ExecInput { target: Some(1), checkpoint: None };
        let mut genesis_rlp = hex!("f901faf901f5a00000000000000000000000000000000000000000000000000000000000000000a01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa045571b40ae66ca7480791bbb2887286e4e4c4b1b298b191c889d6959023a32eda056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421a056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421b901000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000083020000808502540be400808000a00000000000000000000000000000000000000000000000000000000000000000880000000000000000c0c0").as_slice();
        let genesis = SealedBlock::<Block>::decode(&mut genesis_rlp).unwrap();
        let mut block_rlp = hex!("f90262f901f9a075c371ba45999d87f4542326910a11af515897aebce5265d3f6acd1f1161f82fa01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa098f2dcd87c8ae4083e7017a05456c14eea4b1db2032126e27b3b1563d57d7cc0a08151d548273f6683169524b66ca9fe338b9ce42bc3540046c828fd939ae23bcba03f4e5c2ec5b2170b711d97ee755c160457bb58d8daa338e835ec02ae6860bbabb901000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000083020000018502540be40082a8798203e800a00000000000000000000000000000000000000000000000000000000000000000880000000000000000f863f861800a8405f5e10094100000000000000000000000000000000000000080801ba07e09e26678ed4fac08a249ebe8ed680bf9051a5e14ad223e4b2b9d26e0208f37a05f6e3f188e3e6eab7d7d3b6568f5eac7d687b08d307d3154ccd8c87b4630509bc0").as_slice();
        let block = SealedBlock::<Block>::decode(&mut block_rlp).unwrap();
        provider.insert_block(&genesis.try_recover().unwrap()).unwrap();
        provider.insert_block(&block.clone().try_recover().unwrap()).unwrap();
        provider
            .static_file_provider()
            .latest_writer(StaticFileSegment::Headers)
            .unwrap()
            .commit()
            .unwrap();
        {
            let static_file_provider = provider.static_file_provider();
            let mut receipts_writer =
                static_file_provider.latest_writer(StaticFileSegment::Receipts).unwrap();
            receipts_writer.increment_block(0).unwrap();
            receipts_writer.commit().unwrap();
        }
        provider.commit().unwrap();

        // variables
        let code = hex!("5a465a905090036002900360015500");
        let balance = U256::from(0x3635c9adc5dea00000u128);
        let code_hash = keccak256(code);
        // pre state
        let provider = factory.provider_rw().unwrap();

        let db_tx = provider.tx_ref();
        let acc1 = address!("0x1000000000000000000000000000000000000000");
        let acc1_info = Account { nonce: 0, balance: U256::ZERO, bytecode_hash: Some(code_hash) };
        let acc2 = address!("0xa94f5374fce5edbc8e2a8697c15331677e6ebf0b");
        let acc2_info = Account { nonce: 0, balance, bytecode_hash: None };

        db_tx.put::<tables::PlainAccountState>(acc1, acc1_info).unwrap();
        db_tx.put::<tables::PlainAccountState>(acc2, acc2_info).unwrap();
        db_tx.put::<tables::Bytecodes>(code_hash, Bytecode::new_raw(code.to_vec().into())).unwrap();
        provider.commit().unwrap();

        // execute
        let mut provider = factory.database_provider_rw().unwrap();

        // If there is a pruning configuration, then it's forced to use the database.
        // This way we test both cases.
        let modes = [None, Some(PruneModes::default())];
        let random_filter = ReceiptsLogPruneConfig(BTreeMap::from([(
            Address::random(),
            PruneMode::Before(100000),
        )]));

        // Tests node with database and node with static files
        for mut mode in modes {
            if let Some(mode) = &mut mode {
                // Simulating a full node where we write receipts to database
                mode.receipts_log_filter = random_filter.clone();
            }

            // Test Execution
            let mut execution_stage = stage();
            provider.set_prune_modes(mode.clone().unwrap_or_default());

            let result = execution_stage.execute(&provider, input).unwrap();
            provider.commit().unwrap();

            // Test Unwind
            provider = factory.database_provider_rw().unwrap();
            let mut stage = stage();
            provider.set_prune_modes(mode.clone().unwrap_or_default());

            let result = stage
                .unwind(
                    &provider,
                    UnwindInput { checkpoint: result.checkpoint, unwind_to: 0, bad_block: None },
                )
                .unwrap();

            provider.static_file_provider().commit().unwrap();

            assert_matches!(result, UnwindOutput {
                checkpoint: StageCheckpoint {
                    block_number: 0,
                    stage_checkpoint: Some(StageUnitCheckpoint::Execution(ExecutionCheckpoint {
                        block_range: CheckpointBlockRange {
                            from: 1,
                            to: 1,
                        },
                        progress: EntitiesCheckpoint {
                            processed: 0,
                            total
                        }
                    }))
                }
            } if total == block.gas_used);

            // assert unwind stage
            assert!(matches!(provider.basic_account(&acc1), Ok(Some(acc)) if acc == acc1_info));
            assert!(matches!(provider.basic_account(&acc2), Ok(Some(acc)) if acc == acc2_info));

            let miner_acc = address!("0x2adc25665018aa1fe0e6bc666dac8fc2697ff9ba");
            assert!(matches!(provider.basic_account(&miner_acc), Ok(None)));

            assert!(matches!(provider.receipt(0), Ok(None)));
        }
    }

    #[test]
    fn unwind_from_cancun_to_pre_cancun_is_rejected() {
        let chain_spec = Arc::new(
            ChainSpecBuilder::mainnet()
                .berlin_activated()
                .with_fork(EthereumHardfork::Cancun, ForkCondition::Timestamp(15))
                .build(),
        );
        let factory = create_test_provider_factory_with_chain_spec(chain_spec);
        let provider = factory.database_provider_rw().unwrap();

        let mut rng = generators::rng();
        let mut genesis = generators::random_block(
            &mut rng,
            0,
            generators::BlockParams { tx_count: Some(0), ..Default::default() },
        )
        .unseal();
        genesis.header.timestamp = 0;
        let genesis = genesis.seal_slow();

        let mut block_1 = generators::random_block(
            &mut rng,
            1,
            generators::BlockParams {
                parent: Some(genesis.hash()),
                tx_count: Some(0),
                ..Default::default()
            },
        )
        .unseal();
        block_1.header.timestamp = 10;
        let block_1 = block_1.seal_slow();

        let mut block_2 = generators::random_block(
            &mut rng,
            2,
            generators::BlockParams {
                parent: Some(block_1.hash()),
                tx_count: Some(0),
                ..Default::default()
            },
        )
        .unseal();
        block_2.header.timestamp = 20;
        let block_2 = block_2.seal_slow();

        provider.insert_block(&genesis.try_recover().unwrap()).unwrap();
        provider.insert_block(&block_1.try_recover().unwrap()).unwrap();
        provider.insert_block(&block_2.try_recover().unwrap()).unwrap();
        provider
            .static_file_provider()
            .latest_writer(StaticFileSegment::Headers)
            .unwrap()
            .commit()
            .unwrap();

        let mut execution_stage = stage();
        let err = execution_stage
            .unwind(
                &provider,
                UnwindInput { checkpoint: StageCheckpoint::new(2), unwind_to: 1, bad_block: None },
            )
            .unwrap_err();

        assert_matches!(err, StageError::Fatal(_));
        assert!(err.to_string().contains("across Cancun activation boundary"));
    }

    #[tokio::test]
    async fn test_selfdestruct() {
        let test_db = TestStageDB::default();
        let provider = test_db.factory.database_provider_rw().unwrap();
        let input = ExecInput { target: Some(1), checkpoint: None };
        let mut genesis_rlp = hex!("f901f8f901f3a00000000000000000000000000000000000000000000000000000000000000000a01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa0c9ceb8372c88cb461724d8d3d87e8b933f6fc5f679d4841800e662f4428ffd0da056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421a056e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421b90100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000008302000080830f4240808000a00000000000000000000000000000000000000000000000000000000000000000880000000000000000c0c0").as_slice();
        let genesis = SealedBlock::<Block>::decode(&mut genesis_rlp).unwrap();
        let mut block_rlp = hex!("f9025ff901f7a0c86e8cc0310ae7c531c758678ddbfd16fc51c8cef8cec650b032de9869e8b94fa01dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347942adc25665018aa1fe0e6bc666dac8fc2697ff9baa050554882fbbda2c2fd93fdc466db9946ea262a67f7a76cc169e714f105ab583da00967f09ef1dfed20c0eacfaa94d5cd4002eda3242ac47eae68972d07b106d192a0e3c8b47fbfc94667ef4cceb17e5cc21e3b1eebd442cebb27f07562b33836290db90100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000008302000001830f42408238108203e800a00000000000000000000000000000000000000000000000000000000000000000880000000000000000f862f860800a83061a8094095e7baea6a6c7c4c2dfeb977efac326af552d8780801ba072ed817487b84ba367d15d2f039b5fc5f087d0a8882fbdf73e8cb49357e1ce30a0403d800545b8fc544f92ce8124e2255f8c3c6af93f28243a120585d4c4c6a2a3c0").as_slice();
        let block = SealedBlock::<Block>::decode(&mut block_rlp).unwrap();
        provider.insert_block(&genesis.try_recover().unwrap()).unwrap();
        provider.insert_block(&block.clone().try_recover().unwrap()).unwrap();
        provider
            .static_file_provider()
            .latest_writer(StaticFileSegment::Headers)
            .unwrap()
            .commit()
            .unwrap();
        {
            let static_file_provider = provider.static_file_provider();
            let mut receipts_writer =
                static_file_provider.latest_writer(StaticFileSegment::Receipts).unwrap();
            receipts_writer.increment_block(0).unwrap();
            receipts_writer.commit().unwrap();
        }
        provider.commit().unwrap();

        // variables
        let caller_address = address!("0xa94f5374fce5edbc8e2a8697c15331677e6ebf0b");
        let destroyed_address = address!("0x095e7baea6a6c7c4c2dfeb977efac326af552d87");
        let beneficiary_address = address!("0x2adc25665018aa1fe0e6bc666dac8fc2697ff9ba");

        let code = hex!("73095e7baea6a6c7c4c2dfeb977efac326af552d8731ff00");
        let balance = U256::from(0x0de0b6b3a7640000u64);
        let code_hash = keccak256(code);

        // pre state
        let caller_info = Account { nonce: 0, balance, bytecode_hash: None };
        let destroyed_info =
            Account { nonce: 0, balance: U256::ZERO, bytecode_hash: Some(code_hash) };

        // set account
        let provider = test_db.factory.provider_rw().unwrap();
        provider.tx_ref().put::<tables::PlainAccountState>(caller_address, caller_info).unwrap();
        provider
            .tx_ref()
            .put::<tables::PlainAccountState>(destroyed_address, destroyed_info)
            .unwrap();
        provider
            .tx_ref()
            .put::<tables::Bytecodes>(code_hash, Bytecode::new_raw(code.to_vec().into()))
            .unwrap();
        // set storage to check when account gets destroyed.
        provider
            .tx_ref()
            .put::<tables::PlainStorageState>(
                destroyed_address,
                StorageEntry { key: B256::ZERO, value: U256::ZERO },
            )
            .unwrap();
        provider
            .tx_ref()
            .put::<tables::PlainStorageState>(
                destroyed_address,
                StorageEntry { key: B256::with_last_byte(1), value: U256::from(1u64) },
            )
            .unwrap();

        provider.commit().unwrap();

        // execute
        let provider = test_db.factory.database_provider_rw().unwrap();
        let mut execution_stage = stage();
        let _ = execution_stage.execute(&provider, input).unwrap();
        provider.commit().unwrap();

        // assert unwind stage
        let provider = test_db.factory.database_provider_rw().unwrap();
        assert!(matches!(provider.basic_account(&destroyed_address), Ok(None)));

        assert!(matches!(
            provider.tx_ref().get::<tables::PlainStorageState>(destroyed_address),
            Ok(None)
        ));
        // drops tx so that it returns write privilege to test_tx
        drop(provider);
        let plain_accounts = test_db.table::<tables::PlainAccountState>().unwrap();
        let plain_storage = test_db.table::<tables::PlainStorageState>().unwrap();

        assert_eq!(
            plain_accounts,
            vec![
                (
                    beneficiary_address,
                    Account {
                        nonce: 0,
                        balance: U256::from(0x1bc16d674eca30a0u64),
                        bytecode_hash: None
                    }
                ),
                (
                    caller_address,
                    Account {
                        nonce: 1,
                        balance: U256::from(0xde0b6b3a761cf60u64),
                        bytecode_hash: None
                    }
                )
            ]
        );
        assert!(plain_storage.is_empty());

        let account_changesets = test_db.table::<tables::AccountChangeSets>().unwrap();
        let storage_changesets = test_db.table::<tables::StorageChangeSets>().unwrap();

        assert_eq!(
            account_changesets,
            vec![
                (
                    block.number,
                    AccountBeforeTx { address: destroyed_address, info: Some(destroyed_info) },
                ),
                (block.number, AccountBeforeTx { address: beneficiary_address, info: None }),
                (
                    block.number,
                    AccountBeforeTx { address: caller_address, info: Some(caller_info) }
                ),
            ]
        );

        assert_eq!(
            storage_changesets,
            vec![
                (
                    (block.number, destroyed_address).into(),
                    StorageEntry { key: B256::ZERO, value: U256::ZERO }
                ),
                (
                    (block.number, destroyed_address).into(),
                    StorageEntry { key: B256::with_last_byte(1), value: U256::from(1u64) }
                )
            ]
        );
    }

    #[test]
    fn test_ensure_consistency_with_skipped_receipts() {
        // Test that ensure_consistency allows the case where receipts are intentionally
        // skipped. When receipts are skipped, blocks are still incremented in static files
        // but no receipt data is written.

        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Setup with block 1
        let provider_rw = factory.database_provider_rw().unwrap();
        let mut rng = generators::rng();
        let genesis = generators::random_block(&mut rng, 0, Default::default());
        provider_rw
            .insert_block(&genesis.try_recover().unwrap())
            .expect("failed to insert genesis");
        let block = generators::random_block(
            &mut rng,
            1,
            generators::BlockParams { tx_count: Some(2), ..Default::default() },
        );
        provider_rw.insert_block(&block.try_recover().unwrap()).expect("failed to insert block");

        let static_file_provider = provider_rw.static_file_provider();
        static_file_provider.latest_writer(StaticFileSegment::Headers).unwrap().commit().unwrap();

        // Simulate skipped receipts: increment block in receipts static file but don't write
        // receipts
        {
            let mut receipts_writer =
                static_file_provider.latest_writer(StaticFileSegment::Receipts).unwrap();
            receipts_writer.increment_block(0).unwrap();
            receipts_writer.increment_block(1).unwrap();
            receipts_writer.commit().unwrap();
        } // Explicitly drop receipts_writer here

        provider_rw.commit().expect("failed to commit");

        // Verify blocks are incremented but no receipts written
        assert_eq!(
            factory
                .static_file_provider()
                .get_highest_static_file_block(StaticFileSegment::Receipts),
            Some(1)
        );
        assert_eq!(
            factory.static_file_provider().get_highest_static_file_tx(StaticFileSegment::Receipts),
            None
        );

        // Create execution stage
        let stage = stage();

        // Run ensure_consistency - should NOT error
        // Block numbers match (both at 1), but tx numbers don't (database has txs, static files
        // don't) This is fine - receipts are being skipped
        let provider = factory.provider().unwrap();
        stage
            .ensure_consistency(&provider, 1, None)
            .expect("ensure_consistency should succeed when receipts are intentionally skipped");
    }

    const ACCOUNT_A: Address = address!("0x00000000000000000000000000000000000000a1");
    const ACCOUNT_B: Address = address!("0x00000000000000000000000000000000000000b2");

    /// Reverts for two blocks: account A changes in both, its slot 2 in the second. Account B only
    /// has slot 1 changed in the first block, then is deleted in the second.
    fn two_block_reverts() -> Reverts {
        let info = |nonce| AccountInfo { nonce, ..Default::default() };
        BundleState::new(
            [
                (ACCOUNT_A, Some(info(0)), Some(info(2)), Default::default()),
                (ACCOUNT_B, Some(info(0)), None, Default::default()),
            ],
            vec![
                vec![
                    (ACCOUNT_A, Some(Some(info(0))), vec![]),
                    (ACCOUNT_B, None, vec![(U256::from(1), U256::ZERO)]),
                ],
                vec![
                    (ACCOUNT_A, Some(Some(info(1))), vec![(U256::from(2), U256::ZERO)]),
                    (ACCOUNT_B, Some(None), vec![]),
                ],
            ],
            [],
        )
        .reverts
    }

    fn v2_factory_with_checkpoints(
        checkpoints: &[(StageId, BlockNumber)],
    ) -> ProviderFactory<MockNodeTypesWithDB> {
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());
        let provider = factory.database_provider_rw().unwrap();
        for (id, block) in checkpoints {
            provider.save_stage_checkpoint(*id, StageCheckpoint::new(*block)).unwrap();
        }
        provider.commit().unwrap();
        factory
    }

    fn checkpoint(factory: &ProviderFactory<MockNodeTypesWithDB>, id: StageId) -> BlockNumber {
        factory
            .provider()
            .unwrap()
            .get_stage_checkpoint(id)
            .unwrap()
            .unwrap_or_default()
            .block_number
    }

    fn account_history(
        factory: &ProviderFactory<MockNodeTypesWithDB>,
        address: Address,
    ) -> Vec<BlockNumber> {
        let shards = factory.rocksdb_provider().account_history_shards(address).unwrap();
        shards.into_iter().flat_map(|(_, blocks)| blocks.iter().collect::<Vec<_>>()).collect()
    }

    fn storage_history(
        factory: &ProviderFactory<MockNodeTypesWithDB>,
        address: Address,
        slot: u64,
    ) -> Vec<BlockNumber> {
        let key = B256::from(U256::from(slot));
        let shards = factory.rocksdb_provider().storage_history_shards(address, key).unwrap();
        shards.into_iter().flat_map(|(_, blocks)| blocks.iter().collect::<Vec<_>>()).collect()
    }

    #[test]
    fn lockstep_indexing_writes_batch_history() {
        let factory = v2_factory_with_checkpoints(&[
            (StageId::Execution, 10),
            (StageId::IndexAccountHistory, 10),
            (StageId::IndexStorageHistory, 10),
        ]);

        let provider = factory.database_provider_rw().unwrap();
        index_history_in_lockstep(&provider, 11..=12, &two_block_reverts(), 4).unwrap();
        provider.commit().unwrap();

        assert_eq!(account_history(&factory, ACCOUNT_A), vec![11, 12]);
        // B's account info only changes when it is deleted in block 12.
        assert_eq!(account_history(&factory, ACCOUNT_B), vec![12]);
        assert_eq!(storage_history(&factory, ACCOUNT_A, 2), vec![12]);
        assert_eq!(storage_history(&factory, ACCOUNT_B, 1), vec![11]);
        assert_eq!(checkpoint(&factory, StageId::IndexAccountHistory), 12);
        assert_eq!(checkpoint(&factory, StageId::IndexStorageHistory), 12);
    }

    #[test]
    fn lockstep_indexing_leaves_lagging_index_stage_alone() {
        // Storage history was only indexed up to block 7, so blocks 8-10 still need the stage.
        let factory = v2_factory_with_checkpoints(&[
            (StageId::Execution, 10),
            (StageId::IndexAccountHistory, 10),
            (StageId::IndexStorageHistory, 7),
        ]);

        let provider = factory.database_provider_rw().unwrap();
        index_history_in_lockstep(&provider, 11..=12, &two_block_reverts(), 4).unwrap();
        provider.commit().unwrap();

        assert_eq!(account_history(&factory, ACCOUNT_A), vec![11, 12]);
        assert_eq!(checkpoint(&factory, StageId::IndexAccountHistory), 12);
        assert_eq!(storage_history(&factory, ACCOUNT_A, 2), Vec::<BlockNumber>::new());
        assert_eq!(checkpoint(&factory, StageId::IndexStorageHistory), 7);
    }

    #[test]
    fn lockstep_indexing_leaves_initial_sync_to_index_stages() {
        let factory = v2_factory_with_checkpoints(&[
            (StageId::Execution, 0),
            (StageId::IndexAccountHistory, 0),
            (StageId::IndexStorageHistory, 0),
        ]);

        let provider = factory.database_provider_rw().unwrap();
        index_history_in_lockstep(&provider, 1..=2, &two_block_reverts(), 4).unwrap();
        provider.commit().unwrap();

        assert_eq!(account_history(&factory, ACCOUNT_A), Vec::<BlockNumber>::new());
        assert_eq!(checkpoint(&factory, StageId::IndexAccountHistory), 0);
        assert_eq!(checkpoint(&factory, StageId::IndexStorageHistory), 0);
    }

    const COINBASE: Address = address!("0x00000000000000000000000000000000000000c0");

    /// v2 database with a pre-merge chain of empty blocks on an empty genesis. Every block pays
    /// the 2 ETH block reward to `COINBASE`, so that account changes in each block.
    fn v2_factory_with_empty_blocks(
        count: u64,
    ) -> (ProviderFactory<MockNodeTypesWithDB>, Arc<reth_chainspec::ChainSpec>) {
        let chain_spec = Arc::new(
            ChainSpecBuilder::default()
                .chain(reth_chainspec::Chain::mainnet())
                .genesis(Default::default())
                .berlin_activated()
                .build(),
        );
        let factory = create_test_provider_factory_with_chain_spec(chain_spec.clone());
        init_genesis_with_settings(&factory, StorageSettings::v2()).unwrap();

        let provider = factory.provider_rw().unwrap();
        let mut parent_hash = chain_spec.genesis_hash();
        for number in 1..=count {
            let header = alloy_consensus::Header {
                parent_hash,
                number,
                timestamp: number,
                beneficiary: COINBASE,
                difficulty: U256::from(1),
                gas_limit: 30_000_000,
                ommers_hash: alloy_consensus::EMPTY_OMMER_ROOT_HASH,
                transactions_root: alloy_consensus::EMPTY_ROOT_HASH,
                receipts_root: alloy_consensus::EMPTY_ROOT_HASH,
                ..Default::default()
            };
            let block = SealedBlock::seal_slow(Block { header, body: Default::default() });
            parent_hash = block.hash();
            provider.insert_block(&block.try_recover().unwrap()).unwrap();
        }
        // Inserting blocks moves every stage checkpoint to the new tip; nothing has run yet.
        for id in [
            StageId::Execution,
            StageId::IndexStorageHistory,
            StageId::IndexAccountHistory,
            StageId::Finish,
        ] {
            provider.save_stage_checkpoint(id, StageCheckpoint::new(0)).unwrap();
        }
        provider.commit().unwrap();
        (factory, chain_spec)
    }

    fn v2_stage(
        chain_spec: &Arc<reth_chainspec::ChainSpec>,
        thresholds: ExecutionStageThresholds,
    ) -> ExecutionStage<EthEvmConfig> {
        ExecutionStage::new(
            EthEvmConfig::new(chain_spec.clone()),
            Arc::new(EthBeaconConsensus::new(chain_spec.clone())),
            thresholds,
            MERKLE_STAGE_DEFAULT_REBUILD_THRESHOLD,
            ExExManagerHandle::empty(),
        )
    }

    fn execute_to(
        factory: &ProviderFactory<MockNodeTypesWithDB>,
        chain_spec: &Arc<reth_chainspec::ChainSpec>,
        target: BlockNumber,
    ) {
        let mut stage = v2_stage(chain_spec, ExecutionStageThresholds::default());
        assert_eq!(execute_stage_to(factory, &mut stage, target), 1);
    }

    /// Runs the stage up to `target`, committing after every batch as the pipeline does. Returns
    /// the number of batches.
    fn execute_stage_to(
        factory: &ProviderFactory<MockNodeTypesWithDB>,
        stage: &mut ExecutionStage<EthEvmConfig>,
        target: BlockNumber,
    ) -> usize {
        let mut batches = 0;
        loop {
            let provider = factory.database_provider_rw().unwrap();
            let checkpoint = provider.get_stage_checkpoint(StageId::Execution).unwrap();
            let output =
                stage.execute(&provider, ExecInput { target: Some(target), checkpoint }).unwrap();
            provider.save_stage_checkpoint(StageId::Execution, output.checkpoint).unwrap();
            provider.commit().unwrap();
            batches += 1;
            if output.done {
                return batches
            }
        }
    }

    fn run_index_stages_to(factory: &ProviderFactory<MockNodeTypesWithDB>, target: BlockNumber) {
        let provider = factory.database_provider_rw().unwrap();
        for (id, output) in [
            (StageId::IndexStorageHistory, {
                let checkpoint =
                    provider.get_stage_checkpoint(StageId::IndexStorageHistory).unwrap();
                IndexStorageHistoryStage::default()
                    .execute(&provider, ExecInput { target: Some(target), checkpoint })
                    .unwrap()
            }),
            (StageId::IndexAccountHistory, {
                let checkpoint =
                    provider.get_stage_checkpoint(StageId::IndexAccountHistory).unwrap();
                IndexAccountHistoryStage::default()
                    .execute(&provider, ExecInput { target: Some(target), checkpoint })
                    .unwrap()
            }),
        ] {
            provider.save_stage_checkpoint(id, output.checkpoint).unwrap();
        }
        provider.commit().unwrap();
    }

    #[test]
    fn execution_indexes_history_in_lockstep_after_initial_sync() {
        let (factory, chain_spec) = v2_factory_with_empty_blocks(2);

        // Initial sync: the index stages build the index in bulk after Execution.
        execute_to(&factory, &chain_spec, 1);
        assert_eq!(checkpoint(&factory, StageId::IndexAccountHistory), 0);
        assert_eq!(account_history(&factory, COINBASE), Vec::<BlockNumber>::new());
        run_index_stages_to(&factory, 1);
        assert_eq!(account_history(&factory, COINBASE), vec![1]);

        // Next run: Execution indexes block 2 itself, so the index stages have nothing left.
        execute_to(&factory, &chain_spec, 2);
        assert_eq!(checkpoint(&factory, StageId::IndexAccountHistory), 2);
        assert_eq!(checkpoint(&factory, StageId::IndexStorageHistory), 2);
        assert_eq!(account_history(&factory, COINBASE), vec![1, 2]);
        run_index_stages_to(&factory, 2);
        assert_eq!(account_history(&factory, COINBASE), vec![1, 2]);

        // While Finish still reports block 1, its state comes from the index of block 2.
        let provider = factory.database_provider_rw().unwrap();
        provider.save_stage_checkpoint(StageId::Finish, StageCheckpoint::new(1)).unwrap();
        provider.commit().unwrap();
        let state = factory.provider().unwrap().try_into_history_at_block(1).unwrap();
        let reward = U256::from(2_000_000_000_000_000_000u128);
        assert_eq!(
            state.basic_account(&COINBASE).unwrap().map(|account| account.balance),
            Some(reward)
        );
    }

    #[test]
    fn prewarm_executes_transactions_on_an_older_state() {
        let (factory, block, _) = factory_with_sanity_block();
        let block = block.try_recover().unwrap();
        let evm_config =
            EthEvmConfig::new(Arc::new(ChainSpecBuilder::mainnet().berlin_activated().build()));
        let stop = AtomicBool::new(false);
        let prewarm_block = || {
            prewarm::prewarm_block(&evm_config, factory.latest().unwrap(), &block, || {
                stop.load(std::sync::atomic::Ordering::Relaxed)
            })
        };

        assert_eq!(prewarm_block(), 1);

        // In the committed state the sender is ahead of the nonce of its transaction and cannot
        // pay for it, as when the block is executed for real later in the batch.
        let provider = factory.provider_rw().unwrap();
        provider
            .tx_ref()
            .put::<tables::PlainAccountState>(
                block.senders()[0],
                Account { nonce: 7, balance: U256::ZERO, bytecode_hash: None },
            )
            .unwrap();
        provider.commit().unwrap();
        assert_eq!(prewarm_block(), 1);

        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(prewarm_block(), 0);
    }

    #[test]
    fn prewarm_does_not_change_what_execution_writes() {
        const BLOCKS: u64 = 60;
        let reward = U256::from(2_000_000_000_000_000_000u128);
        let batches_of_seven = ExecutionStageThresholds {
            max_blocks: Some(7),
            max_changes: None,
            max_cumulative_gas: None,
            max_duration: None,
        };

        // More threads than blocks in a batch, and a failing state factory: either way the stage
        // has to end up where it does without prewarming.
        type MakePrewarm = fn(&ProviderFactory<MockNodeTypesWithDB>) -> ExecutionPrewarm;
        let prewarms: [Option<MakePrewarm>; 3] = [
            None,
            Some(|factory| {
                let factory = factory.clone();
                ExecutionPrewarm::new(move || factory.latest(), 3)
            }),
            Some(|_| ExecutionPrewarm::new(|| Err(ProviderError::UnsupportedProvider), 2)),
        ];
        for prewarm in prewarms {
            let (factory, chain_spec) = v2_factory_with_empty_blocks(BLOCKS);
            execute_to(&factory, &chain_spec, 1);
            run_index_stages_to(&factory, 1);

            let mut stage = v2_stage(&chain_spec, batches_of_seven.clone());
            if let Some(prewarm) = prewarm {
                stage = stage.with_prewarm(prewarm(&factory));
            }
            // 59 blocks, and a batch ends with the eighth block: the threshold counts from zero.
            assert_eq!(execute_stage_to(&factory, &mut stage, BLOCKS), 8);

            assert_eq!(checkpoint(&factory, StageId::Execution), BLOCKS);
            assert_eq!(checkpoint(&factory, StageId::IndexAccountHistory), BLOCKS);
            assert_eq!(account_history(&factory, COINBASE), (1..=BLOCKS).collect::<Vec<_>>());
            assert_eq!(
                factory.latest().unwrap().basic_account(&COINBASE).unwrap().map(|a| a.balance),
                Some(reward * U256::from(BLOCKS))
            );
        }
    }
}
