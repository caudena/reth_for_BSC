use super::overlay::{Overlay, OverlayBuilder, OverlaySource};
use crate::{
    AccountReader, BlockHashReader, ChangeSetReader, EitherReader, HashedPostStateProvider,
    ProviderError, RocksDBProviderFactory, StateProvider, StateRootProvider,
};
use alloy_eips::merge::EPOCH_SLOTS;
use alloy_primitives::{Address, BlockNumber, Bytes, StorageKey, StorageValue, B256};
use reth_db_api::{
    cursor::{DbCursorRO, DbDupCursorRO},
    models::BlockNumberAddress,
    table::Table,
    tables,
    transaction::DbTx,
    BlockNumberList,
};
use reth_primitives_traits::{Account, Bytecode, NodePrimitives};
use reth_storage_api::{
    BlockNumReader, BytecodeReader, DBProvider, NodePrimitivesProvider, PruneCheckpointReader,
    StageCheckpointReader, StateProofProvider, StorageChangeSetReader, StorageRootProvider,
    StorageSettingsCache,
};
use reth_storage_errors::provider::ProviderResult;
use reth_trie::{
    hashed_cursor::HashedPostStateCursorFactory,
    proof::{Proof, StorageProof},
    trie_cursor::InMemoryTrieCursorFactory,
    updates::TrieUpdates,
    witness::TrieWitness,
    AccountProof, ExecutionWitnessMode, HashedPostState, HashedStorage, KeccakKeyHasher,
    MultiProof, MultiProofTargets, StateRoot, StorageMultiProof, StorageRoot, TrieInput,
    TrieInputSorted,
};
use reth_trie_db::{
    ChangesetCache, DatabaseProof, DatabaseStateRoot, DatabaseStorageProof, DatabaseStorageRoot,
};

use std::{fmt::Debug, marker::PhantomData, sync::Arc};

/// Largest unindexed range that historical reads scan instead of failing with
/// [`ProviderError::HistoryStateInconsistent`].
///
/// The scan does one changeset lookup per unindexed block for every key that reaches it, and most
/// keys (those untouched in the range) scan all of it, so read latency grows linearly with this.
const MAX_PIPELINE_GAP_FOR_FALLBACK: BlockNumber = 100_000;

type DbStateRoot<'a, TX, A> = StateRoot<
    reth_trie_db::DatabaseTrieCursorFactory<&'a TX, A>,
    reth_trie_db::DatabaseHashedCursorFactory<&'a TX>,
>;
type DbStorageRoot<'a, TX, A> = StorageRoot<
    reth_trie_db::DatabaseTrieCursorFactory<&'a TX, A>,
    reth_trie_db::DatabaseHashedCursorFactory<&'a TX>,
>;
type DbStorageProof<'a, TX, A> = StorageProof<
    'static,
    reth_trie_db::DatabaseTrieCursorFactory<&'a TX, A>,
    reth_trie_db::DatabaseHashedCursorFactory<&'a TX>,
>;
type DbProof<'a, TX, A> = Proof<
    reth_trie_db::DatabaseTrieCursorFactory<&'a TX, A>,
    reth_trie_db::DatabaseHashedCursorFactory<&'a TX>,
>;

/// Result of a history lookup for an account or storage slot.
///
/// Indicates where to find the historical value for a given key at a specific block.
#[derive(Debug, Eq, PartialEq)]
pub enum HistoryInfo {
    /// The key is written to, but only after our block (not yet written at the target block). Or
    /// it has never been written.
    NotYetWritten,
    /// The chunk contains an entry for a write after our block at the given block number.
    /// The value should be looked up in the changeset at this block.
    InChangeset(u64),
    /// The chunk does not contain an entry for a write after our block. This can only
    /// happen if this is the last chunk, so we need to look in the plain state.
    InPlainState,
    /// The key may have been written, but due to pruning we may not have changesets and
    /// history, so we need to make a plain state lookup.
    MaybeInPlainState,
}

impl HistoryInfo {
    /// Determines where to find the historical value based on computed shard lookup results.
    ///
    /// This is a pure function shared by both MDBX and `RocksDB` backends.
    ///
    /// # Arguments
    /// * `found_block` - The block number from the shard lookup
    /// * `is_before_first_write` - True if the target block is before the first write to this key.
    ///   This should be computed as: `rank == 0 && found_block != Some(block_number) &&
    ///   !has_previous_shard` where `has_previous_shard` comes from a lazy `cursor.prev()` check.
    /// * `lowest_available` - Lowest block where history is available (pruning boundary)
    pub const fn from_lookup(
        found_block: Option<u64>,
        is_before_first_write: bool,
        lowest_available: Option<BlockNumber>,
    ) -> Self {
        if is_before_first_write {
            if let (Some(_), Some(block_number)) = (lowest_available, found_block) {
                // The key may have been written, but due to pruning we may not have changesets
                // and history, so we need to make a changeset lookup.
                return Self::InChangeset(block_number)
            }
            // The key is written to, but only after our block.
            return Self::NotYetWritten
        }

        if let Some(block_number) = found_block {
            // The chunk contains an entry for a write after our block, return it.
            Self::InChangeset(block_number)
        } else {
            // The chunk does not contain an entry for a write after our block. This can only
            // happen if this is the last chunk and so we need to look in the plain state.
            Self::InPlainState
        }
    }
}

/// State provider for a given block number which takes a tx reference.
///
/// Historical state provider accesses the state at the start of the provided block number.
/// It means that all changes made in the provided block number are not included.
///
/// Historical state provider reads the following tables:
/// - [`tables::AccountsHistory`]
/// - [`tables::Bytecodes`]
/// - [`tables::StoragesHistory`]
/// - [`tables::AccountChangeSets`]
/// - [`tables::StorageChangeSets`]
#[derive(Debug)]
pub struct HistoricalStateProviderRef<
    'b,
    Provider,
    N: NodePrimitives = <Provider as NodePrimitivesProvider>::Primitives,
> where
    Provider: NodePrimitivesProvider<Primitives = N>,
{
    /// Database provider
    provider: &'b Provider,
    /// Changeset cache handle for retrieving trie changesets.
    changeset_cache: ChangesetCache,
    /// Block number is main index for the history state of accounts and storages.
    block_number: BlockNumber,
    /// Lowest blocks at which different parts of the state are available.
    lowest_available_blocks: LowestAvailableBlocks,
    /// Cached pipeline consistency info. When the Execution stage checkpoint is ahead of the
    /// history index checkpoint, `PlainState` has been advanced beyond history coverage and the
    /// `InPlainState` fallback would return data from a future block. The history index
    /// checkpoints also bound which `RocksDB` history entries are visible.
    pipeline_consistency: PipelineConsistency,
    /// Marker for the provider's node primitives.
    _primitives: PhantomData<N>,
}

impl<'b, Provider, N> HistoricalStateProviderRef<'b, Provider, N>
where
    Provider: DBProvider
        + ChangeSetReader
        + StorageChangeSetReader
        + BlockNumReader
        + NodePrimitivesProvider<Primitives = N>,
    N: NodePrimitives,
{
    /// Create new `StateProvider` for historical block number
    pub fn new(
        provider: &'b Provider,
        block_number: BlockNumber,
        changeset_cache: ChangesetCache,
    ) -> Self {
        Self {
            provider,
            changeset_cache,
            block_number,
            lowest_available_blocks: Default::default(),
            pipeline_consistency: Default::default(),
            _primitives: PhantomData,
        }
    }

    /// Create new `StateProvider` for historical block number and lowest block numbers at which
    /// account & storage histories are available.
    pub const fn new_with_lowest_available_blocks(
        provider: &'b Provider,
        block_number: BlockNumber,
        lowest_available_blocks: LowestAvailableBlocks,
        changeset_cache: ChangesetCache,
    ) -> Self {
        Self {
            provider,
            changeset_cache,
            block_number,
            lowest_available_blocks,
            pipeline_consistency: PipelineConsistency {
                execution_tip: None,
                account_history_tip: None,
                storage_history_tip: None,
            },
            _primitives: PhantomData,
        }
    }

    /// Set the pipeline consistency info for detecting stale `InPlainState` reads during
    /// pipeline sync.
    pub const fn with_pipeline_consistency(
        mut self,
        pipeline_consistency: PipelineConsistency,
    ) -> Self {
        self.pipeline_consistency = pipeline_consistency;
        self
    }

    /// Lookup an account in the `AccountsHistory` table using `EitherReader`.
    pub fn account_history_lookup(&self, address: Address) -> ProviderResult<HistoryInfo>
    where
        Provider: StorageSettingsCache + RocksDBProviderFactory + NodePrimitivesProvider,
    {
        if !self.lowest_available_blocks.is_account_history_available(self.block_number) {
            return Err(ProviderError::StateAtBlockPruned(self.block_number))
        }

        let visible_tip =
            self.history_visible_tip(self.pipeline_consistency.account_history_tip)?;

        self.provider.with_rocksdb_snapshot(|rocksdb_ref| {
            let mut reader = EitherReader::new_accounts_history(self.provider, rocksdb_ref)?;
            reader.account_history_info(
                address,
                self.block_number,
                self.lowest_available_blocks.account_history_block_number,
                visible_tip,
            )
        })
    }

    /// Lookup a storage key in the `StoragesHistory` table using `EitherReader`.
    ///
    /// `lookup_key` is always a plain (unhashed) storage key.
    pub fn storage_history_lookup(
        &self,
        address: Address,
        lookup_key: B256,
    ) -> ProviderResult<HistoryInfo>
    where
        Provider: StorageSettingsCache + RocksDBProviderFactory + NodePrimitivesProvider,
    {
        if !self.lowest_available_blocks.is_storage_history_available(self.block_number) {
            return Err(ProviderError::StateAtBlockPruned(self.block_number))
        }

        let visible_tip =
            self.history_visible_tip(self.pipeline_consistency.storage_history_tip)?;

        self.provider.with_rocksdb_snapshot(|rocksdb_ref| {
            let mut reader = EitherReader::new_storages_history(self.provider, rocksdb_ref)?;
            reader.storage_history_info(
                address,
                lookup_key,
                self.block_number,
                self.lowest_available_blocks.storage_history_block_number,
                visible_tip,
            )
        })
    }

    /// Returns the highest block whose `RocksDB` history entries this provider may use.
    ///
    /// `RocksDB` is committed before MDBX, so every entry up to the history index checkpoint in
    /// this provider's MDBX snapshot is present, while entries above it may belong to a write the
    /// snapshot can't see yet. Without checkpoint info, falls back to the best block.
    fn history_visible_tip(&self, history_tip: Option<BlockNumber>) -> ProviderResult<BlockNumber> {
        match (self.pipeline_consistency.execution_tip, history_tip) {
            (_, Some(tip)) => Ok(tip),
            // The history index stage has never run, so nothing is indexed.
            (Some(_), None) => Ok(0),
            (None, None) => self.provider.best_block_number(),
        }
    }

    fn earliest_account_changeset_from(
        &self,
        address: Address,
        from_block: BlockNumber,
        through_block: BlockNumber,
    ) -> ProviderResult<Option<(BlockNumber, Option<Account>)>>
    where
        Provider: StorageSettingsCache,
    {
        if from_block > through_block {
            return Ok(None)
        }

        if self.provider.cached_storage_settings().storage_v2 {
            for block in from_block..=through_block {
                if let Some(account_before) =
                    self.provider.get_account_before_block(block, address)?
                {
                    return Ok(Some((block, account_before.info)))
                }
            }
            return Ok(None)
        }

        let mut cursor = self.tx().cursor_dup_read::<tables::AccountChangeSets>()?;
        for block in from_block..=through_block {
            if let Some(account_before) = cursor.seek_by_key_subkey(block, address)? &&
                account_before.address == address
            {
                return Ok(Some((block, account_before.info)))
            }
        }

        Ok(None)
    }

    fn earliest_storage_changeset_from(
        &self,
        address: Address,
        storage_key: StorageKey,
        from_block: BlockNumber,
        through_block: BlockNumber,
    ) -> ProviderResult<Option<(BlockNumber, StorageValue)>>
    where
        Provider: StorageSettingsCache,
    {
        if from_block > through_block {
            return Ok(None)
        }

        if self.provider.cached_storage_settings().storage_v2 {
            for block in from_block..=through_block {
                if let Some(entry) =
                    self.provider.get_storage_before_block(block, address, storage_key)?
                {
                    return Ok(Some((block, entry.value)))
                }
            }
            return Ok(None)
        }

        let mut cursor = self.tx().cursor_dup_read::<tables::StorageChangeSets>()?;
        for block in from_block..=through_block {
            if let Some(entry) =
                cursor.seek_by_key_subkey(BlockNumberAddress((block, address)), storage_key)? &&
                entry.key == storage_key
            {
                return Ok(Some((block, entry.value)))
            }
        }

        Ok(None)
    }

    /// Whether a key the history index reports as never written may still have been written in
    /// the unindexed range before `self.block_number`.
    const fn may_be_written_in_gap(
        &self,
        inconsistency: Option<(BlockNumber, BlockNumber)>,
    ) -> bool {
        match inconsistency {
            Some((_, history_tip)) => self.block_number > history_tip.saturating_add(1),
            None => false,
        }
    }

    const fn pipeline_gap_error(
        &self,
        execution_tip: BlockNumber,
        history_tip: BlockNumber,
    ) -> ProviderError {
        ProviderError::HistoryStateInconsistent {
            block: self.block_number,
            execution_tip,
            history_tip,
        }
    }

    fn account_from_pipeline_gap(
        &self,
        address: Address,
        execution_tip: BlockNumber,
        history_tip: BlockNumber,
    ) -> ProviderResult<Option<Option<Account>>>
    where
        Provider: StorageSettingsCache,
    {
        if execution_tip.saturating_sub(history_tip) > MAX_PIPELINE_GAP_FOR_FALLBACK {
            return Err(self.pipeline_gap_error(execution_tip, history_tip))
        }

        let first_unindexed_block = history_tip.saturating_add(1);
        let scan_from = first_unindexed_block.max(self.block_number);
        match self.earliest_account_changeset_from(address, scan_from, execution_tip)? {
            None => Ok(None),
            Some((_, account_before)) => Ok(Some(account_before)),
        }
    }

    fn storage_from_pipeline_gap(
        &self,
        address: Address,
        storage_key: StorageKey,
        execution_tip: BlockNumber,
        history_tip: BlockNumber,
    ) -> ProviderResult<Option<StorageValue>>
    where
        Provider: StorageSettingsCache,
    {
        if execution_tip.saturating_sub(history_tip) > MAX_PIPELINE_GAP_FOR_FALLBACK {
            return Err(self.pipeline_gap_error(execution_tip, history_tip))
        }

        let first_unindexed_block = history_tip.saturating_add(1);
        let scan_from = first_unindexed_block.max(self.block_number);
        match self.earliest_storage_changeset_from(
            address,
            storage_key,
            scan_from,
            execution_tip,
        )? {
            None => Ok(None),
            Some((_, value_before)) => Ok(Some(value_before)),
        }
    }

    /// Resolves a storage value by looking up the given key in history, changesets, or
    /// plain state.
    ///
    /// `lookup_key` is always a plain (unhashed) storage key.
    fn storage_by_lookup_key(
        &self,
        address: Address,
        lookup_key: B256,
    ) -> ProviderResult<Option<StorageValue>>
    where
        Provider: StorageSettingsCache + RocksDBProviderFactory + NodePrimitivesProvider,
    {
        match self.storage_history_lookup(address, lookup_key)? {
            HistoryInfo::NotYetWritten
                if !self
                    .may_be_written_in_gap(self.pipeline_consistency.storage_inconsistency()) =>
            {
                Ok(None)
            }
            HistoryInfo::InChangeset(changeset_block_number) => self
                .provider
                .get_storage_before_block(changeset_block_number, address, lookup_key)?
                .ok_or_else(|| ProviderError::StorageChangesetNotFound {
                    block_number: changeset_block_number,
                    address,
                    storage_key: Box::new(lookup_key),
                })
                .map(|entry| entry.value)
                .map(Some),
            // A slot first written inside the unindexed range has no index entry yet, so it can
            // come back as `NotYetWritten` even though it is set at this block.
            HistoryInfo::NotYetWritten |
            HistoryInfo::InPlainState |
            HistoryInfo::MaybeInPlainState => {
                if let Some((exec_tip, hist_tip)) =
                    self.pipeline_consistency.storage_inconsistency() &&
                    let Some(value) =
                        self.storage_from_pipeline_gap(address, lookup_key, exec_tip, hist_tip)?
                {
                    return Ok(Some(value))
                }
                if self.provider.cached_storage_settings().use_hashed_state() {
                    let hashed_address = alloy_primitives::keccak256(address);
                    let hashed_slot = alloy_primitives::keccak256(lookup_key);
                    Ok(self
                        .tx()
                        .cursor_dup_read::<tables::HashedStorages>()?
                        .seek_by_key_subkey(hashed_address, hashed_slot)?
                        .filter(|entry| entry.key == hashed_slot)
                        .map(|entry| entry.value)
                        .or(Some(StorageValue::ZERO)))
                } else {
                    Ok(self
                        .tx()
                        .cursor_dup_read::<tables::PlainStorageState>()?
                        .seek_by_key_subkey(address, lookup_key)?
                        .filter(|entry| entry.key == lookup_key)
                        .map(|entry| entry.value)
                        .or(Some(StorageValue::ZERO)))
                }
            }
        }
    }

    /// Checks and returns `true` if distance to historical block exceeds the provided limit.
    fn check_distance_against_limit(&self, limit: u64) -> ProviderResult<bool> {
        let tip = self.provider.last_block_number()?;

        Ok(tip.saturating_sub(self.block_number) > limit)
    }

    fn build_overlay(&self, input: TrieInputSorted) -> ProviderResult<TrieInputSorted>
    where
        Provider:
            BlockHashReader + PruneCheckpointReader + StageCheckpointReader + StorageSettingsCache,
    {
        if self.check_distance_against_limit(EPOCH_SLOTS)? {
            tracing::warn!(
                target: "providers::historical_sp",
                target = self.block_number,
                "Attempt to calculate state root for an old block might result in OOM"
            );
        }

        // Historical providers expose state at the start of `self.block_number`, so the overlay
        // builder needs the previous canonical block hash to preserve those semantics.
        let target_block = self.block_number.saturating_sub(1);
        let anchor_hash = self
            .provider
            .block_hash(target_block)?
            .ok_or_else(|| ProviderError::HeaderNotFound(target_block.into()))?;

        let TrieInputSorted { nodes, state, prefix_sets } = input;
        let overlay_builder = OverlayBuilder::<N>::new(anchor_hash, self.changeset_cache.clone())
            .with_overlay_source(Some(OverlaySource::Immediate { trie: nodes, state }));
        let Overlay { trie_updates, hashed_post_state } =
            overlay_builder.build_overlay(self.provider)?;

        Ok(TrieInputSorted::new(trie_updates, hashed_post_state, prefix_sets))
    }

    /// Set the lowest block number at which the account history is available.
    pub const fn with_lowest_available_account_history_block_number(
        mut self,
        block_number: BlockNumber,
    ) -> Self {
        self.lowest_available_blocks.account_history_block_number = Some(block_number);
        self
    }

    /// Set the lowest block number at which the storage history is available.
    pub const fn with_lowest_available_storage_history_block_number(
        mut self,
        block_number: BlockNumber,
    ) -> Self {
        self.lowest_available_blocks.storage_history_block_number = Some(block_number);
        self
    }
}

impl<Provider, N> HistoricalStateProviderRef<'_, Provider, N>
where
    Provider: DBProvider + BlockNumReader + NodePrimitivesProvider<Primitives = N>,
    N: NodePrimitives,
{
    fn tx(&self) -> &Provider::Tx {
        self.provider.tx_ref()
    }
}

impl<Provider, N> AccountReader for HistoricalStateProviderRef<'_, Provider, N>
where
    Provider: DBProvider
        + BlockNumReader
        + ChangeSetReader
        + StorageChangeSetReader
        + StorageSettingsCache
        + RocksDBProviderFactory
        + NodePrimitivesProvider<Primitives = N>,
    N: NodePrimitives,
{
    /// Get basic account information.
    fn basic_account(&self, address: &Address) -> ProviderResult<Option<Account>> {
        match self.account_history_lookup(*address)? {
            HistoryInfo::NotYetWritten
                if !self
                    .may_be_written_in_gap(self.pipeline_consistency.account_inconsistency()) =>
            {
                Ok(None)
            }
            HistoryInfo::InChangeset(changeset_block_number) => {
                // Use ChangeSetReader trait method to get the account from changesets
                self.provider
                    .get_account_before_block(changeset_block_number, *address)?
                    .ok_or(ProviderError::AccountChangesetNotFound {
                        block_number: changeset_block_number,
                        address: *address,
                    })
                    .map(|account_before| account_before.info)
            }
            // An account first written inside the unindexed range has no index entry yet, so it
            // can come back as `NotYetWritten` even though it exists at this block.
            HistoryInfo::NotYetWritten |
            HistoryInfo::InPlainState |
            HistoryInfo::MaybeInPlainState => {
                if let Some((exec_tip, hist_tip)) =
                    self.pipeline_consistency.account_inconsistency() &&
                    let Some(account) =
                        self.account_from_pipeline_gap(*address, exec_tip, hist_tip)?
                {
                    return Ok(account)
                }
                if self.provider.cached_storage_settings().use_hashed_state() {
                    let hashed_address = alloy_primitives::keccak256(address);
                    Ok(self.tx().get_by_encoded_key::<tables::HashedAccounts>(&hashed_address)?)
                } else {
                    Ok(self.tx().get_by_encoded_key::<tables::PlainAccountState>(address)?)
                }
            }
        }
    }
}

impl<Provider, N> BlockHashReader for HistoricalStateProviderRef<'_, Provider, N>
where
    Provider:
        DBProvider + BlockNumReader + BlockHashReader + NodePrimitivesProvider<Primitives = N>,
    N: NodePrimitives,
{
    /// Get block hash by number.
    fn block_hash(&self, number: u64) -> ProviderResult<Option<B256>> {
        self.provider.block_hash(number)
    }

    fn canonical_hashes_range(
        &self,
        start: BlockNumber,
        end: BlockNumber,
    ) -> ProviderResult<Vec<B256>> {
        self.provider.canonical_hashes_range(start, end)
    }
}

impl<Provider, N> StateRootProvider for HistoricalStateProviderRef<'_, Provider, N>
where
    Provider: DBProvider
        + ChangeSetReader
        + StorageChangeSetReader
        + BlockNumReader
        + BlockHashReader
        + PruneCheckpointReader
        + StageCheckpointReader
        + StorageSettingsCache
        + NodePrimitivesProvider<Primitives = N>,
    N: NodePrimitives,
{
    fn state_root(&self, hashed_state: HashedPostState) -> ProviderResult<B256> {
        reth_trie_db::with_adapter!(self.provider, |A| {
            let input = self.build_overlay(TrieInputSorted::from_unsorted(
                TrieInput::from_state(hashed_state),
            ))?;
            Ok(<DbStateRoot<'_, _, A>>::overlay_root_from_nodes(self.tx(), input)?)
        })
    }

    fn state_root_from_nodes(&self, input: TrieInput) -> ProviderResult<B256> {
        reth_trie_db::with_adapter!(self.provider, |A| {
            let input = self.build_overlay(TrieInputSorted::from_unsorted(input))?;
            Ok(<DbStateRoot<'_, _, A>>::overlay_root_from_nodes(self.tx(), input)?)
        })
    }

    fn state_root_with_updates(
        &self,
        hashed_state: HashedPostState,
    ) -> ProviderResult<(B256, TrieUpdates)> {
        reth_trie_db::with_adapter!(self.provider, |A| {
            let input = self.build_overlay(TrieInputSorted::from_unsorted(
                TrieInput::from_state(hashed_state),
            ))?;
            Ok(<DbStateRoot<'_, _, A>>::overlay_root_from_nodes_with_updates(self.tx(), input)?)
        })
    }

    fn state_root_from_nodes_with_updates(
        &self,
        input: TrieInput,
    ) -> ProviderResult<(B256, TrieUpdates)> {
        reth_trie_db::with_adapter!(self.provider, |A| {
            let input = self.build_overlay(TrieInputSorted::from_unsorted(input))?;
            Ok(<DbStateRoot<'_, _, A>>::overlay_root_from_nodes_with_updates(self.tx(), input)?)
        })
    }
}

impl<Provider, N> StorageRootProvider for HistoricalStateProviderRef<'_, Provider, N>
where
    Provider: DBProvider
        + ChangeSetReader
        + StorageChangeSetReader
        + BlockNumReader
        + BlockHashReader
        + PruneCheckpointReader
        + StageCheckpointReader
        + StorageSettingsCache
        + NodePrimitivesProvider<Primitives = N>,
    N: NodePrimitives,
{
    fn storage_root(
        &self,
        address: Address,
        hashed_storage: HashedStorage,
    ) -> ProviderResult<B256> {
        reth_trie_db::with_adapter!(self.provider, |A| {
            let input = self.build_overlay(TrieInputSorted::from_unsorted(
                TrieInput::from_state(HashedPostState::from_hashed_storage(
                    alloy_primitives::keccak256(address),
                    hashed_storage,
                )),
            ))?;
            let hashed_storage = input
                .state
                .account_storages()
                .get(&alloy_primitives::keccak256(address))
                .cloned()
                .unwrap_or_default()
                .into();
            <DbStorageRoot<'_, _, A>>::overlay_root(self.tx(), address, hashed_storage)
                .map_err(|err| ProviderError::Database(err.into()))
        })
    }

    fn storage_proof(
        &self,
        address: Address,
        slot: B256,
        hashed_storage: HashedStorage,
    ) -> ProviderResult<reth_trie::StorageProof> {
        reth_trie_db::with_adapter!(self.provider, |A| {
            let input = self.build_overlay(TrieInputSorted::from_unsorted(
                TrieInput::from_state(HashedPostState::from_hashed_storage(
                    alloy_primitives::keccak256(address),
                    hashed_storage,
                )),
            ))?;
            let hashed_storage = input
                .state
                .account_storages()
                .get(&alloy_primitives::keccak256(address))
                .cloned()
                .unwrap_or_default()
                .into();
            <DbStorageProof<'_, _, A>>::overlay_storage_proof(
                self.tx(),
                address,
                slot,
                hashed_storage,
            )
            .map_err(ProviderError::from)
        })
    }

    fn storage_multiproof(
        &self,
        address: Address,
        slots: &[B256],
        hashed_storage: HashedStorage,
    ) -> ProviderResult<StorageMultiProof> {
        reth_trie_db::with_adapter!(self.provider, |A| {
            let input = self.build_overlay(TrieInputSorted::from_unsorted(
                TrieInput::from_state(HashedPostState::from_hashed_storage(
                    alloy_primitives::keccak256(address),
                    hashed_storage,
                )),
            ))?;
            let hashed_storage = input
                .state
                .account_storages()
                .get(&alloy_primitives::keccak256(address))
                .cloned()
                .unwrap_or_default()
                .into();
            <DbStorageProof<'_, _, A>>::overlay_storage_multiproof(
                self.tx(),
                address,
                slots,
                hashed_storage,
            )
            .map_err(ProviderError::from)
        })
    }
}

impl<Provider, N> StateProofProvider for HistoricalStateProviderRef<'_, Provider, N>
where
    Provider: DBProvider
        + ChangeSetReader
        + StorageChangeSetReader
        + BlockNumReader
        + BlockHashReader
        + PruneCheckpointReader
        + StageCheckpointReader
        + StorageSettingsCache
        + NodePrimitivesProvider<Primitives = N>,
    N: NodePrimitives,
{
    /// Get account and storage proofs.
    fn proof(
        &self,
        input: TrieInput,
        address: Address,
        slots: &[B256],
    ) -> ProviderResult<AccountProof> {
        reth_trie_db::with_adapter!(self.provider, |A| {
            let TrieInputSorted { nodes, state, prefix_sets } =
                self.build_overlay(TrieInputSorted::from_unsorted(input))?;
            let input = TrieInput::new(
                Arc::unwrap_or_clone(nodes).into(),
                Arc::unwrap_or_clone(state).into(),
                prefix_sets,
            );
            let proof = <DbProof<'_, _, A> as DatabaseProof>::from_tx(self.tx());
            proof.overlay_account_proof(input, address, slots).map_err(ProviderError::from)
        })
    }

    fn multiproof(
        &self,
        input: TrieInput,
        targets: MultiProofTargets,
    ) -> ProviderResult<MultiProof> {
        reth_trie_db::with_adapter!(self.provider, |A| {
            let TrieInputSorted { nodes, state, prefix_sets } =
                self.build_overlay(TrieInputSorted::from_unsorted(input))?;
            let input = TrieInput::new(
                Arc::unwrap_or_clone(nodes).into(),
                Arc::unwrap_or_clone(state).into(),
                prefix_sets,
            );
            let proof = <DbProof<'_, _, A> as DatabaseProof>::from_tx(self.tx());
            proof.overlay_multiproof(input, targets).map_err(ProviderError::from)
        })
    }

    fn witness(
        &self,
        input: TrieInput,
        target: HashedPostState,
        mode: ExecutionWitnessMode,
    ) -> ProviderResult<Vec<Bytes>> {
        reth_trie_db::with_adapter!(self.provider, |A| {
            let TrieInputSorted { nodes, state, prefix_sets } =
                self.build_overlay(TrieInputSorted::from_unsorted(input))?;
            let witness = TrieWitness::new(
                InMemoryTrieCursorFactory::new(
                    reth_trie_db::DatabaseTrieCursorFactory::<_, A>::new(self.tx()),
                    nodes.as_ref(),
                ),
                HashedPostStateCursorFactory::new(
                    reth_trie_db::DatabaseHashedCursorFactory::new(self.tx()),
                    state.as_ref(),
                ),
            )
            .with_prefix_sets_mut(prefix_sets)
            .with_execution_witness_mode(mode);
            let witness =
                if mode.is_canonical() { witness } else { witness.always_include_root_node() };
            witness.compute(target).map_err(ProviderError::from).map(|hm| {
                let mut values: Vec<_> = hm.into_values().collect();
                if mode.is_canonical() {
                    values.sort_unstable();
                }
                values
            })
        })
    }
}

impl<Provider, N> HashedPostStateProvider for HistoricalStateProviderRef<'_, Provider, N>
where
    Provider: NodePrimitivesProvider<Primitives = N>,
    N: NodePrimitives,
{
    fn hashed_post_state(&self, bundle_state: &revm_database::BundleState) -> HashedPostState {
        HashedPostState::from_bundle_state::<KeccakKeyHasher>(bundle_state.state())
    }
}

impl<Provider, N> StateProvider for HistoricalStateProviderRef<'_, Provider, N>
where
    Provider: DBProvider
        + BlockNumReader
        + BlockHashReader
        + ChangeSetReader
        + StorageChangeSetReader
        + PruneCheckpointReader
        + StageCheckpointReader
        + StorageSettingsCache
        + RocksDBProviderFactory
        + NodePrimitivesProvider<Primitives = N>,
    N: NodePrimitives,
{
    /// Expects a plain (unhashed) storage key slot.
    fn storage(
        &self,
        address: Address,
        storage_key: StorageKey,
    ) -> ProviderResult<Option<StorageValue>> {
        self.storage_by_lookup_key(address, storage_key)
    }
}

impl<Provider, N> BytecodeReader for HistoricalStateProviderRef<'_, Provider, N>
where
    Provider: DBProvider + BlockNumReader + NodePrimitivesProvider<Primitives = N>,
    N: NodePrimitives,
{
    /// Get account code by its hash
    fn bytecode_by_hash(&self, code_hash: &B256) -> ProviderResult<Option<Bytecode>> {
        self.tx().get_by_encoded_key::<tables::Bytecodes>(code_hash).map_err(Into::into)
    }
}

/// State provider for a given block number.
/// For more detailed description, see [`HistoricalStateProviderRef`].
#[derive(Debug)]
pub struct HistoricalStateProvider<Provider> {
    /// Database provider.
    provider: Provider,
    /// Changeset cache handle for retrieving trie changesets.
    changeset_cache: ChangesetCache,
    /// State at the block number is the main indexer of the state.
    block_number: BlockNumber,
    /// Lowest blocks at which different parts of the state are available.
    lowest_available_blocks: LowestAvailableBlocks,
    /// Cached pipeline consistency info.
    pipeline_consistency: PipelineConsistency,
}

impl<Provider: DBProvider + ChangeSetReader + StorageChangeSetReader + BlockNumReader>
    HistoricalStateProvider<Provider>
{
    /// Create new `StateProvider` for historical block number
    pub fn new(provider: Provider, block_number: BlockNumber) -> Self {
        Self {
            provider,
            changeset_cache: ChangesetCache::default(),
            block_number,
            lowest_available_blocks: Default::default(),
            pipeline_consistency: Default::default(),
        }
    }

    /// Set the lowest block number at which the account history is available.
    pub const fn with_lowest_available_account_history_block_number(
        mut self,
        block_number: BlockNumber,
    ) -> Self {
        self.lowest_available_blocks.account_history_block_number = Some(block_number);
        self
    }

    /// Set the lowest block number at which the storage history is available.
    pub const fn with_lowest_available_storage_history_block_number(
        mut self,
        block_number: BlockNumber,
    ) -> Self {
        self.lowest_available_blocks.storage_history_block_number = Some(block_number);
        self
    }

    /// Set the pipeline consistency info for detecting stale `InPlainState` reads during
    /// pipeline sync.
    pub const fn with_pipeline_consistency(
        mut self,
        pipeline_consistency: PipelineConsistency,
    ) -> Self {
        self.pipeline_consistency = pipeline_consistency;
        self
    }
}

impl<
        Provider: DBProvider
            + ChangeSetReader
            + StorageChangeSetReader
            + BlockNumReader
            + NodePrimitivesProvider,
    > HistoricalStateProvider<Provider>
{
    /// Returns a new provider that takes the `TX` as reference
    #[inline(always)]
    fn as_ref(&self) -> HistoricalStateProviderRef<'_, Provider> {
        HistoricalStateProviderRef::new_with_lowest_available_blocks(
            &self.provider,
            self.block_number,
            self.lowest_available_blocks,
            self.changeset_cache.clone(),
        )
        .with_pipeline_consistency(self.pipeline_consistency)
    }
}

// Delegates all provider impls to [HistoricalStateProviderRef]
reth_storage_api::macros::delegate_provider_impls!(HistoricalStateProvider<Provider> where [Provider: DBProvider + BlockNumReader + BlockHashReader + ChangeSetReader + StorageChangeSetReader + PruneCheckpointReader + StageCheckpointReader + StorageSettingsCache + RocksDBProviderFactory + NodePrimitivesProvider]);

/// Cached pipeline stage checkpoint info used to detect inconsistent `InPlainState` reads.
///
/// During pipeline sync, the `ExecutionStage` commits `PlainAccountState` / `PlainStorageState`
/// in its own MDBX write transaction **before** the `IndexAccountHistoryStage` and
/// `IndexStorageHistoryStage` commit the corresponding history indices. This creates a window
/// where `HistoricalStateProvider` would incorrectly fall back to `InPlainState` and return
/// data from a future block. On storage v2 the Execution stage indexes history in the same commit
/// once the index has caught up, so the window only exists while the index is being rebuilt.
///
/// When the Execution checkpoint is ahead of the history index checkpoint, we know `PlainState`
/// has been silently advanced. Reads that would fall back to it, or that the index reports as
/// never written, first scan the unindexed changesets, see `MAX_PIPELINE_GAP_FOR_FALLBACK`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PipelineConsistency {
    /// Block number up to which the Execution stage has committed `PlainState`.
    pub execution_tip: Option<BlockNumber>,
    /// Block number up to which the account history index has been built.
    pub account_history_tip: Option<BlockNumber>,
    /// Block number up to which the storage history index has been built.
    pub storage_history_tip: Option<BlockNumber>,
}

impl PipelineConsistency {
    /// Returns `Some((exec_tip, hist_tip))` if account history is inconsistent with `PlainState`,
    /// meaning the `InPlainState` fallback would return wrong data.
    ///
    /// A `None` history tip means the index stage has never run, which is equivalent to block 0.
    pub const fn account_inconsistency(&self) -> Option<(BlockNumber, BlockNumber)> {
        match (self.execution_tip, self.account_history_tip) {
            (Some(exec), Some(hist)) if exec > hist => Some((exec, hist)),
            (Some(exec), None) => Some((exec, 0)),
            _ => None,
        }
    }

    /// Returns `Some((exec_tip, hist_tip))` if storage history is inconsistent with `PlainState`.
    ///
    /// A `None` history tip means the index stage has never run, which is equivalent to block 0.
    pub const fn storage_inconsistency(&self) -> Option<(BlockNumber, BlockNumber)> {
        match (self.execution_tip, self.storage_history_tip) {
            (Some(exec), Some(hist)) if exec > hist => Some((exec, hist)),
            (Some(exec), None) => Some((exec, 0)),
            _ => None,
        }
    }

    /// Returns `true` if the latest state is the state after `block_number`.
    ///
    /// During a pipeline run Execution moves past the reported best block, so the latest state
    /// tables then hold a later state than the best block's.
    pub fn is_latest_state_at(&self, block_number: BlockNumber) -> bool {
        self.execution_tip.is_none_or(|tip| tip == block_number) &&
            self.account_inconsistency().is_none() &&
            self.storage_inconsistency().is_none()
    }
}

/// Lowest blocks at which different parts of the state are available.
/// They may be [Some] if pruning is enabled.
#[derive(Clone, Copy, Debug, Default)]
pub struct LowestAvailableBlocks {
    /// Lowest block number at which the account history is available. It may not be available if
    /// [`reth_prune_types::PruneSegment::AccountHistory`] was pruned.
    /// [`Option::None`] means all history is available.
    pub account_history_block_number: Option<BlockNumber>,
    /// Lowest block number at which the storage history is available. It may not be available if
    /// [`reth_prune_types::PruneSegment::StorageHistory`] was pruned.
    /// [`Option::None`] means all history is available.
    pub storage_history_block_number: Option<BlockNumber>,
}

impl LowestAvailableBlocks {
    /// Check if account history is available at the provided block number, i.e. lowest available
    /// block number for account history is less than or equal to the provided block number.
    pub fn is_account_history_available(&self, at: BlockNumber) -> bool {
        self.account_history_block_number.map(|block_number| block_number <= at).unwrap_or(true)
    }

    /// Check if storage history is available at the provided block number, i.e. lowest available
    /// block number for storage history is less than or equal to the provided block number.
    pub fn is_storage_history_available(&self, at: BlockNumber) -> bool {
        self.storage_history_block_number.map(|block_number| block_number <= at).unwrap_or(true)
    }
}

/// Computes the rank and finds the next modification block in a history shard.
///
/// Given a `block_number`, this function returns:
/// - `rank`: The number of entries strictly before `block_number` in the shard
/// - `found_block`: The block number at position `rank` (i.e., the first block >= `block_number`
///   where a modification occurred), or `None` if `rank` is out of bounds
///
/// The rank is adjusted when `block_number` exactly matches an entry in the shard,
/// so that `found_block` always returns the modification at or after the target.
///
/// This logic is shared between MDBX cursor-based lookups and `RocksDB` iterator lookups.
#[inline]
pub fn compute_history_rank(
    chunk: &reth_db_api::BlockNumberList,
    block_number: BlockNumber,
) -> (u64, Option<u64>) {
    let mut rank = chunk.rank(block_number);
    // `rank(block_number)` returns count of entries <= block_number.
    // We want the first entry >= block_number, so if block_number is in the shard,
    // we need to step back one position to point at it (not past it).
    if rank.checked_sub(1).and_then(|r| chunk.select(r)) == Some(block_number) {
        rank -= 1;
    }
    (rank, chunk.select(rank))
}

/// Checks if a previous shard lookup is needed to determine if we're before the first write.
///
/// Returns `true` when `rank == 0` (first entry in shard) and the found block doesn't match
/// the target block number. In this case, we need to check if there's a previous shard.
#[inline]
pub fn needs_prev_shard_check(
    rank: u64,
    found_block: Option<u64>,
    block_number: BlockNumber,
) -> bool {
    rank == 0 && found_block != Some(block_number)
}

/// Generic history lookup for sharded history tables.
///
/// Seeks to the shard containing `block_number`, verifies the key via `key_filter`,
/// and checks previous shard to detect if we're before the first write.
pub fn history_info<T, K, C>(
    cursor: &mut C,
    key: K,
    block_number: BlockNumber,
    key_filter: impl Fn(&K) -> bool,
    lowest_available_block_number: Option<BlockNumber>,
) -> ProviderResult<HistoryInfo>
where
    T: Table<Key = K, Value = BlockNumberList>,
    C: DbCursorRO<T>,
{
    // Lookup the history chunk in the history index. If the key does not appear in the
    // index, the first chunk for the next key will be returned so we filter out chunks that
    // have a different key.
    if let Some(chunk) = cursor.seek(key)?.filter(|(k, _)| key_filter(k)).map(|x| x.1) {
        let (rank, found_block) = compute_history_rank(&chunk, block_number);

        // If our block is before the first entry in the index chunk and this first entry
        // doesn't equal to our block, it might be before the first write ever. To check, we
        // look at the previous entry and check if the key is the same.
        // This check is worth it, the `cursor.prev()` check is rarely triggered (the if will
        // short-circuit) and when it passes we save a full seek into the changeset/plain state
        // table.
        let is_before_first_write = needs_prev_shard_check(rank, found_block, block_number) &&
            !cursor.prev()?.is_some_and(|(k, _)| key_filter(&k));

        Ok(HistoryInfo::from_lookup(
            found_block,
            is_before_first_write,
            lowest_available_block_number,
        ))
    } else if lowest_available_block_number.is_some() {
        // The key may have been written, but due to pruning we may not have changesets and
        // history, so we need to make a plain state lookup.
        Ok(HistoryInfo::MaybeInPlainState)
    } else {
        // The key has not been written to at all.
        Ok(HistoryInfo::NotYetWritten)
    }
}

#[cfg(test)]
mod tests {
    use super::{needs_prev_shard_check, MAX_PIPELINE_GAP_FOR_FALLBACK};
    use crate::{
        providers::state::historical::{HistoryInfo, LowestAvailableBlocks, PipelineConsistency},
        test_utils::{create_test_provider_factory, MockNodeTypesWithDB},
        AccountReader, BlockWriter, HistoricalStateProvider, HistoricalStateProviderRef,
        ProviderFactory, RocksDBProviderFactory, StateProvider,
    };
    use alloy_primitives::{address, b256, keccak256, Address, BlockNumber, B256, U256};
    use reth_db_api::{
        models::{
            storage_sharded_key::StorageShardedKey, AccountBeforeTx, ShardedKey, StorageSettings,
        },
        tables,
        transaction::{DbTx, DbTxMut},
        BlockNumberList,
    };
    use reth_execution_types::ExecutionOutcome;
    use reth_primitives_traits::{Account, StorageEntry};
    use reth_stages_types::{StageCheckpoint, StageId};
    use reth_storage_api::{
        BlockHashReader, BlockNumReader, ChangeSetReader, DBProvider, DatabaseProviderFactory,
        NodePrimitivesProvider, PruneCheckpointReader, StageCheckpointReader,
        StageCheckpointWriter, StorageChangeSetReader, StorageSettingsCache,
        TryIntoHistoricalStateProvider,
    };
    use reth_storage_errors::provider::ProviderError;
    use reth_testing_utils::generators::{self, random_block_range, BlockRangeParams};
    use reth_trie_db::ChangesetCache;
    use revm_database::BundleState;
    use std::collections::HashMap;

    const ADDRESS: Address = address!("0x0000000000000000000000000000000000000001");
    const HIGHER_ADDRESS: Address = address!("0x0000000000000000000000000000000000000005");
    const STORAGE: B256 =
        b256!("0x0000000000000000000000000000000000000000000000000000000000000001");

    const fn assert_state_provider<T: StateProvider>() {}
    #[expect(dead_code)]
    const fn assert_historical_state_provider<
        T: DBProvider
            + BlockNumReader
            + BlockHashReader
            + ChangeSetReader
            + StorageChangeSetReader
            + PruneCheckpointReader
            + StageCheckpointReader
            + StorageSettingsCache
            + RocksDBProviderFactory
            + NodePrimitivesProvider,
    >() {
        assert_state_provider::<HistoricalStateProvider<T>>();
    }

    #[test]
    fn history_provider_get_account() {
        let factory = create_test_provider_factory();
        let tx = factory.provider_rw().unwrap().into_tx();

        tx.put::<tables::AccountsHistory>(
            ShardedKey { key: ADDRESS, highest_block_number: 7 },
            BlockNumberList::new([1, 3, 7]).unwrap(),
        )
        .unwrap();
        tx.put::<tables::AccountsHistory>(
            ShardedKey { key: ADDRESS, highest_block_number: u64::MAX },
            BlockNumberList::new([10, 15]).unwrap(),
        )
        .unwrap();
        tx.put::<tables::AccountsHistory>(
            ShardedKey { key: HIGHER_ADDRESS, highest_block_number: u64::MAX },
            BlockNumberList::new([4]).unwrap(),
        )
        .unwrap();

        let acc_plain = Account { nonce: 100, balance: U256::ZERO, bytecode_hash: None };
        let acc_at15 = Account { nonce: 15, balance: U256::ZERO, bytecode_hash: None };
        let acc_at10 = Account { nonce: 10, balance: U256::ZERO, bytecode_hash: None };
        let acc_at7 = Account { nonce: 7, balance: U256::ZERO, bytecode_hash: None };
        let acc_at3 = Account { nonce: 3, balance: U256::ZERO, bytecode_hash: None };

        let higher_acc_plain = Account { nonce: 4, balance: U256::ZERO, bytecode_hash: None };

        // setup
        tx.put::<tables::AccountChangeSets>(1, AccountBeforeTx { address: ADDRESS, info: None })
            .unwrap();
        tx.put::<tables::AccountChangeSets>(
            3,
            AccountBeforeTx { address: ADDRESS, info: Some(acc_at3) },
        )
        .unwrap();
        tx.put::<tables::AccountChangeSets>(
            4,
            AccountBeforeTx { address: HIGHER_ADDRESS, info: None },
        )
        .unwrap();
        tx.put::<tables::AccountChangeSets>(
            7,
            AccountBeforeTx { address: ADDRESS, info: Some(acc_at7) },
        )
        .unwrap();
        tx.put::<tables::AccountChangeSets>(
            10,
            AccountBeforeTx { address: ADDRESS, info: Some(acc_at10) },
        )
        .unwrap();
        tx.put::<tables::AccountChangeSets>(
            15,
            AccountBeforeTx { address: ADDRESS, info: Some(acc_at15) },
        )
        .unwrap();

        // setup plain state
        tx.put::<tables::PlainAccountState>(ADDRESS, acc_plain).unwrap();
        tx.put::<tables::PlainAccountState>(HIGHER_ADDRESS, higher_acc_plain).unwrap();
        tx.commit().unwrap();

        let db = factory.provider().unwrap();

        // run
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 1, ChangesetCache::new()).basic_account(&ADDRESS),
            Ok(None)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 2, ChangesetCache::new()).basic_account(&ADDRESS),
            Ok(Some(acc)) if acc == acc_at3
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 3, ChangesetCache::new()).basic_account(&ADDRESS),
            Ok(Some(acc)) if acc == acc_at3
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 4, ChangesetCache::new()).basic_account(&ADDRESS),
            Ok(Some(acc)) if acc == acc_at7
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 7, ChangesetCache::new()).basic_account(&ADDRESS),
            Ok(Some(acc)) if acc == acc_at7
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 9, ChangesetCache::new()).basic_account(&ADDRESS),
            Ok(Some(acc)) if acc == acc_at10
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 10, ChangesetCache::new()).basic_account(&ADDRESS),
            Ok(Some(acc)) if acc == acc_at10
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 11, ChangesetCache::new()).basic_account(&ADDRESS),
            Ok(Some(acc)) if acc == acc_at15
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 16, ChangesetCache::new()).basic_account(&ADDRESS),
            Ok(Some(acc)) if acc == acc_plain
        ));

        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 1, ChangesetCache::new())
                .basic_account(&HIGHER_ADDRESS),
            Ok(None)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 1000, ChangesetCache::new()).basic_account(&HIGHER_ADDRESS),
            Ok(Some(acc)) if acc == higher_acc_plain
        ));
    }

    #[test]
    fn history_provider_get_storage() {
        let factory = create_test_provider_factory();
        let tx = factory.provider_rw().unwrap().into_tx();

        tx.put::<tables::StoragesHistory>(
            StorageShardedKey {
                address: ADDRESS,
                sharded_key: ShardedKey { key: STORAGE, highest_block_number: 7 },
            },
            BlockNumberList::new([3, 7]).unwrap(),
        )
        .unwrap();
        tx.put::<tables::StoragesHistory>(
            StorageShardedKey {
                address: ADDRESS,
                sharded_key: ShardedKey { key: STORAGE, highest_block_number: u64::MAX },
            },
            BlockNumberList::new([10, 15]).unwrap(),
        )
        .unwrap();
        tx.put::<tables::StoragesHistory>(
            StorageShardedKey {
                address: HIGHER_ADDRESS,
                sharded_key: ShardedKey { key: STORAGE, highest_block_number: u64::MAX },
            },
            BlockNumberList::new([4]).unwrap(),
        )
        .unwrap();

        let higher_entry_plain = StorageEntry { key: STORAGE, value: U256::from(1000) };
        let higher_entry_at4 = StorageEntry { key: STORAGE, value: U256::from(0) };
        let entry_plain = StorageEntry { key: STORAGE, value: U256::from(100) };
        let entry_at15 = StorageEntry { key: STORAGE, value: U256::from(15) };
        let entry_at10 = StorageEntry { key: STORAGE, value: U256::from(10) };
        let entry_at7 = StorageEntry { key: STORAGE, value: U256::from(7) };
        let entry_at3 = StorageEntry { key: STORAGE, value: U256::from(0) };

        // setup
        tx.put::<tables::StorageChangeSets>((3, ADDRESS).into(), entry_at3).unwrap();
        tx.put::<tables::StorageChangeSets>((4, HIGHER_ADDRESS).into(), higher_entry_at4).unwrap();
        tx.put::<tables::StorageChangeSets>((7, ADDRESS).into(), entry_at7).unwrap();
        tx.put::<tables::StorageChangeSets>((10, ADDRESS).into(), entry_at10).unwrap();
        tx.put::<tables::StorageChangeSets>((15, ADDRESS).into(), entry_at15).unwrap();

        // setup plain state
        tx.put::<tables::PlainStorageState>(ADDRESS, entry_plain).unwrap();
        tx.put::<tables::PlainStorageState>(HIGHER_ADDRESS, higher_entry_plain).unwrap();
        tx.commit().unwrap();

        let db = factory.provider().unwrap();

        // run
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 0, ChangesetCache::new())
                .storage(ADDRESS, STORAGE),
            Ok(None)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 3, ChangesetCache::new())
                .storage(ADDRESS, STORAGE),
            Ok(Some(U256::ZERO))
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 4, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_at7.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 7, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_at7.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 9, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_at10.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 10, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_at10.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 11, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_at15.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 16, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_plain.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 1, ChangesetCache::new())
                .storage(HIGHER_ADDRESS, STORAGE),
            Ok(None)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 1000, ChangesetCache::new()).storage(HIGHER_ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == higher_entry_plain.value
        ));
    }

    #[test]
    fn history_provider_unavailable() {
        let factory = create_test_provider_factory();
        let db = factory.database_provider_rw().unwrap();

        // provider block_number < lowest available block number,
        // i.e. state at provider block is pruned
        let provider = HistoricalStateProviderRef::new_with_lowest_available_blocks(
            &db,
            2,
            LowestAvailableBlocks {
                account_history_block_number: Some(3),
                storage_history_block_number: Some(3),
            },
            ChangesetCache::new(),
        );
        assert!(matches!(
            provider.account_history_lookup(ADDRESS),
            Err(ProviderError::StateAtBlockPruned(number)) if number == provider.block_number
        ));
        assert!(matches!(
            provider.storage_history_lookup(ADDRESS, STORAGE),
            Err(ProviderError::StateAtBlockPruned(number)) if number == provider.block_number
        ));

        // provider block_number == lowest available block number,
        // i.e. state at provider block is available
        let provider = HistoricalStateProviderRef::new_with_lowest_available_blocks(
            &db,
            2,
            LowestAvailableBlocks {
                account_history_block_number: Some(2),
                storage_history_block_number: Some(2),
            },
            ChangesetCache::new(),
        );
        assert!(matches!(
            provider.account_history_lookup(ADDRESS),
            Ok(HistoryInfo::MaybeInPlainState)
        ));
        assert!(matches!(
            provider.storage_history_lookup(ADDRESS, STORAGE),
            Ok(HistoryInfo::MaybeInPlainState)
        ));

        // provider block_number == lowest available block number,
        // i.e. state at provider block is available
        let provider = HistoricalStateProviderRef::new_with_lowest_available_blocks(
            &db,
            2,
            LowestAvailableBlocks {
                account_history_block_number: Some(1),
                storage_history_block_number: Some(1),
            },
            ChangesetCache::new(),
        );
        assert!(matches!(
            provider.account_history_lookup(ADDRESS),
            Ok(HistoryInfo::MaybeInPlainState)
        ));
        assert!(matches!(
            provider.storage_history_lookup(ADDRESS, STORAGE),
            Ok(HistoryInfo::MaybeInPlainState)
        ));
    }

    #[test]
    fn test_history_info_from_lookup() {
        // Before first write, no pruning → not yet written
        assert_eq!(HistoryInfo::from_lookup(Some(10), true, None), HistoryInfo::NotYetWritten);
        assert_eq!(HistoryInfo::from_lookup(None, true, None), HistoryInfo::NotYetWritten);

        // Before first write WITH pruning → check changeset (pruning may have removed history)
        assert_eq!(HistoryInfo::from_lookup(Some(10), true, Some(5)), HistoryInfo::InChangeset(10));
        assert_eq!(HistoryInfo::from_lookup(None, true, Some(5)), HistoryInfo::NotYetWritten);

        // Not before first write → check changeset or plain state
        assert_eq!(HistoryInfo::from_lookup(Some(10), false, None), HistoryInfo::InChangeset(10));
        assert_eq!(HistoryInfo::from_lookup(None, false, None), HistoryInfo::InPlainState);
    }

    #[test]
    fn history_provider_get_storage_legacy() {
        let factory = create_test_provider_factory();

        assert!(!factory.provider().unwrap().cached_storage_settings().use_hashed_state());

        let tx = factory.provider_rw().unwrap().into_tx();

        tx.put::<tables::StoragesHistory>(
            StorageShardedKey {
                address: ADDRESS,
                sharded_key: ShardedKey { key: STORAGE, highest_block_number: 7 },
            },
            BlockNumberList::new([3, 7]).unwrap(),
        )
        .unwrap();
        tx.put::<tables::StoragesHistory>(
            StorageShardedKey {
                address: ADDRESS,
                sharded_key: ShardedKey { key: STORAGE, highest_block_number: u64::MAX },
            },
            BlockNumberList::new([10, 15]).unwrap(),
        )
        .unwrap();
        tx.put::<tables::StoragesHistory>(
            StorageShardedKey {
                address: HIGHER_ADDRESS,
                sharded_key: ShardedKey { key: STORAGE, highest_block_number: u64::MAX },
            },
            BlockNumberList::new([4]).unwrap(),
        )
        .unwrap();

        let higher_entry_plain = StorageEntry { key: STORAGE, value: U256::from(1000) };
        let higher_entry_at4 = StorageEntry { key: STORAGE, value: U256::from(0) };
        let entry_plain = StorageEntry { key: STORAGE, value: U256::from(100) };
        let entry_at15 = StorageEntry { key: STORAGE, value: U256::from(15) };
        let entry_at10 = StorageEntry { key: STORAGE, value: U256::from(10) };
        let entry_at7 = StorageEntry { key: STORAGE, value: U256::from(7) };
        let entry_at3 = StorageEntry { key: STORAGE, value: U256::from(0) };

        tx.put::<tables::StorageChangeSets>((3, ADDRESS).into(), entry_at3).unwrap();
        tx.put::<tables::StorageChangeSets>((4, HIGHER_ADDRESS).into(), higher_entry_at4).unwrap();
        tx.put::<tables::StorageChangeSets>((7, ADDRESS).into(), entry_at7).unwrap();
        tx.put::<tables::StorageChangeSets>((10, ADDRESS).into(), entry_at10).unwrap();
        tx.put::<tables::StorageChangeSets>((15, ADDRESS).into(), entry_at15).unwrap();

        tx.put::<tables::PlainStorageState>(ADDRESS, entry_plain).unwrap();
        tx.put::<tables::PlainStorageState>(HIGHER_ADDRESS, higher_entry_plain).unwrap();
        tx.commit().unwrap();

        let db = factory.provider().unwrap();

        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 0, ChangesetCache::new())
                .storage(ADDRESS, STORAGE),
            Ok(None)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 3, ChangesetCache::new())
                .storage(ADDRESS, STORAGE),
            Ok(Some(U256::ZERO))
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 4, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_at7.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 7, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_at7.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 9, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_at10.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 10, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_at10.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 11, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_at15.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 16, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == entry_plain.value
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 1, ChangesetCache::new())
                .storage(HIGHER_ADDRESS, STORAGE),
            Ok(None)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 1000, ChangesetCache::new()).storage(HIGHER_ADDRESS, STORAGE),
            Ok(Some(expected_value)) if expected_value == higher_entry_plain.value
        ));
    }

    #[test]
    fn history_provider_get_storage_hashed_state() {
        use crate::BlockWriter;
        use alloy_primitives::keccak256;
        use reth_db_api::models::StorageSettings;
        use reth_execution_types::ExecutionOutcome;
        use reth_testing_utils::generators::{self, random_block_range, BlockRangeParams};
        use revm_database::BundleState;
        use std::collections::HashMap;

        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        let slot = U256::from_be_bytes(*STORAGE);
        let account: revm_state::AccountInfo =
            Account { nonce: 1, balance: U256::from(1000), bytecode_hash: None }.into();
        let higher_account: revm_state::AccountInfo =
            Account { nonce: 1, balance: U256::from(2000), bytecode_hash: None }.into();

        let mut rng = generators::rng();
        let blocks = random_block_range(
            &mut rng,
            0..=15,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 0..1, ..Default::default() },
        );

        let mut addr_storage = HashMap::default();
        addr_storage.insert(slot, (U256::ZERO, U256::from(100)));
        let mut higher_storage = HashMap::default();
        higher_storage.insert(slot, (U256::ZERO, U256::from(1000)));

        type Revert = Vec<(Address, Option<Option<revm_state::AccountInfo>>, Vec<(U256, U256)>)>;
        let mut reverts: Vec<Revert> = vec![Vec::new(); 16];

        reverts[3] = vec![(ADDRESS, Some(Some(account.clone())), vec![(slot, U256::ZERO)])];
        reverts[4] =
            vec![(HIGHER_ADDRESS, Some(Some(higher_account.clone())), vec![(slot, U256::ZERO)])];
        reverts[7] = vec![(ADDRESS, Some(Some(account.clone())), vec![(slot, U256::from(7))])];
        reverts[10] = vec![(ADDRESS, Some(Some(account.clone())), vec![(slot, U256::from(10))])];
        reverts[15] = vec![(ADDRESS, Some(Some(account.clone())), vec![(slot, U256::from(15))])];

        let bundle = BundleState::new(
            [
                (ADDRESS, None, Some(account), addr_storage),
                (HIGHER_ADDRESS, None, Some(higher_account), higher_storage),
            ],
            reverts,
            [],
        );

        let provider_rw = factory.provider_rw().unwrap();
        provider_rw
            .append_blocks_with_state(
                blocks
                    .into_iter()
                    .map(|b| b.try_recover().expect("failed to seal block with senders"))
                    .collect(),
                &ExecutionOutcome { bundle, first_block: 0, ..Default::default() },
                Default::default(),
            )
            .unwrap();

        let hashed_address = keccak256(ADDRESS);
        let hashed_higher_address = keccak256(HIGHER_ADDRESS);
        let hashed_storage = keccak256(STORAGE);

        provider_rw
            .tx_ref()
            .put::<tables::HashedStorages>(
                hashed_address,
                StorageEntry { key: hashed_storage, value: U256::from(100) },
            )
            .unwrap();
        provider_rw
            .tx_ref()
            .put::<tables::HashedStorages>(
                hashed_higher_address,
                StorageEntry { key: hashed_storage, value: U256::from(1000) },
            )
            .unwrap();
        provider_rw
            .tx_ref()
            .put::<tables::HashedAccounts>(
                hashed_address,
                Account { nonce: 1, balance: U256::from(1000), bytecode_hash: None },
            )
            .unwrap();
        provider_rw
            .tx_ref()
            .put::<tables::HashedAccounts>(
                hashed_higher_address,
                Account { nonce: 1, balance: U256::from(2000), bytecode_hash: None },
            )
            .unwrap();
        provider_rw.commit().unwrap();

        let db = factory.provider().unwrap();

        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 0, ChangesetCache::new())
                .storage(ADDRESS, STORAGE),
            Ok(None)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 3, ChangesetCache::new())
                .storage(ADDRESS, STORAGE),
            Ok(Some(U256::ZERO))
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 4, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(v)) if v == U256::from(7)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 7, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(v)) if v == U256::from(7)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 9, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(v)) if v == U256::from(10)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 10, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(v)) if v == U256::from(10)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 11, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(v)) if v == U256::from(15)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 16, ChangesetCache::new()).storage(ADDRESS, STORAGE),
            Ok(Some(v)) if v == U256::from(100)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 1, ChangesetCache::new())
                .storage(HIGHER_ADDRESS, STORAGE),
            Ok(None)
        ));
        assert!(matches!(
            HistoricalStateProviderRef::new(&db, 1000, ChangesetCache::new()).storage(HIGHER_ADDRESS, STORAGE),
            Ok(Some(v)) if v == U256::from(1000)
        ));
    }

    #[test]
    fn test_needs_prev_shard_check() {
        // Only needs check when rank == 0 and found_block != block_number
        assert!(needs_prev_shard_check(0, Some(10), 5));
        assert!(needs_prev_shard_check(0, None, 5));
        assert!(!needs_prev_shard_check(0, Some(5), 5)); // found_block == block_number
        assert!(!needs_prev_shard_check(1, Some(10), 5)); // rank > 0
    }

    #[test]
    fn pipeline_consistency_unit_logic() {
        // Consistent: execution == history
        let pc = PipelineConsistency {
            execution_tip: Some(100),
            account_history_tip: Some(100),
            storage_history_tip: Some(100),
        };
        assert!(pc.account_inconsistency().is_none());
        assert!(pc.storage_inconsistency().is_none());

        // Inconsistent: execution ahead of history
        let pc = PipelineConsistency {
            execution_tip: Some(200),
            account_history_tip: Some(100),
            storage_history_tip: Some(150),
        };
        assert_eq!(pc.account_inconsistency(), Some((200, 100)));
        assert_eq!(pc.storage_inconsistency(), Some((200, 150)));

        // History never ran (None) → treated as block 0
        let pc = PipelineConsistency {
            execution_tip: Some(50),
            account_history_tip: None,
            storage_history_tip: None,
        };
        assert_eq!(pc.account_inconsistency(), Some((50, 0)));
        assert_eq!(pc.storage_inconsistency(), Some((50, 0)));

        // Execution not run yet → consistent
        let pc = PipelineConsistency {
            execution_tip: None,
            account_history_tip: None,
            storage_history_tip: None,
        };
        assert!(pc.account_inconsistency().is_none());
        assert!(pc.storage_inconsistency().is_none());
    }

    /// Verifies selective rejection during pipeline inconsistency:
    /// - Accounts resolving via changeset path → return correct data (not blocked)
    /// - Accounts resolving via `InPlainState` path → return `HistoryStateInconsistent` error
    #[test]
    fn pipeline_consistency_selective_rejection() {
        let factory = create_test_provider_factory();
        let tx = factory.provider_rw().unwrap().into_tx();

        let no_history_addr = address!("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee");
        let gap_changed_addr = address!("ffffffffffffffffffffffffffffffffffffffff");

        // History index for ADDRESS: modified at blocks 3, 7, 10, 15
        tx.put::<tables::AccountsHistory>(
            ShardedKey { key: ADDRESS, highest_block_number: 7 },
            BlockNumberList::new([3, 7]).unwrap(),
        )
        .unwrap();
        tx.put::<tables::AccountsHistory>(
            ShardedKey { key: ADDRESS, highest_block_number: u64::MAX },
            BlockNumberList::new([10, 15]).unwrap(),
        )
        .unwrap();
        tx.put::<tables::AccountsHistory>(
            ShardedKey { key: gap_changed_addr, highest_block_number: u64::MAX },
            BlockNumberList::new([15]).unwrap(),
        )
        .unwrap();

        // Changesets for ADDRESS
        let acc_at7 = Account { nonce: 7, balance: U256::ZERO, bytecode_hash: None };
        let acc_at10 = Account { nonce: 10, balance: U256::ZERO, bytecode_hash: None };
        let gap_acc_at15 = Account { nonce: 15, balance: U256::ZERO, bytecode_hash: None };
        let gap_acc_before_20 = Account { nonce: 20, balance: U256::ZERO, bytecode_hash: None };
        tx.put::<tables::AccountChangeSets>(
            7,
            AccountBeforeTx { address: ADDRESS, info: Some(acc_at7) },
        )
        .unwrap();
        tx.put::<tables::AccountChangeSets>(
            10,
            AccountBeforeTx { address: ADDRESS, info: Some(acc_at10) },
        )
        .unwrap();
        tx.put::<tables::AccountChangeSets>(
            15,
            AccountBeforeTx { address: gap_changed_addr, info: Some(gap_acc_at15) },
        )
        .unwrap();
        tx.put::<tables::AccountChangeSets>(
            20,
            AccountBeforeTx { address: gap_changed_addr, info: Some(gap_acc_before_20) },
        )
        .unwrap();

        // PlainState
        let acc_plain = Account { nonce: 100, balance: U256::ZERO, bytecode_hash: None };
        let no_hist_plain = Account { nonce: 999, balance: U256::from(999), bytecode_hash: None };
        let gap_acc_plain = Account { nonce: 200, balance: U256::ZERO, bytecode_hash: None };
        tx.put::<tables::PlainAccountState>(ADDRESS, acc_plain).unwrap();
        tx.put::<tables::PlainAccountState>(no_history_addr, no_hist_plain).unwrap();
        tx.put::<tables::PlainAccountState>(gap_changed_addr, gap_acc_plain).unwrap();
        tx.commit().unwrap();

        let db = factory.provider().unwrap();

        // Simulate inconsistency: Execution=30, HistoryIndex=15
        let inconsistent = PipelineConsistency {
            execution_tip: Some(30),
            account_history_tip: Some(15),
            storage_history_tip: Some(15),
        };

        // Test 1: ADDRESS at block 5 → history index finds block 7 → InChangeset → correct
        let provider = HistoricalStateProviderRef::new(&db, 5, ChangesetCache::new())
            .with_pipeline_consistency(inconsistent);
        let result = provider.basic_account(&ADDRESS);
        assert!(result.is_ok(), "Changeset path should work during inconsistency: {result:?}");
        assert_eq!(result.unwrap().unwrap().nonce, 7);

        // Test 2: ADDRESS at block 16 → no gap changeset → PlainState is still correct
        let provider = HistoricalStateProviderRef::new(&db, 16, ChangesetCache::new())
            .with_pipeline_consistency(inconsistent);
        let result = provider.basic_account(&ADDRESS);
        assert!(
            matches!(result, Ok(Some(acc)) if acc == acc_plain),
            "Unchanged gap account should use PlainState: {result:?}"
        );

        // Test 3: gap_changed_addr at block 16 → first gap changeset at block 20, so the
        // account-before value for block 20 is the state at block 16.
        let provider = HistoricalStateProviderRef::new(&db, 16, ChangesetCache::new())
            .with_pipeline_consistency(inconsistent);
        let result = provider.basic_account(&gap_changed_addr);
        assert!(
            matches!(result, Ok(Some(acc)) if acc == gap_acc_before_20),
            "Future gap changeset should recover the historical account: {result:?}"
        );

        // Test 4: gap_changed_addr at block 25 → no gap changeset at or after the query,
        // so PlainState is correct.
        let provider = HistoricalStateProviderRef::new(&db, 25, ChangesetCache::new())
            .with_pipeline_consistency(inconsistent);
        let result = provider.basic_account(&gap_changed_addr);
        assert!(
            matches!(result, Ok(Some(acc)) if acc == gap_acc_plain),
            "Gap changeset before query should fall through to PlainState: {result:?}"
        );

        // Test 5: large gaps are rejected without probing every block.
        let large_gap = PipelineConsistency {
            execution_tip: Some(15 + MAX_PIPELINE_GAP_FOR_FALLBACK + 1),
            account_history_tip: Some(15),
            storage_history_tip: Some(15),
        };
        let provider = HistoricalStateProviderRef::new(&db, 16, ChangesetCache::new())
            .with_pipeline_consistency(large_gap);
        let result = provider.basic_account(&ADDRESS);
        assert!(
            matches!(result, Err(ProviderError::HistoryStateInconsistent { .. })),
            "Large pipeline gap should be blocked: {result:?}"
        );

        // Test 6: no_history_addr at block 5 → never written to history → NotYetWritten → Ok(None)
        // Block 5 is at or below the history tip, so the index covers every block before it and
        // no unindexed write can precede it.
        let provider = HistoricalStateProviderRef::new(&db, 5, ChangesetCache::new())
            .with_pipeline_consistency(inconsistent);
        let result = provider.basic_account(&no_history_addr);
        assert!(matches!(result, Ok(None)), "Never-written account should return None: {result:?}");

        // Test 7: Same queries with consistent pipeline → all succeed
        let consistent = PipelineConsistency {
            execution_tip: Some(30),
            account_history_tip: Some(30),
            storage_history_tip: Some(30),
        };

        let provider = HistoricalStateProviderRef::new(&db, 16, ChangesetCache::new())
            .with_pipeline_consistency(consistent);
        let result = provider.basic_account(&ADDRESS);
        assert!(result.is_ok(), "Should succeed when consistent: {result:?}");
        assert_eq!(result.unwrap().unwrap().nonce, acc_plain.nonce);

        let provider = HistoricalStateProviderRef::new(&db, 5, ChangesetCache::new())
            .with_pipeline_consistency(consistent);
        let result = provider.basic_account(&no_history_addr);
        assert!(result.is_ok(), "Should succeed when consistent: {result:?}");
    }

    /// Tests the gap changeset probe logic.
    ///
    /// The key scenario is: an account's last indexed modification is at or below `hist_tip`, so
    /// history lookup returns `InPlainState`, but the same account is modified again somewhere in
    /// the unindexed gap `(hist_tip, exec_tip]`. Without probing the gap, `PlainState` would be
    /// returned even when it reflects a later value than the queried block.
    #[test]
    fn pipeline_consistency_gap_changeset_probe() {
        let factory = create_test_provider_factory();
        let tx = factory.provider_rw().unwrap().into_tx();

        tx.put::<tables::AccountsHistory>(
            ShardedKey { key: ADDRESS, highest_block_number: u64::MAX },
            BlockNumberList::new([10, 15]).unwrap(),
        )
        .unwrap();

        let acc_before_gap = Account { nonce: 20, balance: U256::ZERO, bytecode_hash: None };
        tx.put::<tables::AccountChangeSets>(
            25,
            AccountBeforeTx { address: ADDRESS, info: Some(acc_before_gap) },
        )
        .unwrap();

        let acc_plain = Account { nonce: 99, balance: U256::ZERO, bytecode_hash: None };
        tx.put::<tables::PlainAccountState>(ADDRESS, acc_plain).unwrap();
        tx.commit().unwrap();

        let db = factory.provider().unwrap();

        let inconsistent = PipelineConsistency {
            execution_tip: Some(50),
            account_history_tip: Some(20),
            storage_history_tip: Some(20),
        };

        // Case A: query before hist_tip, first gap modification is after the query.
        let provider = HistoricalStateProviderRef::new(&db, 18, ChangesetCache::new())
            .with_pipeline_consistency(inconsistent);
        let result = provider.basic_account(&ADDRESS);
        assert!(result.is_ok(), "Case A: gap-probe path should succeed: {result:?}");
        assert_eq!(
            result.unwrap().unwrap().nonce,
            acc_before_gap.nonce,
            "Case A: should return account_before of earliest gap changeset"
        );

        // Case B: query after hist_tip, first gap modification is still after the query.
        let provider = HistoricalStateProviderRef::new(&db, 22, ChangesetCache::new())
            .with_pipeline_consistency(inconsistent);
        let result = provider.basic_account(&ADDRESS);
        assert!(result.is_ok(), "Case B: gap > hist_tip with c > block_number: {result:?}");
        assert_eq!(
            result.unwrap().unwrap().nonce,
            acc_before_gap.nonce,
            "Case B: should return account_before of earliest gap changeset"
        );

        // Case C: the only gap modification is before the queried block, and there are no later
        // changes. PlainState is correct because the value at block 30 equals the value at the
        // execution tip.
        let provider = HistoricalStateProviderRef::new(&db, 30, ChangesetCache::new())
            .with_pipeline_consistency(inconsistent);
        let result = provider.basic_account(&ADDRESS);
        assert!(
            result.is_ok(),
            "Case C: no changeset after block_number -> PlainState: {result:?}"
        );
        assert_eq!(
            result.unwrap().unwrap().nonce,
            acc_plain.nonce,
            "Case C: should return PlainState when no modification exists after block_number"
        );

        // Case D: large gaps are rejected immediately to avoid a slow scan.
        let huge_gap = PipelineConsistency {
            execution_tip: Some(20 + MAX_PIPELINE_GAP_FOR_FALLBACK + 1),
            account_history_tip: Some(20),
            storage_history_tip: Some(20),
        };
        let provider = HistoricalStateProviderRef::new(&db, 18, ChangesetCache::new())
            .with_pipeline_consistency(huge_gap);
        let result = provider.basic_account(&ADDRESS);
        assert!(
            matches!(result, Err(ProviderError::HistoryStateInconsistent { .. })),
            "Case D: large gap must immediately return error: {result:?}"
        );
    }

    #[test]
    fn pipeline_consistency_storage_gap_fallback() {
        let factory = create_test_provider_factory();
        let tx = factory.provider_rw().unwrap().into_tx();

        tx.put::<tables::StoragesHistory>(
            StorageShardedKey {
                address: ADDRESS,
                sharded_key: ShardedKey { key: STORAGE, highest_block_number: u64::MAX },
            },
            BlockNumberList::new([15]).unwrap(),
        )
        .unwrap();

        let entry_at15 = StorageEntry { key: STORAGE, value: U256::from(15) };
        let entry_before_20 = StorageEntry { key: STORAGE, value: U256::from(20) };
        let entry_plain = StorageEntry { key: STORAGE, value: U256::from(200) };
        tx.put::<tables::StorageChangeSets>((15, ADDRESS).into(), entry_at15).unwrap();
        tx.put::<tables::StorageChangeSets>((20, ADDRESS).into(), entry_before_20).unwrap();
        tx.put::<tables::PlainStorageState>(ADDRESS, entry_plain).unwrap();
        tx.commit().unwrap();

        let db = factory.provider().unwrap();
        let inconsistent = PipelineConsistency {
            execution_tip: Some(30),
            account_history_tip: Some(15),
            storage_history_tip: Some(15),
        };

        let provider = HistoricalStateProviderRef::new(&db, 16, ChangesetCache::new())
            .with_pipeline_consistency(inconsistent);
        let result = provider.storage(ADDRESS, STORAGE);
        assert!(
            matches!(result, Ok(Some(value)) if value == entry_before_20.value),
            "Future gap changeset should recover the historical storage value: {result:?}"
        );

        let provider = HistoricalStateProviderRef::new(&db, 25, ChangesetCache::new())
            .with_pipeline_consistency(inconsistent);
        let result = provider.storage(ADDRESS, STORAGE);
        assert!(
            matches!(result, Ok(Some(value)) if value == entry_plain.value),
            "Gap changeset before query should fall through to PlainState: {result:?}"
        );
    }

    /// Builds a v2 database where `ADDRESS` and its `STORAGE` slot are written at blocks 3, 7, 10
    /// and 15. The value before each write is that block's number and the current value is 100,
    /// so the state after block `n` holds the value of the first write above `n`.
    fn v2_factory_with_writes_at_3_7_10_15() -> ProviderFactory<MockNodeTypesWithDB> {
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        let account = |nonce| Account { nonce, balance: U256::from(1000), bytecode_hash: None };
        let info = |nonce: u64| -> revm_state::AccountInfo { account(nonce).into() };
        let slot = U256::from_be_bytes(*STORAGE);

        type Revert = Vec<(Address, Option<Option<revm_state::AccountInfo>>, Vec<(U256, U256)>)>;
        let mut reverts: Vec<Revert> = vec![Vec::new(); 16];
        for block in [3u64, 7, 10, 15] {
            reverts[block as usize] =
                vec![(ADDRESS, Some(Some(info(block))), vec![(slot, U256::from(block))])];
        }
        let storage = HashMap::from_iter([(slot, (U256::from(3), U256::from(100)))]);
        let bundle =
            BundleState::new([(ADDRESS, Some(info(3)), Some(info(100)), storage)], reverts, []);

        let blocks = random_block_range(
            &mut generators::rng(),
            0..=15,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 0..1, ..Default::default() },
        );
        let provider_rw = factory.provider_rw().unwrap();
        provider_rw
            .append_blocks_with_state(
                blocks.into_iter().map(|block| block.try_recover().unwrap()).collect(),
                &ExecutionOutcome { bundle, first_block: 0, ..Default::default() },
                Default::default(),
            )
            .unwrap();
        provider_rw
            .tx_ref()
            .put::<tables::HashedAccounts>(keccak256(ADDRESS), account(100))
            .unwrap();
        provider_rw
            .tx_ref()
            .put::<tables::HashedStorages>(
                keccak256(ADDRESS),
                StorageEntry { key: keccak256(STORAGE), value: U256::from(100) },
            )
            .unwrap();
        provider_rw.commit().unwrap();
        factory
    }

    fn set_stage_checkpoints(
        factory: &ProviderFactory<MockNodeTypesWithDB>,
        checkpoints: &[(StageId, BlockNumber)],
    ) {
        let provider_rw = factory.provider_rw().unwrap();
        for (id, block) in checkpoints {
            provider_rw.save_stage_checkpoint(*id, StageCheckpoint::new(*block)).unwrap();
        }
        provider_rw.commit().unwrap();
    }

    /// Nonce and `STORAGE` value of `ADDRESS` after `block`, read through the entry point RPC uses.
    fn state_after(
        factory: &ProviderFactory<MockNodeTypesWithDB>,
        block: BlockNumber,
    ) -> (Option<u64>, Option<U256>) {
        let state = factory.provider().unwrap().try_into_history_at_block(block).unwrap();
        let nonce = state.basic_account(&ADDRESS).unwrap().map(|account| account.nonce);
        (nonce, state.storage(ADDRESS, STORAGE).unwrap())
    }

    #[test]
    fn v2_history_reads_when_synced() {
        let factory = v2_factory_with_writes_at_3_7_10_15();
        set_stage_checkpoints(
            &factory,
            &[
                (StageId::Execution, 15),
                (StageId::IndexStorageHistory, 15),
                (StageId::IndexAccountHistory, 15),
                (StageId::Finish, 15),
            ],
        );

        assert_eq!(state_after(&factory, 9), (Some(10), Some(U256::from(10))));
        assert_eq!(state_after(&factory, 15), (Some(100), Some(U256::from(100))));
    }

    /// Both history index stages have indexed the run up to Execution, but Finish still reports
    /// the previous head.
    #[test]
    fn v2_history_reads_see_index_above_finish() {
        let factory = v2_factory_with_writes_at_3_7_10_15();
        set_stage_checkpoints(
            &factory,
            &[
                (StageId::Execution, 15),
                (StageId::IndexStorageHistory, 15),
                (StageId::IndexAccountHistory, 15),
                (StageId::Finish, 5),
            ],
        );

        assert_eq!(state_after(&factory, 4), (Some(7), Some(U256::from(7))));
    }

    /// The storage index stage has finished the run while the account index stage has not.
    #[test]
    fn v2_history_reads_while_account_index_runs() {
        let factory = v2_factory_with_writes_at_3_7_10_15();
        set_stage_checkpoints(
            &factory,
            &[
                (StageId::Execution, 15),
                (StageId::IndexStorageHistory, 15),
                (StageId::IndexAccountHistory, 5),
                (StageId::Finish, 5),
            ],
        );

        assert_eq!(state_after(&factory, 4), (Some(7), Some(U256::from(7))));
    }

    /// A run stopped after the index stages and before Finish, and the next run executed further.
    #[test]
    fn v2_history_reads_after_interrupted_run() {
        let factory = v2_factory_with_writes_at_3_7_10_15();
        set_stage_checkpoints(
            &factory,
            &[
                (StageId::Execution, 15),
                (StageId::IndexStorageHistory, 12),
                (StageId::IndexAccountHistory, 12),
                (StageId::Finish, 5),
            ],
        );

        assert_eq!(state_after(&factory, 4), (Some(7), Some(U256::from(7))));
    }

    /// A key first written inside the unindexed range has no history index entry, so the lookup
    /// reports it as never written. Happens when Finish is ahead of the index checkpoints, e.g.
    /// after `db migrate-v2` resets only the index checkpoints.
    #[test]
    fn history_reads_key_first_written_in_unindexed_range() {
        const NEW_ADDR: Address = address!("0x00000000000000000000000000000000000000aa");
        let factory = create_test_provider_factory();
        let provider_rw = factory.provider_rw().unwrap();
        let tx = provider_rw.tx_ref();

        // NEW_ADDR and its slot are created at block 13, above the history index checkpoint.
        tx.put::<tables::AccountChangeSets>(13, AccountBeforeTx { address: NEW_ADDR, info: None })
            .unwrap();
        tx.put::<tables::StorageChangeSets>(
            (13, NEW_ADDR).into(),
            StorageEntry { key: STORAGE, value: U256::ZERO },
        )
        .unwrap();
        let created = Account { nonce: 1, balance: U256::from(5), bytecode_hash: None };
        tx.put::<tables::PlainAccountState>(NEW_ADDR, created).unwrap();
        tx.put::<tables::PlainStorageState>(
            NEW_ADDR,
            StorageEntry { key: STORAGE, value: U256::from(42) },
        )
        .unwrap();
        for (id, block) in [
            (StageId::Execution, 15),
            (StageId::IndexStorageHistory, 12),
            (StageId::IndexAccountHistory, 12),
            (StageId::Finish, 15),
        ] {
            provider_rw.save_stage_checkpoint(id, StageCheckpoint::new(block)).unwrap();
        }
        provider_rw.commit().unwrap();

        let read = |block| {
            let state = factory.provider().unwrap().try_into_history_at_block(block).unwrap();
            (state.basic_account(&NEW_ADDR).unwrap(), state.storage(NEW_ADDR, STORAGE).unwrap())
        };
        assert_eq!(read(12), (None, None));
        assert_eq!(read(14), (Some(created), Some(U256::from(42))));
        assert_eq!(read(15), (Some(created), Some(U256::from(42))));
    }

    /// Finish reports block 5 while Execution and the history index are already at 15, so the
    /// latest state no longer is the state after block 5.
    #[test]
    fn history_read_at_head_while_execution_is_ahead() {
        let factory = v2_factory_with_writes_at_3_7_10_15();
        set_stage_checkpoints(
            &factory,
            &[
                (StageId::Execution, 15),
                (StageId::IndexStorageHistory, 15),
                (StageId::IndexAccountHistory, 15),
                (StageId::Finish, 5),
            ],
        );

        assert_eq!(state_after(&factory, 5), (Some(7), Some(U256::from(7))));
    }
}
