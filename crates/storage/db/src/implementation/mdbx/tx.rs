//! Transaction wrapper for libmdbx-sys.

use super::{cursor::Cursor, utils::*};
use crate::{
    metrics::{DatabaseEnvMetrics, Operation, TransactionMode, TransactionOutcome},
    DatabaseError,
};
use reth_db_api::{
    cursor::{DbCursorRO, DbDupCursorRO},
    table::{Compress, DupSort, Encode, IntoVec, Table, TableImporter},
    transaction::{DbTx, DbTxMut},
};
use reth_libmdbx::{
    ffi::MDBX_dbi, CommitLatency, Transaction, TransactionKind, WriteFlags, RO, RW,
};
use reth_storage_errors::db::{DatabaseWriteError, DatabaseWriteOperation};
use reth_tracing::tracing::{debug, instrument, trace, warn};
use std::{
    backtrace::Backtrace,
    collections::HashMap,
    marker::PhantomData,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

/// Duration after which we emit the log about long-lived database transactions.
const LONG_TRANSACTION_DURATION: Duration = Duration::from_secs(60);

/// Number of consecutive keys a prefetch thread takes at a time.
const PREFETCH_BATCH_SIZE: usize = 256;

/// Wrapper for the libmdbx transaction.
#[derive(Debug)]
pub struct Tx<K: TransactionKind> {
    /// Libmdbx-sys transaction.
    inner: Transaction<K>,

    /// Cached MDBX DBIs for reuse.
    dbis: Arc<HashMap<&'static str, MDBX_dbi>>,

    /// Handler for metrics with its own [Drop] implementation for cases when the transaction isn't
    /// closed by [`Tx::commit`] or [`Tx::abort`], but we still need to report it in the metrics.
    ///
    /// If [Some], then metrics are reported.
    metrics_handler: Option<MetricsHandler<K>>,
}

impl<K: TransactionKind> Tx<K> {
    /// Creates new `Tx` object with a `RO` or `RW` transaction and optionally enables metrics.
    #[inline]
    #[track_caller]
    pub(crate) fn new(
        inner: Transaction<K>,
        dbis: Arc<HashMap<&'static str, MDBX_dbi>>,
        env_metrics: Option<Arc<DatabaseEnvMetrics>>,
    ) -> reth_libmdbx::Result<Self> {
        let metrics_handler = env_metrics
            .map(|env_metrics| {
                let handler = MetricsHandler::<K>::new(inner.id()?, env_metrics);
                handler.env_metrics.record_opened_transaction(handler.transaction_mode());
                handler.log_transaction_opened();
                Ok(handler)
            })
            .transpose()?;
        Ok(Self { inner, dbis, metrics_handler })
    }

    /// Returns a reference to the inner libmdbx transaction.
    pub const fn inner(&self) -> &Transaction<K> {
        &self.inner
    }

    /// Gets this transaction ID.
    pub fn id(&self) -> reth_libmdbx::Result<u64> {
        self.metrics_handler.as_ref().map_or_else(|| self.inner.id(), |handler| Ok(handler.txn_id))
    }

    /// Gets a table database handle by name if it exists, otherwise, check the
    /// database, opening the DB if it exists.
    pub fn get_dbi_raw(&self, name: &str) -> Result<MDBX_dbi, DatabaseError> {
        if let Some(dbi) = self.dbis.get(name) {
            Ok(*dbi)
        } else {
            self.inner
                .open_db(Some(name))
                .map(|db| db.dbi())
                .map_err(|e| DatabaseError::Open(e.into()))
        }
    }

    /// Gets a table database handle by name if it exists, otherwise, check the
    /// database, opening the DB if it exists.
    pub fn get_dbi<T: Table>(&self) -> Result<MDBX_dbi, DatabaseError> {
        self.get_dbi_raw(T::NAME)
    }

    /// Create db Cursor
    pub fn new_cursor<T: Table>(&self) -> Result<Cursor<K, T>, DatabaseError> {
        let inner = self
            .inner
            .cursor_with_dbi(self.get_dbi::<T>()?)
            .map_err(|e| DatabaseError::InitCursor(e.into()))?;

        Ok(Cursor::new_with_metrics(
            inner,
            self.metrics_handler.as_ref().map(|h| h.env_metrics.table_operation_metrics(T::NAME)),
        ))
    }

    /// Runs `seek` for every item on up to `threads` threads, each with its own read-only
    /// transaction and cursor over table `T`.
    ///
    /// A page fault blocks only the thread that hit it, so the disk serves as many reads at once
    /// as there are threads. Threads take consecutive batches, which keeps neighbouring keys of
    /// sorted input on the same thread.
    fn prefetch_with<T, I>(
        &self,
        items: &[I],
        threads: usize,
        seek: impl Fn(&mut Cursor<RO, T>, &I) -> Result<(), DatabaseError> + Sync,
    ) -> Result<(), DatabaseError>
    where
        T: Table,
        I: Sync,
    {
        let threads = threads.min(items.len().div_ceil(PREFETCH_BATCH_SIZE));
        if threads == 0 {
            return Ok(())
        }

        let env = self.inner.env();
        let dbis = &self.dbis;
        let next_batch = AtomicUsize::new(0);
        let worker = || -> Result<(), DatabaseError> {
            let inner = env.begin_ro_txn().map_err(|e| DatabaseError::InitTx(e.into()))?;
            let tx = Tx::<RO>::new(inner, dbis.clone(), None)
                .map_err(|e| DatabaseError::InitTx(e.into()))?;
            let mut cursor = tx.new_cursor::<T>()?;
            loop {
                let start = next_batch.fetch_add(PREFETCH_BATCH_SIZE, Ordering::Relaxed);
                let Some(batch) =
                    items.get(start..items.len().min(start.saturating_add(PREFETCH_BATCH_SIZE)))
                else {
                    return Ok(())
                };
                for item in batch {
                    seek(&mut cursor, item)?;
                }
            }
        };

        std::thread::scope(|scope| {
            let handles = (0..threads)
                .map(|_| {
                    std::thread::Builder::new()
                        .name("db-prefetch".to_string())
                        .spawn_scoped(scope, worker)
                        .map_err(|e| DatabaseError::Other(e.to_string()))
                })
                .collect::<Vec<_>>();
            let mut result = Ok(());
            for handle in handles {
                let outcome = handle.and_then(|handle| {
                    handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                });
                result = result.and(outcome);
            }
            result
        })
    }

    /// If `self.metrics_handler == Some(_)`, measure the time it takes to execute the closure and
    /// record a metric with the provided transaction outcome.
    ///
    /// Otherwise, just execute the closure.
    fn execute_with_close_transaction_metric<R>(
        mut self,
        outcome: TransactionOutcome,
        f: impl FnOnce(Self) -> (R, Option<CommitLatency>),
    ) -> R {
        let run = |tx| {
            let start = Instant::now();
            let (result, commit_latency) = f(tx);
            let total_duration = start.elapsed();

            if outcome.is_commit() {
                debug!(
                    target: "storage::db::mdbx",
                    ?total_duration,
                    ?commit_latency,
                    is_read_only = K::IS_READ_ONLY,
                    "Commit"
                );
            }

            (result, commit_latency, total_duration)
        };

        if let Some(mut metrics_handler) = self.metrics_handler.take() {
            metrics_handler.close_recorded = true;
            metrics_handler.log_backtrace_on_long_read_transaction();

            let (result, commit_latency, close_duration) = run(self);
            let open_duration = metrics_handler.start.elapsed();
            metrics_handler.env_metrics.record_closed_transaction(
                metrics_handler.transaction_mode(),
                outcome,
                open_duration,
                Some(close_duration),
                commit_latency,
            );

            result
        } else {
            run(self).0
        }
    }

    /// If `self.metrics_handler == Some(_)`, measure the time it takes to execute the closure and
    /// record a metric with the provided operation.
    ///
    /// Otherwise, just execute the closure.
    fn execute_with_operation_metric<T: Table, R>(
        &self,
        operation: Operation,
        value_size: Option<usize>,
        f: impl FnOnce(&Transaction<K>) -> R,
    ) -> R {
        if let Some(metrics_handler) = &self.metrics_handler {
            metrics_handler.log_backtrace_on_long_read_transaction();
            metrics_handler
                .env_metrics
                .record_operation(T::NAME, operation, value_size, || f(&self.inner))
        } else {
            f(&self.inner)
        }
    }
}

#[derive(Debug)]
struct MetricsHandler<K: TransactionKind> {
    /// Cached internal transaction ID provided by libmdbx.
    txn_id: u64,
    /// The time when transaction has started.
    start: Instant,
    /// Duration after which we emit the log about long-lived database transactions.
    long_transaction_duration: Duration,
    /// If `true`, the metric about transaction closing has already been recorded and we don't need
    /// to do anything on [`Drop::drop`].
    close_recorded: bool,
    /// If `true`, the backtrace of transaction will be recorded and logged.
    /// See [`MetricsHandler::log_backtrace_on_long_read_transaction`].
    record_backtrace: bool,
    /// If `true`, the backtrace of transaction has already been recorded and logged.
    /// See [`MetricsHandler::log_backtrace_on_long_read_transaction`].
    backtrace_recorded: AtomicBool,
    /// Shared database environment metrics.
    env_metrics: Arc<DatabaseEnvMetrics>,
    /// Backtrace of the location where the transaction has been opened. Reported only with debug
    /// assertions, because capturing the backtrace on every transaction opening is expensive.
    #[cfg(debug_assertions)]
    open_backtrace: Backtrace,
    _marker: PhantomData<K>,
}

impl<K: TransactionKind> MetricsHandler<K> {
    fn new(txn_id: u64, env_metrics: Arc<DatabaseEnvMetrics>) -> Self {
        Self {
            txn_id,
            start: Instant::now(),
            long_transaction_duration: LONG_TRANSACTION_DURATION,
            close_recorded: false,
            record_backtrace: true,
            backtrace_recorded: AtomicBool::new(false),
            #[cfg(debug_assertions)]
            open_backtrace: Backtrace::force_capture(),
            env_metrics,
            _marker: PhantomData,
        }
    }

    const fn transaction_mode(&self) -> TransactionMode {
        if K::IS_READ_ONLY {
            TransactionMode::ReadOnly
        } else {
            TransactionMode::ReadWrite
        }
    }

    /// Logs the caller location and ID of the transaction that was opened.
    #[track_caller]
    fn log_transaction_opened(&self) {
        trace!(
            target: "storage::db::mdbx",
            caller = %core::panic::Location::caller(),
            id = %self.txn_id,
            mode = %self.transaction_mode().as_str(),
            "Transaction opened",
        );
    }

    /// Logs the backtrace of current call if the duration that the read transaction has been open
    /// is more than [`LONG_TRANSACTION_DURATION`] and `record_backtrace == true`.
    /// The backtrace is recorded and logged just once, guaranteed by `backtrace_recorded` atomic.
    ///
    /// NOTE: Backtrace is recorded using [`Backtrace::force_capture`], so `RUST_BACKTRACE` env var
    /// is not needed.
    fn log_backtrace_on_long_read_transaction(&self) {
        if self.record_backtrace &&
            !self.backtrace_recorded.load(Ordering::Relaxed) &&
            self.transaction_mode().is_read_only()
        {
            let open_duration = self.start.elapsed();
            if open_duration >= self.long_transaction_duration {
                self.backtrace_recorded.store(true, Ordering::Relaxed);
                #[cfg(debug_assertions)]
                let open_backtrace = format_args!("{}", self.open_backtrace);
                #[cfg(not(debug_assertions))]
                let open_backtrace = tracing::field::Empty;
                warn!(
                    target: "storage::db::mdbx",
                    ?open_duration,
                    id=%self.txn_id,
                    backtrace=%Backtrace::force_capture(),
                    open_backtrace,
                    "A database read transaction has been open for too long"
                );
            }
        }
    }
}

impl<K: TransactionKind> Drop for MetricsHandler<K> {
    fn drop(&mut self) {
        if !self.close_recorded {
            self.log_backtrace_on_long_read_transaction();
            self.env_metrics.record_closed_transaction(
                self.transaction_mode(),
                TransactionOutcome::Drop,
                self.start.elapsed(),
                None,
                None,
            );
        }
    }
}

impl TableImporter for Tx<RW> {}

impl<K: TransactionKind> DbTx for Tx<K> {
    type Cursor<T: Table> = Cursor<K, T>;
    type DupCursor<T: DupSort> = Cursor<K, T>;

    fn get<T: Table>(&self, key: T::Key) -> Result<Option<<T as Table>::Value>, DatabaseError> {
        self.get_by_encoded_key::<T>(&key.encode())
    }

    fn get_by_encoded_key<T: Table>(
        &self,
        key: &<T::Key as Encode>::Encoded,
    ) -> Result<Option<T::Value>, DatabaseError> {
        self.execute_with_operation_metric::<T, _>(Operation::Get, None, |tx| {
            tx.get(self.get_dbi::<T>()?, key.as_ref())
                .map_err(|e| DatabaseError::Read(e.into()))?
                .map(decode_one::<T>)
                .transpose()
        })
    }

    #[instrument(name = "Tx::commit", level = "debug", target = "providers::db", skip_all)]
    fn commit(self) -> Result<(), DatabaseError> {
        self.execute_with_close_transaction_metric(TransactionOutcome::Commit, |this| {
            match this.inner.commit().map_err(|e| DatabaseError::Commit(e.into())) {
                Ok(latency) => (Ok(()), Some(latency)),
                Err(e) => (Err(e), None),
            }
        })
    }

    fn abort(self) {
        self.execute_with_close_transaction_metric(TransactionOutcome::Abort, |this| {
            (drop(this.inner), None)
        })
    }

    // Iterate over read only values in database.
    fn cursor_read<T: Table>(&self) -> Result<Self::Cursor<T>, DatabaseError> {
        self.new_cursor()
    }

    /// Iterate over read only values in database.
    fn cursor_dup_read<T: DupSort>(&self) -> Result<Self::DupCursor<T>, DatabaseError> {
        self.new_cursor()
    }

    /// Returns number of entries in the table using cheap DB stats invocation.
    fn entries<T: Table>(&self) -> Result<usize, DatabaseError> {
        Ok(self
            .inner
            .db_stat_with_dbi(self.get_dbi::<T>()?)
            .map_err(|e| DatabaseError::Stats(e.into()))?
            .entries())
    }

    /// Disables long-lived read transaction safety guarantees, such as backtrace recording and
    /// timeout.
    fn disable_long_read_transaction_safety(&mut self) {
        if let Some(metrics_handler) = self.metrics_handler.as_mut() {
            metrics_handler.record_backtrace = false;
        }

        self.inner.disable_timeout();
    }

    fn prefetch<T: Table>(&self, keys: &[T::Key], threads: usize) -> Result<(), DatabaseError> {
        self.prefetch_with::<T, _>(keys, threads, |cursor, key| cursor.seek(key.clone()).map(drop))
    }

    fn prefetch_dup<T: DupSort>(
        &self,
        keys: &[(T::Key, T::SubKey)],
        threads: usize,
    ) -> Result<(), DatabaseError> {
        self.prefetch_with::<T, _>(keys, threads, |cursor, (key, subkey)| {
            cursor.seek_by_key_subkey(key.clone(), subkey.clone()).map(drop)
        })
    }
}

#[derive(Clone, Copy)]
enum PutKind {
    /// Default kind that inserts a new key-value or overwrites an existed key.
    Upsert,
    /// Append the key-value to the end of the table -- fast path when the new
    /// key is the highest so far, like the latest block number.
    Append,
}

impl PutKind {
    const fn into_operation_and_flags(self) -> (Operation, DatabaseWriteOperation, WriteFlags) {
        match self {
            Self::Upsert => {
                (Operation::PutUpsert, DatabaseWriteOperation::PutUpsert, WriteFlags::UPSERT)
            }
            Self::Append => {
                (Operation::PutAppend, DatabaseWriteOperation::PutAppend, WriteFlags::APPEND)
            }
        }
    }
}

impl Tx<RW> {
    /// The inner implementation mapping to `mdbx_put` that supports different
    /// put kinds like upserting and appending.
    fn put<T: Table>(
        &self,
        kind: PutKind,
        key: T::Key,
        value: T::Value,
    ) -> Result<(), DatabaseError> {
        let key = key.encode();
        let value = value.compress();
        let (operation, write_operation, flags) = kind.into_operation_and_flags();
        self.execute_with_operation_metric::<T, _>(operation, Some(value.as_ref().len()), |tx| {
            tx.put(self.get_dbi::<T>()?, key.as_ref(), value, flags).map_err(|e| {
                DatabaseWriteError {
                    info: e.into(),
                    operation: write_operation,
                    table_name: T::NAME,
                    key: key.into_vec(),
                }
                .into()
            })
        })
    }
}

impl DbTxMut for Tx<RW> {
    type CursorMut<T: Table> = Cursor<RW, T>;
    type DupCursorMut<T: DupSort> = Cursor<RW, T>;

    fn put<T: Table>(&self, key: T::Key, value: T::Value) -> Result<(), DatabaseError> {
        self.put::<T>(PutKind::Upsert, key, value)
    }

    fn append<T: Table>(&self, key: T::Key, value: T::Value) -> Result<(), DatabaseError> {
        self.put::<T>(PutKind::Append, key, value)
    }

    fn delete<T: Table>(
        &self,
        key: T::Key,
        value: Option<T::Value>,
    ) -> Result<bool, DatabaseError> {
        let mut data = None;

        let value = value.map(Compress::compress);
        if let Some(value) = &value {
            data = Some(value.as_ref());
        };

        self.execute_with_operation_metric::<T, _>(Operation::Delete, None, |tx| {
            tx.del(self.get_dbi::<T>()?, key.encode(), data)
                .map_err(|e| DatabaseError::Delete(e.into()))
        })
    }

    fn clear<T: Table>(&self) -> Result<(), DatabaseError> {
        self.inner.clear_db(self.get_dbi::<T>()?).map_err(|e| DatabaseError::Delete(e.into()))?;

        Ok(())
    }

    fn cursor_write<T: Table>(&self) -> Result<Self::CursorMut<T>, DatabaseError> {
        self.new_cursor()
    }

    fn cursor_dup_write<T: DupSort>(&self) -> Result<Self::DupCursorMut<T>, DatabaseError> {
        self.new_cursor()
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        mdbx::DatabaseArguments, tables, test_utils::create_test_rw_db, DatabaseEnv,
        DatabaseEnvKind,
    };
    use alloy_primitives::{B256, U256};
    use reth_db_api::{
        cursor::DbCursorRO,
        database::Database,
        models::ClientVersion,
        transaction::{DbTx, DbTxMut},
    };
    use reth_libmdbx::MaxReadTransactionDuration;
    use reth_primitives_traits::StorageEntry;
    use reth_storage_errors::db::DatabaseError;
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        thread::sleep,
        time::Duration,
    };
    use tempfile::tempdir;

    #[test]
    fn prefetch_seeks_every_key_once_on_committed_state() {
        const KEYS: u64 = 10_000;

        let db = create_test_rw_db();
        let tx = db.tx_mut().unwrap();
        for key in (0..KEYS).step_by(2) {
            DbTxMut::put::<tables::CanonicalHeaders>(&tx, key, B256::with_last_byte(1)).unwrap();
        }
        tx.commit().unwrap();

        // Not committed, so the parallel readers must not see it.
        let tx = db.tx_mut().unwrap();
        DbTxMut::put::<tables::CanonicalHeaders>(&tx, 1, B256::ZERO).unwrap();

        let keys = (0..KEYS).collect::<Vec<_>>();
        let seeks = keys.iter().map(|_| AtomicUsize::new(0)).collect::<Vec<_>>();
        tx.prefetch_with::<tables::CanonicalHeaders, _>(&keys, 8, |cursor, key| {
            let next_committed = key + key % 2;
            assert_eq!(
                cursor.seek(*key)?.map(|(found, _)| found),
                (next_committed < KEYS).then_some(next_committed)
            );
            seeks[*key as usize].fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
        assert!(seeks.iter().all(|seeks| seeks.load(Ordering::Relaxed) == 1));

        tx.prefetch::<tables::CanonicalHeaders>(&keys, 8).unwrap();
        tx.prefetch::<tables::CanonicalHeaders>(&keys, 0).unwrap();
        tx.prefetch::<tables::CanonicalHeaders>(&[], 8).unwrap();
    }

    #[test]
    fn prefetch_dup_accepts_present_and_missing_keys() {
        let db = create_test_rw_db();
        let tx = db.tx_mut().unwrap();
        let address = B256::with_last_byte(1);
        for slot in 1..=100u8 {
            let entry = StorageEntry { key: B256::with_last_byte(slot), value: U256::from(slot) };
            DbTxMut::put::<tables::HashedStorages>(&tx, address, entry).unwrap();
        }
        tx.commit().unwrap();

        let tx = db.tx().unwrap();
        let mut keys =
            (0..=101u8).map(|slot| (address, B256::with_last_byte(slot))).collect::<Vec<_>>();
        keys.push((B256::with_last_byte(2), B256::ZERO));
        tx.prefetch_dup::<tables::HashedStorages>(&keys, 8).unwrap();
    }

    #[test]
    fn long_read_transaction_safety_disabled() {
        const MAX_DURATION: Duration = Duration::from_secs(1);

        let dir = tempdir().unwrap();
        let args = DatabaseArguments::new(ClientVersion::default())
            .with_max_read_transaction_duration(Some(MaxReadTransactionDuration::Set(
                MAX_DURATION,
            )));
        let db = DatabaseEnv::open(dir.path(), DatabaseEnvKind::RW, args).unwrap().with_metrics();

        let mut tx = db.tx().unwrap();
        tx.metrics_handler.as_mut().unwrap().long_transaction_duration = MAX_DURATION;
        tx.disable_long_read_transaction_safety();
        // Give the `TxnManager` some time to time out the transaction.
        sleep(MAX_DURATION + Duration::from_millis(100));

        // Transaction has not timed out.
        assert!(matches!(
            tx.get::<tables::Transactions>(0).unwrap_err(),
            DatabaseError::Open(err) if err == reth_libmdbx::Error::NotFound.into()));
        // Backtrace is not recorded.
        assert!(!tx.metrics_handler.unwrap().backtrace_recorded.load(Ordering::Relaxed));
    }

    #[test]
    fn long_read_transaction_safety_enabled() {
        const MAX_DURATION: Duration = Duration::from_secs(1);

        let dir = tempdir().unwrap();
        let args = DatabaseArguments::new(ClientVersion::default())
            .with_max_read_transaction_duration(Some(MaxReadTransactionDuration::Set(
                MAX_DURATION,
            )));
        let db = DatabaseEnv::open(dir.path(), DatabaseEnvKind::RW, args).unwrap().with_metrics();

        let mut tx = db.tx().unwrap();
        tx.metrics_handler.as_mut().unwrap().long_transaction_duration = MAX_DURATION;
        // Give the `TxnManager` some time to time out the transaction.
        sleep(MAX_DURATION + Duration::from_millis(100));

        // Transaction has timed out.
        assert!(matches!(
            tx.get::<tables::Transactions>(0).unwrap_err(),
            DatabaseError::Open(err) if err == reth_libmdbx::Error::ReadTransactionTimeout.into()));
        // Backtrace is recorded.
        assert!(tx.metrics_handler.unwrap().backtrace_recorded.load(Ordering::Relaxed));
    }
}
