# Node optimizations

This branch carries two changes that help an archive node stay level with the chain when its database is far larger than its memory. They were made for a BSC archive node, but nothing in them is specific to BSC.

| Change | When it helps | Result |
|---|---|---|
| [Parallel reads in the Execution stage](#parallel-reads-in-the-execution-stage) | Staged sync, when the node catches up in long runs | About 14 blocks/s instead of 4.6 on a BSC archive node |
| [Blocks keep only their own changes](#blocks-keep-only-their-own-changes) | Live sync with `--engine.skip-state-root-validation`, when executed blocks pile up in memory | 0.3 GiB instead of 10 GiB for 600 waiting blocks in a test |

Neither changes what the node saves. The other changes of this branch (historical state, history index, RocksDB cache, readahead) are described in commit `3f88cf75a`.

## Parallel reads in the Execution stage

### The problem

The Execution stage runs one block at a time and reads one value at a time. It also saves a batch one entry at a time and looks up the old value of each entry first. When the state does not fit in memory, most of these reads wait for the disk. An SSD can serve many reads at once, but it only ever got one.

### What changed

Other threads now read the data shortly before the stage needs it, so the stage finds it in memory:

1. **State for the next blocks.** Threads execute upcoming blocks ahead of the stage and throw the results away. With the default settings they work up to 64 blocks ahead. They run on the last saved state, so a transaction can take another path there; the stage then reads what is missing itself. See [`prewarm.rs`](crates/stages/stages/src/stages/execution/prewarm.rs).
2. **Entries that a batch replaces.** Before the hashed state is written, threads read the database pages that hold these entries (`DbTx::prefetch` and `DbTx::prefetch_dup`).
3. **History index.** The latest index entries of all changed accounts and slots are loaded in parallel instead of with one lookup after another (`RocksDBProvider::get_many`).

Points 2 and 3 apply to storage v2, and point 3 only once the history index has caught up with Execution.

All three only read, so the stage writes the same data as before. If executing ahead or loading the pages fails, the stage logs it and reads the data itself, just more slowly.

### Settings

In `reth.toml`:

```toml
[stages.execution]
# Threads for points 2 and 3. 0 turns them off.
prefetch_threads = 32
# Threads for point 1. 0 turns it off.
prewarm_threads = 16
```

### How to check it

The stage logs one `Executed batch` line per batch:

| Field | Meaning |
|---|---|
| `execution` | Time spent executing the blocks |
| `hashed_state_prefetch`, `hashed_state_write` | Time to load the pages, and to write the hashed state |
| `history_index` | Time to load and write the history index |
| `prewarmed_blocks` | Blocks that were executed ahead |
| `prewarm_late_blocks` | Blocks the stage reached first; many of them mean too few `prewarm_threads` |

### Measured

On a BSC archive node, nine batches with 37,008 blocks ran at about 14 blocks/s. Before, the stage averaged 4.6 blocks/s over 85 runs. The speed still depends on how busy the disk is: with this change, single batches ranged from 3 to 26 blocks/s.

## Blocks keep only their own changes

### The problem

In live sync, executed blocks stay in memory until they are saved. Every block also kept a copy of all state changes since the last saved block, not only its own. Block 10 held the changes of 10 blocks, and block 1,900 those of 1,900. Twice as many blocks took about four times the memory.

This shows when the node falls behind, for example because the disk is overloaded. Blocks are then executed faster than they are saved. The BSC block import lets up to 2,048 blocks pile up this way (`MAX_FORK_DEPTH` in reth-bsc). On a BSC archive node, about 1,900 waiting blocks took about 60 GiB.

The copies are only needed to calculate state roots and proofs. With `--engine.skip-state-root-validation` nothing reads them, but the node still made them and waited for them at every block.

### What changed

With that flag, a block now keeps only its own changes, and the node no longer waits for the copies. The code is in `executed_block_without_trie_input` in [`payload_validator.rs`](crates/engine/tree/src/tree/payload_validator.rs).

Every block still leaves an empty entry in the trie changeset cache, as before. Rolling back saved blocks looks for that entry, and without it would recalculate it from trie tables that are not maintained in this mode.

Without the flag nothing changes, because the copies are needed there.

### Measured

In a synthetic test, blocks with 830 changed accounts each were executed and not saved:

| | Before | After |
|---|---|---|
| Memory for 600 waiting blocks | 10 GiB | 0.3 GiB |
| Memory for 1,941 waiting blocks | about 100 GiB (calculated) | 1 GiB |
| Time per block, with 300 to 600 blocks waiting | 26 ms | 6 ms |

Real blocks also hold transactions and receipts, so they take more memory than this.

To check the saved data, a test node with the old code and one with the new code received the same blocks: 30 blocks waiting at once, then a rollback of 10 saved blocks. Everything the two nodes saved was identical, and the state root of the saved state was correct. State queries, traces and receipts matched a node that calculates state roots.

As of 2026-12-23, this change has not run on BSC mainnet yet.

### How to check it

- `reth_sync_block_validation_anchored_overlay_hashed_state_size_count` counts the copies. With the flag it no longer grows.
- `reth_consensus_engine_beacon_executed_blocks` shows how many executed blocks are in memory. It is only updated when a block is added.
- `reth_jemalloc_allocated` shows the memory in use.

### Limits

A large backlog still slows the node down, because every state read searches all waiting blocks.

### Upstream

Upstream reth removed these copies in v2.3.0 ([paradigmxyz/reth#24184](https://github.com/paradigmxyz/reth/pull/24184)). This branch is based on 2.2.0, so the change can be dropped once the base is newer.

## Running without state root validation

With `--engine.skip-state-root-validation`, staged sync leaves out the hashing and Merkle stages, and live sync does not calculate the state root of a block. What to know before turning it on:

- State roots of new blocks are not checked. Gas used, receipts and logs still are.
- `eth_getProof` and `eth_getAccount` return an error.
- Do not add `--minimal` on an archive node, because it prunes the history.
- Note the checkpoint of the `MerkleExecute` stage first. It is needed to go back.

To go back, stop the node, restore that checkpoint and remove the flag. Without the old checkpoint, Merkle ends in a state root mismatch.

```bash
reth-bsc db stage-checkpoints set --stage merkle-execute --block-number <N>
```
