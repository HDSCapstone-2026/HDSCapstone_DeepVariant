# RUN1050 VM Readiness Note

**Inventory source:** checks run on the `dv-wes-full` VM on 2026-11-14.
**Scope:** resident input roster, cached DeepVariant examples, centralized default WES initialization, actual Apptainer isolation, and RUN1050 assignment generation. No sample data were downloaded. Centralized workflow files and source data were not changed; assignment artifacts were written under the private VM run root only.

## Cohort inputs

- The old and new development rosters contain 420 and 630 unique records. They are disjoint and together match the 1,050-record train/tune roster.
- The 1,050 development records split into 1,000 training and 50 tuning records. There are 50 additional, disjoint locked-test records.
- Training/tuning truth labels and target/callable-region assets were present for all development records. Raw development CRAMs were present for only 16 of 1,050 records, so shard reuse is required for this plan unless missing reads are provided later.
- Read, index, truth, target, and callable assets were present for all 50 locked-test records.
- The centralized `run600` manifests have no family/pedigree columns. The only family table found was the older 2,504-sample Phase 3 EDA manifest; it misses 16 train records and indicates 26 family components crossing frozen train/tune/test splits. Per the user's instruction, assignments are random at the individual-sample level and record `family_audit_policy: waived_unverified`; do not claim family-safe splits or silo assignments.

## Cached examples

- The canonical cache view is `/home/ubuntu/workspace/HDSCapstone_DeepVariant/workflows/deepvariant_centralized/examples_run600`. It contains exactly 4,200 links: four train shards for each of 1,000 training records and four tune shards for each of 50 tuning records.
- No incomplete, missing, unexpected, or broken shard links were found. A full gzip integrity scan passed for all 4,200 shards.
- The links resolve into the centralized Nextflow work cache. Federated clients must receive silo-specific, read-only views of their assigned resolved shard files; they must not mount or traverse the shared cache root.
- Reuse the cached shards directly. Do not invoke a downloader or regenerate examples as part of normal RUN1050 preparation.

## Initialization checkpoint

The centralized default WES checkpoint and its matching example metadata were present. The two TensorFlow checkpoint component SHA-256 digests recorded during the inventory were:

- `deepvariant.wes.ckpt.index`: `0d923bbe1e0a6f79573eb4f2dabb6999ac4ba129e8aa4ca7121baa2b8d63a872`
- `deepvariant.wes.ckpt.data-00000-of-00001`: `966871796a23e992cac9d8397e585d4b435192ef9395150af52aa93926af4d62`
- `model.example_info.json`: `10a47721a3ea86f6c25bcabda3af5c31a936a3183847ac8a25857a709359187a`

These hashes were rechecked on 2026-11-14 and match the earlier inventory. Use this exact initialization read-only.

## VM runtime and compatibility probes

- VM: `dv-wes-full` (`brev-he0zskk34`), Ubuntu, 1.1 TB free on `/`, four NVIDIA L40S GPUs. Apptainer/Singularity 1.5.5, Docker, and Nextflow are installed.
- Preinstalled DeepVariant GPU image: `workflows/deepvariant_centralized/containers/deepvariant_latest-gpu.sif`; SHA-256 `661a6389d18e4f0e9d6cf40b8a6d99a51f0f56ef87a9b55b002e2a10cf6606f3`.
- The initial Singularity invocation exposed `/home/ubuntu` by default. With `--containall --no-home --cleanenv` and explicit mounts, the VM probe confirmed assigned-style synthetic train/tune inputs were read-only, unmounted paths and the shared example cache were hidden, the private output remained writable, and all four GPUs were visible. The local federated client commands now use those containment flags and mount the federated scripts directory read-only instead of the full project directory.
- The checkpoint-schema draft ran inside that image and exactly restored/mapped 568 model tensors from the default WES checkpoint. It is still a draft (`compatibility_gate: blocked`) pending the remaining compatibility evidence.
- The local trainer patcher matched the image's packaged DeepVariant training source, compiled the patched sources, and passed synthetic FedAvg (zero proximal term) and FedProx (`mu=0.01`) gradient probes. This does not replace a real-data five-round pilot.

## Generated assignment artifacts

- Private VM run root: `/home/ubuntu/run1050_private` (mode `0700`). It contains the reconciled roster, 10 SHA-256 seeded-random development ledgers, the assignment audit, and two evaluator-only test-strata ledgers. No client ledger contains a test record.
- Seeds: `17`, `29`, `42`, `73`, `101`. Every condition has 1,050 development records and exact per-population quotas. Balanced sites each have 200 train and 10 tune records. Imbalanced site train/tune totals are S1–S5 `100/5`, `100/5`, `200/10`, `300/15`, `300/15`; each population is mixed in the same proportions.
- The assignment audit verified exact membership, deterministic regeneration rule, unique seed ledgers, site/population/split quotas, and separation of all 50 test records into evaluator-only files. Family status is explicitly unaudited.
- No silo-specific staged views have been built yet. No training or pilot has started, and the test reads/labels have not been mounted or evaluated.

## Existing VM worktree state

The VM checkout already had uncommitted changes in `workflows/deepvariant_centralized/nextflow.config` and `workflows/deepvariant_centralized/src/train_frozen.py` when inspected. They were left untouched. All RUN1050 outputs above are outside the Git checkout.

## Remaining VM-only checks

- Generate the minimal client-safe train/tune manifests from each frozen assignment, stage only that silo's cached shard links, and audit actual container mount lists for one assignment/seed before scaling views to all ledgers.
- Finish the full checkpoint compatibility/Flower integration gate and exercise interruption recovery on the VM.
- Before pilot: bind the exact checkpoint and shard hashes into the run lock, review runtime/storage capacity, and verify no test files appear in any client manifest or mount.
- Run the balanced/FedAvg/seed-17 five-round pilot only after those checks pass; keep the locked test evaluator-only.
