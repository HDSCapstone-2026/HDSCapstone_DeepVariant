# Crafting Spec: Container-Isolated Run1050 FedAvg vs FedProx

**Status:** Proposed implementation specification; cohort, container, checkpoint, and optimizer gates remain to be verified.

**Prepared:** 14 November 2026

## 1. Purpose and scope

Implement a controlled DeepVariant WES federation study using the 1,050-person run1050 development roster. Compare two mixed-population client assignments—balanced and imbalanced—and two client-training methods—FedAvg and FedProx. This assignment comparison tests **silo-size imbalance only**: all five silos keep the same 20% share from every superpopulation. It does not test population-composition differences between silos. Run each method under the same fixed round schedule, initialization, silo map, optimizer exposure, and evaluation protocol.

The primary study matrix is **two assignments × two methods × five fixed seeds = 20 runs**. Every run has five synchronous federation rounds and one full local training epoch per silo per round. The 1,050-person roster is split into 1,000 optimizer-training samples and 50 tune samples; tune samples do not contribute gradients. The locked test cohort is separate.

This is a target design. It is not evidence that the run1050 cohort is audited, the target container boundary is effective, or the pinned DeepVariant FedProx path has completed a real-data run.

## 2. User request and reference-document context

### Requirements from the current user request

- Use the old and new source manifests together, for a 1,050-sample development roster.
- Create only the **balanced mixed** and **imbalanced mixed** silo assignments.
- Run clients in containers whose accessible inputs and writable outputs are silo-specific.
- Compare **FedAvg** and **FedProx** under identical rounds.
- Initialize every run from the same default WES checkpoint used by the centralized WES workflow.
- Use data already resident on the VM; do not download or transfer sample data.
- Make end-to-end training and checks resumable after interruption, without silently restarting from round zero.
- Do not modify any file in the centralized workflow.

### Context carried forward from the attached study plan

The attached plan supplies the 1,000-train/50-tune split, five superpopulations with 200 train and 10 tune samples each, fixed seeds, five rounds, one local epoch per round, the `mu=0.01` FedProx starting value, and the held-out evaluation/reporting approach. The user’s static reconciliation reports 1,050 unique records across old/new, no overlap, exact agreement with `run600_trainval.tsv`, and 50 additional disjoint test records in `split_run600_1000.csv`. This establishes the manifest arithmetic, not biological identity, capture-kit, or file-content validity. Family integrity is also unverified for this run; the user later directed sample-level random assignment.

The attached plan also discusses other assignment or aggregation comparisons. They are outside this request: this spec does not add population-pure silos or equal-silo averaging. The 2×2 matrix below defines the work requested here.

## 3. Cohort and audit contract

### 3.1 Development roster

Use the combined old and new records from:

- `workflows/deepvariant_centralized/src/wes/run600_old.tsv`
- `workflows/deepvariant_centralized/src/wes/run600_new.tsv`
- cross-check against `run600_trainval.tsv` and `split_run600_1000.csv` in the same directory.

The source files retain their existing `run600` filenames. `run1050` is the new study/profile name and does not rename or copy those source manifests.

All sample reads, labels, indexes, references, intervals, example caches, and checkpoint inputs must be resolved from their existing VM-local paths. Do not download, upload, copy from a workstation, or add the sample data to Git. Preflight checks fail closed with the missing path if any required input is absent or unreadable; they must not invoke a downloader. Read centralized workflow configuration and checkpoint metadata only. Do not edit, run training through, or write outputs into `workflows/deepvariant_centralized/**`; all implementation, run work, checkpoints, and logs belong under the federated workflow or its private VM run root.

### 3.3 Initial checkpoint and centralized-flow boundary

Use the centralized WES profile's default **starting checkpoint** for every run. The current default is `params.ckpt_dir="${projectDir}/checkpoints/wes_pretrained"` in `workflows/deepvariant_centralized/nextflow.config`; `dv_wes_pipeline.nf` consumes `deepvariant.wes.ckpt.index`, `deepvariant.wes.ckpt.data-00000-of-00001`, and the matching `model.example_info.json`. Resolve these paths on the VM and record SHA-256 digests for all three files in the server-side run lock. Mount the files read-only into the federated server/client path that needs initialization. If the centralized WES run being matched explicitly overrode `ckpt_dir`, use the resolved checkpoint that run actually used and record the override provenance. Do not substitute a downloaded copy, converted inference engine, or fine-tuned checkpoint. Confirm the checkpoint ID, tensor schema, and digests match across all 20 cells before training. The centralized workflow remains a read-only source and must not appear in the implementation change list.

The proposed roster is:

| Superpopulation | Training samples | Tune samples | Total |
|---|---:|---:|---:|
| AFR | 200 | 10 | 210 |
| AMR | 200 | 10 | 210 |
| EAS | 200 | 10 | 210 |
| EUR | 200 | 10 | 210 |
| SAS | 200 | 10 | 210 |
| **Total** | **1,000** | **50** | **1,050** |

Before staging data, materialize a canonical, headered manifest with one row per person and explicit `sample_id`, `superpopulation`, `split`, WES read/index paths, WGS label/index paths, reference/build, target/callable interval paths, and file checksums. Include `family_id` only when it is backed by a current, audited source; otherwise leave it unavailable and record `family_audit_policy: waived_unverified`. Verify sample identity, unique sample IDs, complete indexes, split totals, population totals, and that old/new manifests contain no duplicates. Confirm capture-kit metadata and target intervals per sample; if those are unavailable, mark the reused target definition as an unverified assumption.

The current run600 manifests contain no family fields. The only VM family table found is an older 2,504-sample Phase 3 EDA manifest; it is missing 16 train records and indicates 26 family components crossing the frozen train/tune/test splits. Per the user's 2026-11-14 instruction, assign individual samples randomly within the fixed mixed-design strata without using that table. This does not guarantee family separation across splits or silos. Record that limitation in every assignment audit and report; do not describe these assignments as family-safe or independent of relatedness.

Treat the 1KGP WGS calls used as labels or held-out comparators as a **concordance comparator**, not independent truth. Report WES-to-WGS concordance as concordance. Keep any GIAB truth-based evaluation separate and use it only where the assay, target, reference, and sample data are suitable.

### 3.2 Locked evaluation cohort

The 50 tune samples are used only for local monitoring under a fixed rule; they are not included in local optimizer updates. Keep the 50 held-out 1KGP test records reported in `split_run600_1000.csv` out of all client manifests, container mounts, Flower messages, and training inputs. The attached plan also proposes a separate GIAB HG001–HG007 benchmark; confirm availability and interval compatibility before using it.

Freeze evaluation samples, intervals, scoring settings, and test-to-silo strata before training. Generate one server-only `test_strata.tsv` per assignment and reuse it across methods and training seeds. Within each superpopulation, rank the ten held-out test sample IDs by SHA-256 of `run1050-test-strata-v1|assignment_id|superpopulation|sample_id` (lexicographic digest order, sample ID as tie-breaker), then allocate them to S1–S5 in order to fill the assignment-specific quotas below. This rule is independent of model results and training seed. Hash and retain the strata file with the evaluator's run lock; do not send test IDs, the test manifest, test hash, or strata ledger to clients or include them in Flower requests/updates. For comparable silo summaries, the attached plan's proposed strata are:

- **Balanced:** within each superpopulation, assign 2 test samples to each silo (10 test samples per silo total).
- **Imbalanced:** within each superpopulation, assign 1, 1, 2, 3, and 3 test samples to S1–S5 (5, 5, 10, 15, and 15 per silo total).

The **primary comparison** for every run is performance on the same complete 50-person locked test set, with per-superpopulation results reported separately. Those full-test and per-superpopulation metrics are the only cross-condition comparisons. The test-to-silo strata above are assignment-specific summaries only: because their silo sample counts differ between balanced and imbalanced conditions, they must not be used as direct balanced-versus-imbalanced contrasts. Test data and its hashes/assignment ledger remain on the evaluator side and are never copied to a silo container or Flower client.

## 4. Experimental design

### 4.1 Silo assignments

Both assignments use five logical clients (`S1`–`S5`). Each assignment partitions the same 1,000 training and 50 tune records exactly once. Neither assignment changes the cohort or population proportions inside a silo; the imbalanced condition changes silo size only.

**A. Balanced, mixed**

| Population | S1 | S2 | S3 | S4 | S5 | Population total |
|---|---:|---:|---:|---:|---:|---:|
| AFR train | 40 | 40 | 40 | 40 | 40 | 200 |
| AMR train | 40 | 40 | 40 | 40 | 40 | 200 |
| EAS train | 40 | 40 | 40 | 40 | 40 | 200 |
| EUR train | 40 | 40 | 40 | 40 | 40 | 200 |
| SAS train | 40 | 40 | 40 | 40 | 40 | 200 |
| **Training total** | **200** | **200** | **200** | **200** | **200** | **1,000** |

Every silo also receives 2 tune samples from each population: 10 tune samples per silo and 50 total.

**B. Imbalanced, mixed**

| Population | S1 | S2 | S3 | S4 | S5 | Population total |
|---|---:|---:|---:|---:|---:|---:|
| AFR train | 20 | 20 | 40 | 60 | 60 | 200 |
| AMR train | 20 | 20 | 40 | 60 | 60 | 200 |
| EAS train | 20 | 20 | 40 | 60 | 60 | 200 |
| EUR train | 20 | 20 | 40 | 60 | 60 | 200 |
| SAS train | 20 | 20 | 40 | 60 | 60 | 200 |
| **Training total** | **100** | **100** | **200** | **300** | **300** | **1,000** |

Tune allocations follow the same proportions: for **each** population assign 1, 1, 2, 3, and 3 tune samples to S1–S5. Silo tune totals are 5, 5, 10, 15, and 15.

Generate one deterministic pseudo-random assignment ledger for each `(assignment, seed)`, with exactly one row per development sample and fields `sample_id`, `split`, `superpopulation`, `site_id`, `seed`, `randomization_rule`, and `family_audit_status`. Within each `(split, superpopulation)` stratum, rank sample IDs by SHA-256 of `run1050-random-v1|seed|split|superpopulation|sample_id`, then allocate in S1-to-S5 order to the exact quotas. Break hash ties by sample ID. Use the same seeded order for balanced and imbalanced assignments to pair their sample ordering; reuse the exact resulting ledger for FedAvg and FedProx within the same assignment and seed. Save and hash all ledgers before training. Set `family_audit_status: not_audited` and record `family_audit_policy: waived_unverified` in the audit.

### 4.2 Method arms and rounds

Run this 2×2 design for seeds `17`, `29`, `42`, `73`, and `101`:

| Assignment | Client objective | Local objective | Server aggregation |
|---|---|---|---|
| Balanced | FedAvg | Standard DeepVariant task loss | **Person-count-weighted FedAvg**; `n_i / 1,000` = 20% per silo |
| Balanced | FedProx | Task loss plus proximal penalty, `mu=0.01` | **Person-count-weighted FedAvg**; same weights as FedAvg |
| Imbalanced | FedAvg | Standard DeepVariant task loss | **Person-count-weighted FedAvg**; 10%, 10%, 20%, 30%, 30% for S1–S5 |
| Imbalanced | FedProx | Task loss plus proximal penalty, `mu=0.01` | **Person-count-weighted FedAvg**; same weights as FedAvg |

`n_i` is the number of distinct optimizer-training people in silo i, not tune samples, generated genomic examples, or optimizer steps. **FedProx changes the client-side training objective; it does not define a different server aggregation rule.** Both FedAvg and FedProx use the same **person-count-weighted FedAvg** aggregation. Use that exact aggregation name in the config, round records, and reports, with `client_objective_method` recorded separately as `fedavg` or `fedprox`. In balanced assignment, every silo has equal weight. In imbalanced assignment, the weights differ by silo size.

The strategy must not use Flower's `fit_result.num_examples` as the aggregation weight for this study: the client currently reports eligible generated examples there, and generated-example yield varies with coverage. Preserve that field and the `eligible_examples` metric for generated-example accounting. Add a distinct `training_sample_count` metric sourced from the validated train manifest. The server loads the pre-frozen assignment ledger summary for the current run and requires each authenticated site to report exactly its expected count (balanced: 200 each; imbalanced: 100, 100, 200, 300, 300). It then uses those counts—not generated examples or client-reported arbitrary weights—to calculate `n_i / sum(n_i)` in the **person-count-weighted FedAvg** aggregator. Bind the count to the approved assignment/manifest digest and record both count sources in the round audit. A mismatch fails the round.

Implement this weighting path in the shared guarded aggregation logic used by **both** FedAvg and FedProx. Do not fall back to Flower's default `num_examples` weighting for either method. Include cases where generated-example counts intentionally disagree with training-person counts to prove the weights follow people. Emit `aggregation_method: person_count_weighted_fedavg` in every committed round and final report; emit `client_objective_method: fedavg|fedprox` separately.

The FedAvg local objective is the normal task loss `F_i(w)`. FedProx uses:

```text
F_i(w) + (mu / 2) * ||w - w_round_start||^2
```

Use `mu=0.01` as the pre-registered starting value. Keep `w_round_start` fixed to the immutable global checkpoint distributed at the beginning of that round. Apply the penalty only to the exact trainable variables in the validated DeepVariant tensor schema. Do not substitute weight decay, gradient clipping, interpolation, or a post-training correction. Record the resolved `mu` in every client request and update manifest.

For every seed and assignment, both methods use the same initial official DeepVariant 1.10.0 WES checkpoint, variable schema, example shards, optimizer, learning rate, batch size, local data order seed, local epoch count, round count, evaluation map, and client membership. Use five synchronous rounds with one complete local epoch per silo per round. Each training sample receives five full passes in both methods; tune samples receive no gradient updates. Process the final partial batch (`drop_remainder=false`). Record examples and optimizer steps per silo and round; do not oversample smaller silos to equalize counts.

Freeze the remaining training settings from the run1050 WES profile before launch. The working proposal is `freeze_through=mixed10`, batch size 1,024, learning rate 0.0001, EMA enabled, and the same optimizer/momentum/loss settings for all arms. Verify those settings against the pinned DeepVariant runtime and record resolved values in the run lock. Do not initialize from an existing run1050 fine-tuned checkpoint that has seen these samples.

Five seeds × four assignment-method cells produce **20 runs**. Within a seed, the same seed value pairs assignment and method outcomes. Preserve seed-level results; do not treat paired conditions, variants, or samples across runs as independent replicates.

This corresponds to 10 frozen assignment ledgers (2 assignments × 5 seeds), 100 server rounds (20 runs × 5 rounds), and 500 silo-round local training executions (20 runs × 5 rounds × 5 clients). FedAvg and FedProx ledgers are paired and reused within each assignment/seed.

### 4.3 Real-data compute pilot

The first execution stage is the paired **balanced mixed + FedProx + seed 17** and **imbalanced mixed + FedProx + seed 17** runs. Run each through the same five-round schedule and tune monitoring with the centralized WES initialization and person-count-weighted FedAvg aggregation. Do not mount, open, or evaluate on the locked test set during training. These are two of the 20 planned cells, not extra runs. After both final checkpoints are frozen, evaluate them centrally against the same locked test set and compare the results. For transient interruption, resume the same nonterminal attempt from verified checkpoints. If an unrecoverable contract error requires a new attempt after correction, retain and link the prior attempt and resume from its last compatible verified checkpoint; do not replace the planned cell with a different seed.

Before the paired runs, record capacity budgets for wall time, GPU/CPU use, scratch peak, durable storage, and update/model transfer. Measure per-round local runtime by silo, GPU/CPU and memory peaks, scratch growth, checkpoint/update sizes, network transfer, and interruption/recovery events. After round five, check completeness and hashes of every expected artifact, checkpoint validation, and reporting records. Continue to the other 18 planned cells only if both runs have all five clients complete every round, artifacts are complete, the central evaluation is complete, and measured resource use fits the reserved capacity for the remaining study. Otherwise adjust the implementation/capacity plan, document the change, and recover the same planned cells from their last compatible verified checkpoints before scheduling the rest.

## 5. Container and data isolation design

### 5.1 Services and trust boundaries

Run the following separately pinned containers:

1. **Five silo client containers:** one per silo ID (`S1`–`S5`), running the Flower client/controller and site-local DeepVariant/Nextflow training subprocess. Each has access only to its silo's input snapshot and private writable run/output area.
2. **Federation server/aggregator container:** distributes the approved global checkpoint, authenticates clients, validates update bundles, aggregates approved tensors, commits immutable global checkpoints, and writes server audit records. It has no mount or credential for any client CRAM/BAM, sample-level truth/label, train/tune manifest, or locked evaluation input.
3. **Central evaluator container:** receives only a frozen checkpoint bundle and the separate locked evaluation inputs, mounted read-only. It writes evaluation outputs to a central evaluation-only output root. The evaluator does not mount client training inputs or client-local output roots.

An orchestration/controller service may start or monitor these containers, but it must not merge their data mounts. No client container shares a writable volume with another client. No site-to-site network route is allowed. Clients connect only to the authenticated federation endpoint and approved artifact registry. The server sends a round-start model and receives a signed update bundle over this channel; client messages never convey filesystem paths that grant access.

```mermaid
flowchart LR
  subgraph Clients[Isolated client containers]
    S1[S1: own inputs RO<br/>own outputs RW]
    S2[S2: own inputs RO<br/>own outputs RW]
    S3[S3: own inputs RO<br/>own outputs RW]
    S4[S4: own inputs RO<br/>own outputs RW]
    S5[S5: own inputs RO<br/>own outputs RW]
  end
  S1 -- mTLS model/update --> AGG[Aggregator<br/>no sample data mounts]
  S2 -- mTLS model/update --> AGG
  S3 -- mTLS model/update --> AGG
  S4 -- mTLS model/update --> AGG
  S5 -- mTLS model/update --> AGG
  AGG -- frozen checkpoint only --> EVAL[Evaluator]
  TEST[(Locked test inputs RO)] --> EVAL
  EVAL --> METRICS[(Evaluation outputs)]
```

For an initial Brev implementation, the five silo containers may run on one VM only as a **container-boundary software pilot**. Container isolation does not protect one silo from the host root user, container-runtime administrator, or privileged VM operator. If the study claims independent-site or host-administrator isolation, place silos on separate VMs or equivalent independently administered hosts, with separate credentials and storage ACLs. Record the chosen trust boundary in all reports.

### 5.2 Per-silo mount contract

Each silo container may mount only:

- `/inputs` — that silo's filtered train/tune manifests, assigned read and label files, indexes, target/callable intervals, reference/model inputs required for execution; mount read-only.
- `/run/site` — that silo's private temporary files, local checkpoint, logs, and status records; writable only by that silo container identity.
- `/run/secrets` — that silo's client certificate/key and scoped credentials; read-only, injected at runtime and never baked into an image or passed in command-line arguments.

The client exports a validated tensor-only update bundle over the authenticated server API. The client must not write to a shared update directory that other clients can read. Raw WES reads, truth labels, sample manifests, local predictions, and per-sample metrics remain in that silo's boundary. Only explicitly approved parameter tensors, training sample count, approved scalar metrics, and provenance metadata cross to the aggregator.

Mounts must be exact silo roots, never a shared parent containing all five silos. Validate resolved paths and symlinks against allowlists before launch. Reject `..` traversal, symlink escapes, unexpected bind mounts, host-root mounts, writable inputs, or mount overlap with another silo or evaluator. A directory named for a silo is not an access control; test the effective container mounts and actual UID/GID permissions.

### 5.3 Container hardening and network policy

Build images from pinned source revisions and immutable digests. Record DeepVariant, Flower, Nextflow, CUDA/GPU runtime, helper scripts, and base-image versions; generate an SBOM and verify image signatures/digests before run. Use a non-root numeric user, read-only root filesystem, dropped Linux capabilities, `no-new-privileges`, restrictive seccomp, CPU/memory/PID/tmpfs limits, and a private network. Do not grant privileged mode, host PID/IPC namespaces, Docker socket access, or broad home/project mounts. Grant GPU access only to containers that require it. Keep certificates, storage credentials, real per-silo paths, and private Compose/environment files out of Git.

Use mutual TLS from each registered client to the federation server. Bind each certificate to one fixed site ID on the server; do not trust a client-supplied `site_id` alone. Deny client-to-client traffic. Deny access from all clients to the evaluator and locked-test storage. Restrict registry and control-plane access to required endpoints. Log authentication, denied connection attempts, effective image/config hashes, mount inventory, and administrative changes.

### 5.4 Isolation acceptance probes

Before moving real cohort data into containers, run synthetic probes under the same runtime identities and deployment configuration:

- Each silo can read its own mounted input and write to its own output.
- Each silo cannot list/read another silo's inputs or outputs, the locked test root, or server-only data.
- Each silo cannot write into its read-only input mount or another silo's output.
- Symlink and path traversal probes cannot escape `/inputs` or `/run/site`.
- The server/aggregator cannot access CRAM/BAMs, labels, sample manifests, or local prediction files.
- The evaluator can read only the frozen evaluation input and approved checkpoint; no silo input root is mounted.
- Network probes confirm clients can reach the server, cannot reach peer containers, and cannot connect to the evaluator's storage or control port.
- A mismatched, expired, revoked, or unregistered client certificate is rejected.

Record command/image identity, effective UID/GID, mount table, test outcome, and evidence hashes. A failed probe blocks real-data execution. A single-host pass demonstrates container-level controls against client processes only; it does not prove resistance to the VM administrator.

## 6. Model and update contract

Before model training, freeze a run lock that hashes the canonical cohort manifest, assignment ledgers, training configuration, container digests, DeepVariant source patch, reference, example-generation settings, initial WES checkpoint, and tensor schema. The initial WES checkpoint must be the same resolved centralized default/override defined in §3.3; verify the index, data shard, and `model.example_info.json` digests. The federated path only reads these VM-local files and mounts them read-only. If any is unavailable, stop; do not download or regenerate it.

The global checkpoint is immutable and versioned by experiment, seed, assignment, method, and round. Each client starts each round from the same committed round-start bundle. A client update manifest binds:

- run, seed, assignment, method, site, and round IDs;
- parent global checkpoint ID and digest;
- client certificate/site identity;
- schema/config/image digests;
- eligible training sample count, examples processed, and optimizer steps;
- `mu` (FedProx only), task optimizer settings, and proximal-variable list;
- payload checksum and approved aggregate-only metrics.

The server quarantines updates until signature, identity, parent, schema, variable names/order/shapes/dtypes, finite values, payload checksum, sample count, and required-client quorum all pass. Reject stale/duplicate updates, missing or extra tensors, optimizer slots, incompatible EMA/non-trainable state, NaN/Inf values, mismatched parents, and unregistered clients. A rejected or missing client causes the round to fail; do not silently aggregate four of five clients or lower quorum mid-run.

Do not average arbitrary TensorFlow checkpoint files. Define a versioned tensor contract that distinguishes trainable parameters, frozen parameters, EMA inference parameters, non-trainable inference state, counters, and optimizer slots. FedProx regularizes the registered trainable variables against the round-start values; do not include frozen weights or optimizer state in the penalty. Preserve frozen variables unchanged. Define and validate how EMA inference weights are produced. Do not average optimizer slots. Complete a deterministic serialization/restore/round-trip/inference smoke check for the exact pinned image before a real aggregation run.

After successful validation, compute **person-count-weighted FedAvg** over the five accepted updates. Commit the resulting checkpoint atomically as a candidate. Run compatibility, restore, save/reload, and inference checks before it becomes the next round's global checkpoint. Preserve every accepted and rejected bundle and decision record immutably.

## 7. Run lifecycle and storage layout

Create a unique immutable experiment root per condition and seed. Do not reuse centralized `results/`, `training/`, work directories, or active 70-/35-sample output roots.

```text
run1050_containerized/
  federation_run_lock.json     # no locked-test paths, IDs, or hashes
  assignments/<assignment>/<seed>.tsv
  sites/<silo_id>/rounds/<round>/attempts/<attempt>/
    request.json
    local_checkpoint/       # silo-private
    metrics.json            # approved aggregates only leave site
    status.json
  server/<assignment>/<method>/<seed>/rounds/<round>/
    received_updates/       # validated tensor bundles only
    global_checkpoint.bundle/
    status.json
  evaluation/<model_id>/
    server_run_lock.json       # evaluator-only test/strata hashes and paths
    sample_metrics.csv
    summary.json
    hap.py/
  audit/
```

Keep a stable run ID and attempt ID for each matrix cell and silo-round. On transient failure, preemption, or an interrupted check, resume that same nonterminal attempt after verifying its run lock, manifest/config/image fingerprints, round parent, and checkpoint checksums. Preserve committed updates and candidate checkpoints immutably; reuse verified artifacts and rerun interrupted validation against the same candidate. A new attempt is allowed only when the prior attempt is terminal or a documented recovery transition requires it; link it to the last verified checkpoint and preserve the old attempt. Never delete the persistent work directory/cache or restart an otherwise recoverable run at the initial checkpoint.

Nextflow `-resume` with the same work directory is required for completed process reuse, but it is not sufficient for interruption during a running DeepVariant task. The federated training hook must atomically checkpoint model tensors, optimizer slots, EMA state, RNG and data-order state, epoch/batch cursor, round-start checkpoint ID, and FedProx `mu`/proximal-variable set where applicable. Resume from the last verified local checkpoint and continue at the next uncommitted batch; the server must reconstruct round state from immutable global bundles and round records. A fingerprint mismatch is a hard stop, not permission to fall back to round zero. Keep `interrupted` and `recoverable_failure` nonterminal; reserve terminal `failed` for unrecoverable contract or data errors. Store compact reports and provenance in backed-up project storage, large read intermediates/checkpoints on configured scratch, and record retention policy and artifact locations. Emit machine-readable `request.json`, `metrics.json`, `status.json`, and server round records with run IDs, timestamps, hashes, process/job IDs, terminal status, checkpoint IDs, and checksums.

## 8. Evaluation and reporting

Evaluate only the final frozen checkpoint from each of the 20 runs on the same locked test records and intervals. Do not select round or hyperparameters from held-out test performance. If intermediate-round evaluation is needed for debugging, keep it off the locked test; use tune monitoring only under the predeclared non-selection rule.

Report SNP and INDEL precision, recall, F1, and counts at the sample level on the **same full locked test set** for all conditions. Per-superpopulation results are primary strata. Summarize assignment-specific test-to-silo strata only as descriptive within-condition summaries; do not use them as balanced-versus-imbalanced contrasts. Provide equal-sample macro summaries, pooled TP/FP/FN metrics, and worst-silo results with sample counts. Report five-seed mean, standard deviation, and range, plus paired FedAvg-vs-FedProx differences within each assignment and seed. Include `client_objective_method` and `aggregation_method: person_count_weighted_fedavg` in all reports so the local algorithm and aggregation are not conflated. Keep all seed- and sample-level records available. Distinguish WES-to-WGS concordance from GIAB truth-based results. Do not describe a concordance score as independent truth accuracy.

## 9. Proposed repository deliverables

Add a separate run1050 implementation profile; do not change defaults for the existing 70-person or stage-35 profiles.

```text
docs/RUN1050_CONTAINERIZED_FEDAVG_FEDPROX_CRAFTING_SPEC.md
workflows/deepvariant_federated/
  config/federation.run1050.yaml
  config/container.run1050.example.yaml
  config/compose.silo.example.yaml
  config/compose.server.example.yaml
  schemas/run1050_assignment.schema.json
  scripts/build_run1050_silo_assignments.py
  scripts/validate_run1050_assignments.py
  scripts/verify_container_boundary.py
  manifests/run1050/README.md
```

Keep generated sample IDs, private paths, real manifests, certificates, tokens, and per-deployment Compose files out of Git. Commit only generic templates and schemas. Add run1050-specific output and scratch paths to the workflow's ignore rules.

The implementation deliverables must include these source changes, not only the run1050 profile:

- **Strategy mode:** generalize `deepvariant_federated/strategy.py` and its server factory to support both standard FedAvg clients and FedProx clients. FedAvg does not require or fabricate a proximal-loss attestation. Both modes require the shared federated trainer/checkpoint/recovery hook gate; only FedProx requires the active proximal flag, exact `mu`, round-start checkpoint ID, proximal-variable list, and schema attestation. Both modes use the same guarded custom sample-count aggregator and quorum/compatibility checks. Do not disable checkpoint validation, identity binding, or fail-round behavior to get FedAvg running.
- **Client training mode:** update `deepvariant_federated/client.py`, `flower_client.py`, and the DeepVariant adapter/training hook so the configured method reaches the actual local loss path. FedAvg uses the standard loss; FedProx adds the validated proximal term. Rename/generalize FedProx-only client wrappers if needed. Return generated-example counts separately from `training_sample_count` and do not send a proximal attestation for FedAvg.
- **Aggregation count contract:** update the update/result schema and client/server validators so generated examples remain in `fit_result.num_examples`/`eligible_examples`, while `training_sample_count` is separately reported and checked against a server-approved per-run assignment summary. Aggregate with `training_sample_count / total_training_sample_count` for both methods. Do not use Flower's implicit default `fit_result.num_examples` weights.
- **Configurable client IDs:** accept the configured unique IDs `S1`–`S5` instead of restricting them to `AFR`, `AMR`, `EAS`, `EUR`, and `SAS`. Replace hard-coded `SILO_IDS` checks in `schemas.py`, `deepvariant_federated/config.py`, `deepvariant_federated/rounds.py`, `deepvariant_federated/client.py`, and strategy validation with one strict, documented ID validator (for example, `^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$`) plus the trusted per-run allowlist. The ID names identify clients only; they do not assert population composition. Validate the Flower proxy-to-client map still binds exactly one authenticated client to each configured ID.
- **Run1050 schemas and controllers:** extend client run requests, client updates, and federation/server configuration with assignment ID, client objective method, seed, the site's train/tune-manifest and development-assignment digests, expected per-client training-person counts, generated-example count, and `aggregation_method: person_count_weighted_fedavg`. Keep expected per-client counts in server policy; do not infer them from a client-provided weighting value. Keep the locked-test manifest, hash, and test-strata hash only in the server/evaluator-only run lock/configuration. Exclude them from client-visible run requests, update records, Flower messages, and silo configuration.
- **Tests and fixtures:** add unit/integration coverage for FedAvg without FedProx attestations, FedProx attestation rejection when missing or mismatched, configurable `S1`–`S5` IDs and rejection of unregistered IDs, exact sample-count weights for both assignment layouts, generated-example counts that disagree with person counts, forged/mismatched sample counts, and fail-round behavior. Add paired client tests proving both methods receive identical round count/data schedule while only FedProx adds the proximal term.

The new run1050 federation configuration must expose at least: five configured client IDs; assignment ID; `client_objective_method` (`fedavg` or `fedprox`); seed; rounds=5; local epochs=1; silo-local train/tune manifest paths; initialization checkpoint ID/digest; tensor schema; `mu=0.01` only for FedProx; `aggregation_method=person_count_weighted_fedavg`; `aggregation_weight_source=training_sample_count`; per-client expected training-person counts; required-client quorum=5; runtime/image digests; per-silo input/output allowlists; server endpoint/certificate map; and finite production timeout policy. Store secrets outside the config and image. The server/evaluator-only run lock holds the locked-test manifest/hash and deterministic test-strata digest; do not expose those values in any client config or request.

## 10. Implementation sequence and acceptance gates

1. **Cohort gate:** canonicalize old/new manifests; reconcile exactly 1,050 unique development samples; verify 1,000 train/50 tune and five population totals; audit identities, families, labels, capture metadata, paths, and checksums.
2. **Assignment gate:** generate seeded sample-level random balanced and imbalanced ledgers for all five seeds; verify exact per-population quotas, partition uniqueness, no missing/duplicate IDs, and test separation; record family status as `not_audited` and freeze/hash all maps before training.
3. **Image and isolation gate:** pin/build images; pass synthetic mount, filesystem, path-escape, network, and identity probes for the exact deployment profile; document the host-admin trust limit.
4. **Checkpoint gate:** validate the exact WES initialization and variable schema; prove restore, the shared FedAvg/FedProx trainer and recovery hook, FedProx proximal-term placement, deterministic bundle round trip, frozen-weight preservation, and inference compatibility.
5. **Algorithm gate:** using deterministic toy tensors, verify FedAvg and FedProx use identical aggregation weights; verify FedProx adds the proximal term only to the registered trainable variables and keeps round-start weights fixed; confirm `mu=0` follows the non-proximal client path.
6. **Pilot gate:** run one synthetic round and one non-evaluative end-to-end pipeline smoke without real held-out inputs. Verify update quarantine, signatures, all-five quorum, immutable checkpoints, status records, and same-attempt recovery after an injected interruption.
7. **Two-run real-data stage:** run balanced-mixed/FedProx/seed-17 and imbalanced-mixed/FedProx/seed-17 for all five rounds after gates 1–6 pass, with locked test data inaccessible to training clients. These occupy two of the 20 planned cells. Demonstrate same-attempt recovery on the VM without re-downloading inputs or restarting from the initial checkpoint. Freeze both final models, evaluate them centrally on the identical locked test set, and review runtime, resource use, failures, and artifacts before continuing.
8. **Study execution:** after the paired-run review passes, run the remaining 18 planned cells. Freeze all final checkpoints before staging or mounting the locked test data.
9. **Reporting gate:** validate that every run has complete provenance, per-sample metrics, population/silo strata, paired method contrasts, and accurately labeled concordance/truth endpoints.

The study is complete only when all 20 planned runs either reach a terminal, auditable status or are explicitly recorded as failed/aborted; failed runs are not silently replaced with a different seed or assignment. Report gate failures and limitations alongside results. Before implementation is accepted, inspect changed paths and verify none are under `workflows/deepvariant_centralized/**`.

## 11. Current repository status and constraints

The current `workflows/deepvariant_federated` area contains a DeepVariant Flower path and separate Brev tooling, but its checked-in federation profiles describe 70-person and 35-person protocols. The generic Flower smoke path uses a synthetic PyTorch model and is not DeepVariant evidence. Repository documentation reports that the DeepVariant FedProx hook/strategy exists but the exact pinned runtime, optimizer-step comparison, real run1050 manifests, and container ACL/mount probes remain unvalidated. Treat these as blockers to real-data execution, not as reasons to claim the requested study is already runnable.

Create run1050-specific config, assignment generation, and container templates alongside existing code. Do not repurpose stage-35 inputs, 70-person manifests, or `federation.yaml` in place. If current implementation behavior differs from the stated contract, update the implementation or amend this spec before launch; preserve audit evidence for every approved deviation.
