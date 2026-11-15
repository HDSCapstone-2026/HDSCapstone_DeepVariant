# Run1050 Container-Isolated FedAvg/FedProx Implementation Plan

**Status:** Local implementation is in progress. VM inventories, assignment audits, cached-shard checks, checkpoint-schema draft, objective-gradient probes, and all 10 FedProx mount probes have passed. Balanced FedProx client preflight passed for all five clients. The first launch stopped before training on a cached validation-manifest hash mismatch; after rebinding the shard descriptors to the mounted manifests, a second launch stopped before Nextflow because the workflow run ID exceeded the 64-character schema limit. No training round has committed and the locked test remains unopened. The run-ID fix is in the local source; VM reconnection is currently blocked by Brev API DNS resolution. Family boundaries remain unaudited as directed by the user.

## Implementation checkpoint status

| Checkpoint | Local status | Evidence needed to close |
|---|---|---|
| 1. Shared Flower-to-trainer contract | Shared code and actual-image FedAvg/FedProx objective probes pass. | Validate Flower runtime integration with the exact VM deployment. |
| 2. Assignments and evaluator-only test strata | Passed on VM: 10 ledgers and two evaluator-only files; exact membership, population quotas, and silo sizes verified. Family boundaries are explicitly unaudited per user instruction. | Freeze these private artifacts in the run lock before training. |
| 3. Silo views and container mounts | Contained Apptainer probe passed on VM; local code now creates client-safe manifests, cached-shard views, and exact mount contracts without raw-data paths. | Run the new cached-only manifest/staging flow on VM and verify each actual mount list against its frozen ledger. |
| 4. Interruption recovery | Stable attempt identity, per-step verified local checkpoints, update reuse, and server round restoration implemented. | Deliberately interrupt/resume on VM and confirm same attempt/cursor/checkpoint. |
| 5. Readiness gates | Checkpoint mapping (568 tensors), both objective-gradient probes, and actual-runtime isolation passed at smoke level; compatibility gate remains a draft. | Complete checkpoint/Flower compatibility evidence and the full training/inference gate. |
| 6. Two five-round FedProx runs | Preflight passed for balanced; launch has not reached training. | Run balanced mixed and imbalanced mixed, both FedProx + seed 17, with the locked test inaccessible; review capacity and artifacts. |
| 7. Central evaluation and remaining 18 cells | Not started. | Freeze both pilot checkpoints, evaluate both on the same locked test set, then proceed to the remaining 18 cells only after review. |

**Related design:** [`RUN1050_CONTAINERIZED_FEDAVG_FEDPROX_CRAFTING_SPEC.md`](RUN1050_CONTAINERIZED_FEDAVG_FEDPROX_CRAFTING_SPEC.md)

## Goal and fixed scope

Implement the run1050 comparison as a new profile alongside the existing 70-person and stage-35 pilots. Use two assignments (balanced mixed and imbalanced mixed), two client objectives (FedAvg and FedProx), five seeds, five rounds, and one local epoch per round. Use person-count-weighted FedAvg aggregation for both objectives.

The user has confirmed that the sample data is already on the VM. **Do not download, upload, or restage the raw WES/WGS files from another machine.** Missing local files are a preflight failure; the federated preparation/runner path must not invoke a downloader. Create filtered per-silo manifests and container mount specifications that point to the existing files. Never mount the common directory containing all samples into a client container. The 50 locked test records and test-strata hash remain in a server/evaluator-only configuration and mount.

The manifest arithmetic reported in the static review is 1,050 development records (1,000 train + 50 tune) and 50 additional disjoint test records, 1,100 assigned records total. Family, identity, target/callable-region, checkpoint, and VM permission audits remain execution gates.

Keep the existing source filenames `run600_old.tsv`, `run600_new.tsv`, `run600_trainval.tsv`, and `split_run600_1000.csv` unchanged. Only the new experiment, generated configs/artifacts, and these planning documents use the `run1050` name.

**Centralized-flow boundary:** do not edit, invoke for training, or write into `workflows/deepvariant_centralized/**`. Read the centralized configuration and checkpoint as read-only sources only. All code, config, mounts, work directories, checkpoints, and logs for this study stay under `workflows/deepvariant_federated/**` or the private federated run root on the VM.

## Implementation sequence

### Step 1 — Verify the VM-resident data and runtime without copying it

On the VM, run a read-only inventory against the existing `run600_old.tsv`, `run600_new.tsv`, `run600_trainval.tsv`, and `split_run600_1000.csv`. Confirm all referenced WES reads, indexes, WGS labels, target/callable files, reference files, initial checkpoint files, and any reusable example caches exist and are readable by the intended service accounts. Record per-file or inventory digests. If any requested file is missing, stop with its path and do not fetch it. Do not put VM paths or sample records into Git.

Resolve the default WES initialization from the same centralized profile setting, read-only: `workflows/deepvariant_centralized/nextflow.config` sets `params.ckpt_dir` to `${projectDir}/checkpoints/wes_pretrained`; `dv_wes_pipeline.nf` consumes `deepvariant.wes.ckpt.index`, `deepvariant.wes.ckpt.data-00000-of-00001`, and the matching `model.example_info.json`. Use that exact on-VM checkpoint and metadata with recorded SHA-256 digests. If the centralized run used an explicit `ckpt_dir` override, resolve and use the checkpoint actually selected by that run instead; do not substitute a separately downloaded copy, a converted engine, or a fine-tuned output. The federated workflow mounts this source read-only and writes only beneath its own run root.

Also record the container runtime available on the VM (Docker/Compose or Apptainer/Singularity), GPU/runtime compatibility, filesystem layout, and whether input and output roots support the needed read-only mounts and per-silo ownership. Reuse the installed runtime and existing pinned images where possible. Do not alter data or ACLs until this inventory is reviewed.

### Step 2 — Generate and freeze run1050 assignments and VM-local input views

Add the assignment and VM-view tools listed below. Assignment generation reads the already-resident canonical cohort rows. For each seed, rank sample IDs by a SHA-256 pseudorandom key within each train/tune-by-superpopulation stratum, then fill the balanced or imbalanced quotas in S1-to-S5 order. Use the same rank order for both assignment conditions, preserving the mixed population proportions exactly. Write 10 development ledgers (2 assignments × 5 seeds), each partitioning the same 1,000 training and 50 tune people. Record family status as `not_audited`; the user directed sample-level random assignment because no usable current family map was present. Also write one deterministic test-to-silo strata file per assignment. Those files are evaluator-only and are not part of any client ledger.

For each of the five client containers, generate a filtered train manifest and tune manifest containing only assigned IDs, population labels, split, site, assignment, seed, and the explicit `NOT_AUDITED` family status. The clients consume the pre-existing prepared TFRecords, so these manifests must not carry CRAM, truth, BED, test, or test-hash paths. Create silo-specific hard-link views of only the assigned train/tune shards and bind only those directories, the exact client manifests/site-local audit files, approved read-only model/reference/schema assets, and runtime code. Never mount the shared cache or a parent directory containing unassigned samples. The test records and their hashes remain evaluator-only.

Prefer direct read-only per-file or per-sample-directory binds to the VM-resident sources, which avoids raw-data copies. If the VM runtime cannot make those mounts safely, stop and choose an approved isolated view strategy. Hard links or reflinks within the VM are acceptable only when they produce silo-specific directories, are mounted read-only, and do not expose the shared source parent. Do not silently fall back to a full raw-data copy; measure and review capacity first.

### Step 3 — Add a separate run1050 configuration contract

Add `federation.run1050.yaml` for common, client-safe settings and a separate server/evaluator configuration for the locked test. Do not reuse or edit the active defaults for the 70-person or stage-35 runs. The run1050 role counts should represent 1,100 total people: `train=1000`, `validation=50` (the source cohort's tune role), and `server_eval_test=50`. Use client IDs `S1`–`S5`; these are labels for mixed client partitions, not population assignments.

The federation config selects one `client_objective_method` (`fedavg` or `fedprox`) and fixes `aggregation_method: person_count_weighted_fedavg`, `aggregation_weight_source: training_sample_count`, five rounds, one local epoch per round, five required clients, and `mu=0.01` only for FedProx. The private evaluator config contains the locked test manifest/hash and the precomputed test-strata file/hash. It is never mounted into client containers or passed in Flower config.

### Step 4 — Generalize the Flower server to both objectives and person weights

Update the existing FedProx-only strategy into a shared guarded strategy. Keep the current identity, tensor-schema, round-parent, finite-value, quorum, and checkpoint validation checks. Branch only the local-objective attestations:

- FedAvg: require the standard task objective and no proximal attestation.
- FedProx: require the active proximal-loss attestation, configured `mu`, immutable round-start checkpoint ID, and the exact proximal trainable-variable list.

Do not use Flower's default `fit_result.num_examples` weighting. Continue to preserve generated example counts for workload accounting, but take the aggregation weight from the distinct `training_sample_count` value checked against server-side expected counts for this assignment/seed. Aggregate by `n_i / sum(n_i)` for both objectives. Persist the literal aggregation label `person_count_weighted_fedavg`, the method label, expected/observed people counts, generated-example counts, and resulting weights in round records.

### Step 5 — Generalize client dispatch and remove hard-coded population IDs

Update the site/client path to accept a configured safe client ID such as `S1`, rather than the fixed population-only tuple. IDs must pass one shared validator and must also appear in the current server-provisioned allowlist; syntax validity alone never establishes identity.

The Flower client must dispatch by configured objective. Both paths use the shared pinned trainer/checkpoint/recovery hook and fixed round-start model; FedAvg applies the standard DeepVariant task loss, while FedProx adds the proximal term. Both paths compute distinct-person count from their validated local train manifest and generated-example count from the prepared examples. Return both fields separately. No client request, update, config, or metric includes test IDs, test path, test hash, or test-strata hash.

### Step 6 — Contain the whole client execution and verify mounts

Run the Flower client/controller and its Nextflow/DeepVariant subprocess within the same silo boundary, or pass only the exact same allowlisted mounts into a nested pinned training container. A host-side controller that can read all site roots must not be presented as isolated merely because the DeepVariant child process is containerized.

Each client gets read-only `/inputs` from its generated per-silo mount list, private writable `/run/site` storage, and its own read-only secrets. Clients have no shared writable volume and no peer route. The aggregator has no raw-data or test mounts; it receives authenticated update payloads and distributes the approved round checkpoint. The evaluator alone receives the locked test mount and writes only evaluator outputs. Use non-root IDs, read-only roots, dropped capabilities, `no-new-privileges`, resource limits, and no Docker socket/host namespace access.

Run synthetic boundary probes using the exact VM runtime and mount configs: own-input read succeeds; foreign-silo/test reads and own-input writes fail; own-output writes succeed; sibling output writes fail; path/symlink traversal fails; client-to-client and client-to-evaluator routes fail; registered client-to-server mTLS succeeds; unregistered identity fails. Preserve the effective mount table and probe evidence. A single VM container test does not isolate data from VM root/administrators.

### Step 7 — Run the balanced and imbalanced FedProx pilots

After the data, assignment, config, checkpoint, algorithm, and isolation gates pass, run **balanced mixed + FedProx + seed 17** and **imbalanced mixed + FedProx + seed 17**, each through all five rounds using VM-resident data. Use the same centralized WES initialization, round count, tune policy, and person-count-weighted FedAvg aggregation. Do not expose the locked test mount/hash to clients. These are two planned cells of the 20-run design; interruptions and recovery attempts stay attached to their cell and are not new statistical replicates.

Record local round duration by silo, CPU/GPU and memory peaks, scratch growth, checkpoint/update sizes, transfer volume, errors/recovery events, and artifact completeness for both runs. After both final checkpoints are frozen, evaluate them centrally on the same locked test set and compare the results. Proceed to the other 18 cells only after the paired-run artifacts and capacity review pass.

### Recovery rule — resume the same run, do not restart from round zero

Each run/seed/assignment/method and each client-round has a stable run ID, attempt ID, request/config/input hashes, persistent Nextflow `workDir`/cache, logs, and checkpoint locations. On preemption, transient VM/container failure, or interrupted validation, retain that attempt and resume it only after verifying those identities and hashes. Use the existing Nextflow runner's `-resume` support with the same `workDir`; do not delete the work directory or create a fresh experiment root as a recovery shortcut.

The federated DeepVariant training hook must write atomic, resumable local checkpoints containing model tensors, optimizer slots, EMA state, RNG/data-order state, epoch/batch cursor, and the immutable round-start checkpoint ID (plus FedProx `mu` and proximal-variable set when applicable). On recovery, continue from the last verified local checkpoint. The server reconstructs its current round/checkpoint cursor from committed immutable global bundles and round records. If a client update was already validated and durably recorded, reuse it rather than rerunning that client. If a candidate exists but a validation/evaluation command was interrupted, rerun that check against the same candidate before training anything again.

Add an explicit resume command/flag that validates run ID, method, assignment, seed, input/manifest digests, config hash, image digest, current round, round-start checkpoint, and checkpoint checksum before continuing. A mismatch is a hard stop. Keep a transient status such as `interrupted`/`recoverable_failure` nonterminal; reserve terminal `failed` for unrecoverable contract/data errors. Never silently reset to the initial checkpoint. If a correction changes training semantics or immutable inputs, preserve the old attempt, make a linked recovery record from the last verified checkpoint only when compatible, and report that change; otherwise stop and request a revised run lock.

### Step 8 — Run the remaining cells, then evaluate once

Run the other 19 planned cells with shared assignment ledgers across FedAvg/FedProx for each assignment/seed pair. Keep the same initial model, model schema, data exposure, tune policy, and round count. Freeze all final checkpoints before the evaluator receives the test inputs. Then run every final model against the same 50-person locked test set and report full-test and per-population comparisons as primary. Treat test-to-silo summaries as descriptive within-assignment values only.

## File-by-file change map

### New run1050 cohort/configuration files

| File to add | Directory | Function |
|---|---|---|
| `build_run1050_roster.py` | `workflows/deepvariant_federated/scripts/` | Reconcile the four VM-resident old/new/trainval/test roster sources, prove the 1,050 + 50 arithmetic and per-population role counts, and write a private canonical roster plus digest audit without modifying centralized inputs. |
| `build_run1050_site_manifests.py` | `workflows/deepvariant_federated/scripts/` | Filter the frozen 1,100-row roster through one development assignment ledger into client-safe train/tune manifest pairs and site-local assignment/family-status audits; the test rows are validated then excluded, with no raw data or test paths emitted. |
| `stage_run1050_cached_shards.py` | `workflows/deepvariant_federated/scripts/` | Hard-link only each silo's assigned train/tune TFRecord shards from the verified VM cache into silo-specific views; record shard digests and do not regenerate or download examples. |
| `validate_run1050_cached_manifest.py` | `workflows/deepvariant_federated/scripts/` | Validate one client's manifest against its site-local assignment audit, exact mixed-design population quotas, run lock, and unaudited-family disclosure without opening raw labels or test inputs. |
| `probe_run1050_mounts.py` | `workflows/deepvariant_federated/scripts/` | Run the exact S1–S5 Apptainer mount contract on the VM and verify read-only inputs, private writable output, and hidden foreign/cache/evaluator paths. |
| `federation.run1050.yaml` | `workflows/deepvariant_federated/config/` | Client-safe 1,100-role config; 1,000 train, 50 validation/tune, 50 locked test count; two assignments, method, five seeds/rounds, sample-count aggregation, expected per-client people counts. No test path/hash. |
| `site_controller.run1050.example.yaml` | `workflows/deepvariant_federated/config/` | Per-site template with one `S1`–`S5` identity, its filtered train/tune manifests, VM input root/mount list, runtime, private output root, and server endpoint. No other-site or test path/hash. |
| `server_config.run1050.example.json` | `workflows/deepvariant_federated/config/` | Server-only initial checkpoint, trusted proxy/client map, per-run expected sample counts, tensor schema, model roots, and checkpoint validator. No raw client roots or evaluator test mount. |
| `evaluation_runtime.run1050.example.yaml` | `workflows/deepvariant_federated/config/` | Evaluator-only test manifest/hash, deterministic test-strata path/hash, reference, scoring settings, output location. Never mounted into clients. |
| `container.run1050.example.yaml` | `workflows/deepvariant_federated/config/` | Runtime-neutral policy for five client containers, server, evaluator, exact mounts, identities, network access, GPU, resource limits, and immutable image digests. |
| `run1050_assignment.schema.json` | `workflows/deepvariant_federated/schemas/` | Schema for development assignment ledgers and server-only test-strata ledger; enforce split/ID fields and prevent test fields in client ledger schema. |
| `run1050/README.md` | `workflows/deepvariant_federated/manifests/` | Document VM input assumptions, local manifest formats, generated/private outputs, and explicit no-download/no-Git-data policy. |

### New VM data and assignment tools

| File to add | Directory | Function |
|---|---|---|
| `build_run1050_assignments.py` | `workflows/deepvariant_federated/scripts/` | Generate seeded pseudorandom balanced/imbalanced allocations within each population-by-split stratum; enforce exact quotas and shared ordering across conditions; mark family status `not_audited`; write per-silo counts, population mix, and ledger digests. |
| `build_run1050_test_strata.py` | `workflows/deepvariant_federated/scripts/` | Apply the frozen SHA-256 rule independently within each test superpopulation and its assignment-specific silo quotas; write evaluator-only outputs, never client manifests. |
| `validate_run1050_assignments.py` | `workflows/deepvariant_federated/scripts/` | `validate_development_ledgers()` and `validate_test_strata()`: check 1,000/50 development totals, exact quotas, uniqueness, exact input set, deterministic regeneration, explicit unaudited-family status, and test separation. |
| `create_run1050_vm_mounts.py` | `workflows/deepvariant_federated/scripts/` | Validate a silo's assigned manifest and staged shard view, then produce exact read-only mounts for those shards/manifests/audits plus explicitly approved shared assets; reject raw-path columns in cached-shards-only mode. |
| `run_run1050_pilot.py` | `workflows/deepvariant_federated/scripts/` | `run_pilot()` / `main()`: launch balanced-mixed and imbalanced-mixed FedProx/seed-17 runs for five rounds, prohibit evaluator mounts during training, collect resource/artifact evidence, and mark each planned matrix cell complete or failed. |
| `resume_run1050.py` | `workflows/deepvariant_federated/scripts/` | `resume_run()` / `main()`: validate existing run/attempt fingerprints and resume an interrupted client round, server round, or validation/evaluation check without resetting to the initial checkpoint. |

Use `scripts/validate_run1050_cached_manifest.py` for the client cache-reuse path; retain `scripts/validate_manifest.py:validate_manifest()` for workflows that prepare examples from CRAMs. Reuse `scripts/validate_global_checkpoint.py` and `scripts/run_server_evaluation.py` after their configuration is split so only the evaluator gets its private test lock.

### Existing Flower and workflow files to modify

| Existing file | Functions/areas to change | Purpose |
|---|---|---|
| `flower_app/src/federated_variant_calling/schemas.py` | `SILO_IDS`, `_validate_id()`, `WorkflowRequest` validation | Replace the fixed population tuple requirement with safe syntax plus a caller-supplied trusted client allowlist; retain strict path checks. |
| `flower_app/src/federated_variant_calling/deepvariant_federated/config.py` | `EXPECTED_KEYS`, `COHORT_DESIGNS`, `validate_federated_config()`, `canonical_config_hash()` | Add the 1,100 total / 1000-50-50 run1050 role design, methods `fedavg`/`fedprox`, named aggregation, configurable client IDs/counts, conditional `mu` and FedProx gate. Separate server-only evaluation paths from client-safe config. |
| `flower_app/src/federated_variant_calling/deepvariant_federated/rounds.py` | `create_attempt()`, new `load_or_resume_attempt()` | Validate `S1`–`S5` against configured IDs; add assignment/method/count and development-manifest hashes to requests; resume the same nonterminal attempt only when request/config/input fingerprints match. Keep `interrupted` and `recoverable_failure` nonterminal; never include test hashes or strata in client requests. |
| `flower_app/src/federated_variant_calling/deepvariant_federated/strategy.py` | `build_fedprox_strategy()`, fit config builder, `aggregate_fit()` | Generalize to FedAvg/FedProx; validate objective-specific attestations; use server-approved `training_sample_count` weights in a custom aggregator; persist `person_count_weighted_fedavg`. |
| `flower_app/src/federated_variant_calling/deepvariant_federated/client.py` | `run_deepvariant_fedprox_client()` and response metrics | Generalize method dispatch; validate configured client ID; compute distinct train-person count; preserve generated-example count separately; resume local work from the latest verified checkpoint; omit all test identifiers/hashes from client artifacts. |
| `flower_app/src/federated_variant_calling/deepvariant_federated/flower_client.py` | client class and `start_deepvariant_fedprox_client()` | Rename/generalize the NumPyClient wrapper and startup path for either objective without changing the trusted proxy-to-client identity binding. |
| `flower_app/src/federated_variant_calling/deepvariant_federated/server.py` | `run()`, `_build_callbacks()`, new `restore_server_round_state()` | Load client-safe federation config and separate evaluator lock; choose strategy by objective; restore the current round from immutable global bundles/round records; store method/aggregation/count provenance; pass only evaluator config to final evaluation. |
| `flower_app/src/federated_variant_calling/runners/nextflow.py` and `runners/slurm.py` | command builder/runner `run()` functions | Keep stable work paths, validate resume fingerprints, invoke Nextflow `-resume`, and reconnect/resubmit without deleting cache or outputs. |
| `workflows/deepvariant_federated/scripts/patch_deepvariant_fedprox.py` | patch generation/validation helpers | Extend the federated-only training hook to atomically save/restore model, optimizer, EMA, RNG/data-order state, epoch/step cursor, round-start checkpoint, and FedProx center/`mu` where applicable. Resume at the next uncommitted batch/epoch step; a Nextflow cache hit alone is not a mid-task training resume. Do not patch or import modified files into the centralized workflow. |
| `workflows/deepvariant_federated/dv_federated_pipeline.nf` | `PrepareTrainingDatasets`, `DeepVariantFedProxTrain`, `action == 'train'` dispatch | Add shared local-train method selection; validate cached-only RUN1050 manifests and reuse the assigned local TFRecords without reading or regenerating raw examples; run FedAvg or FedProx in the silo boundary and resume from the same attempt/checkpoint. |
| `workflows/deepvariant_federated/scripts/validate_manifest.py` | `normalize_site()`, `validate_manifest()` | Accept configured `S1`–`S5` identities and run1050 split/count rules while retaining path/reference/target checks and honoring the explicitly waived, unaudited family policy without claiming family safety. |
| `workflows/deepvariant_federated/scripts/run_server_evaluation.py` | `main()` and test-strata/report handling | Read test paths/hashes from the evaluator-only run lock; report full-test/per-population primary results and label silo strata descriptive. |
| `workflows/deepvariant_federated/schemas/round_result.schema.json` | round config and metrics properties | Require client objective, aggregation label, person counts, generated-example counts, and weights; disallow locked-test fields in client/round messages. |
| `workflows/deepvariant_federated/flower_app/README.md` and `workflows/deepvariant_federated/README.md` | protocol/status sections | Document run1050 as separate from synthetic, stage-35, and 70-person profiles; include VM-resident data/no-download notes and readiness gates. |
| `workflows/deepvariant_federated/.gitignore` | run1050 runtime paths | Ignore private run1050 manifests, mount specs, root maps, certificates, caches, outputs, and scratch paths. |

### Tests to add or extend

Add focused tests under `workflows/deepvariant_federated/flower_app/tests/`:

- `test_person_count_aggregation.py`: balanced and imbalanced weights; generated-example counts deliberately disagree with person counts; reject missing, forged, or unexpected counts; both methods use the same weights.
- `test_federation_methods.py`: FedAvg works without proximal attestation; FedProx rejects missing/wrong `mu`, round-start ID, or proximal-variable list; both preserve fail-round quorum.
- `test_configurable_client_ids.py`: allow configured `S1`–`S5`, reject malformed/duplicate/unregistered identities, and preserve proxy allowlist binding.
- `test_run1050_assignments.py`: seeded pseudorandom balanced/imbalanced allocations, shared rank order across paired conditions, exact population/client counts, unaudited-family disclosure, and exact 1,050 development membership.
- `test_run1050_test_strata.py`: deterministic seed-independent test map, required per-population quotas, and absence of test IDs/hashes from client records.
- `test_run1050_vm_mounts.py`: only assigned sample files mount into each silo; common parent and test roots are never mounted; RO/RW modes and symlink escape rejection.
- `test_run1050_pilot_contract.py`: both assignment pilots use FedProx/seed 17 and five rounds, exclude evaluator mounts during training, and occupy two planned matrix cells.
- `test_run1050_resume.py`: resumes the same run from local/global checkpoints and persistent Nextflow work; reuses committed updates/candidates; rejects fingerprint mismatch; never resets a recoverable run to the initial checkpoint.

Extend `test_workflow_contracts.py`, `test_silo_isolation.py`, and `test_end_to_end.py` where the shared request and runner contracts change. Existing `test_aggregation.py` and synthetic Flower FedAvg tests are not evidence for the DeepVariant path; keep them separate.

## Completion gates and run order

1. VM inventory confirms all source files and the centralized default WES checkpoint are already present/readable; no data-download step exists and the federated initialization hashes match the centralized source.
2. Assignment and filtered-manifest checks pass for all seeds; test strata are deterministic and evaluator-only.
3. FedAvg/FedProx strategy, person-count aggregator, and configurable IDs pass unit tests.
4. Checkpoint schema and both objective paths pass the pinned-image round-trip/restore/inference gates.
5. Container probes show per-silo access isolation on the actual VM runtime; document the host-admin limit.
6. Run balanced-mixed and imbalanced-mixed FedProx/seed-17 for five rounds without exposing test data; deliberately interrupt and resume the same runs to verify restoration of optimizer/RNG/cursor state, server round state, committed updates, and Nextflow work cache; review runtime, storage, failures, and artifacts. Freeze both final checkpoints, then expose the already-resident locked test data only to the evaluator and compare both models centrally.
7. Run the remaining 18 cells only after the two-run comparison and capacity review pass.

No implementation step may modify, invoke for training, or write to any path under `workflows/deepvariant_centralized/**`; read it only for source manifests and the initial checkpoint. Do not modify or overwrite the existing 70-person/stage-35 manifests or default configs. Keep this run's VM paths, sample manifests, test hash, test strata, and generated output private and outside Git.

Before accepting the implementation, inspect the changed-path list and confirm it contains no `workflows/deepvariant_centralized/**` path. Do not copy or download sample data or the initialization checkpoint; absent VM-local inputs are a stop condition.
