# Crafting Spec: 1KGP WES Centralized vs Federated DeepVariant

## Status and scope

This spec replaces the earlier 1KGP cohort allocation and training-arm design
that used an 80/20 development/test split followed by central pretraining and
federated fine-tuning. Retain the existing requirements for isolated storage,
checkpoint validation, genuine client-side FedProx, Flower identity checks,
weighted aggregation, and server-side evaluation unless this spec changes
them explicitly.

This is a target implementation brief, not evidence that the cohort, WES
checkpoint, FedProx hook, or Cannon execution has been validated. Public 1KGP
sample/population lists and centralized manifests are now present under
`workflows/deepvariant_centralized/src/wes/`, but they do not yet implement the
70-person split defined here. Do not label the workflow ready until its data
and runtime gates pass.

## 1. Assessment of the proposed design

The comparison is valid in principle if both arms begin from the same official
DeepVariant 1.10.0 WES checkpoint and use the same 30 training individuals,
the same 20 validation individuals, the same 20 locked test individuals, the
same WES reads, reference, target/callable intervals, caller settings, and
test-time metric pipeline.

There is one role ambiguity to resolve in the implementation: the federated
server can be aggregation-only, but the centralized comparator must still be
fine-tuned somewhere. Treat these as two separate experiment arms:

1. **Centralized comparator:** a separate central Nextflow training job
   fine-tunes the official WES checkpoint on the 30 training samples and uses
   the 20 validation samples for training control/model selection.
2. **Federated arm:** the Flower server initializes from the same official WES
   checkpoint and performs round coordination, schema/provenance validation of
   updates, weighted aggregation, checkpoint commits, and coordination of
   client-side validation and final testing. Five site-local clients train on
   their assigned portions of the same 30 training
   samples and validate on their assigned portions of the same 20 validation
   samples.
3. **Locked test:** the 20 held-out samples remain centrally controlled and
   are evaluated only after the predeclared final federated round. Use that
   same test cohort to evaluate both trained models. Optionally evaluate the
   untouched WES checkpoint as a third reference model.

The stated 70-sample split is small. With a perfectly balanced split, each
superpopulation silo would receive 6 training and 4 validation individuals;
this is a useful target, not a promise. Related families must remain together,
so exact counts and perfectly balanced silos may not both be feasible. The
assignment tool must fail with diagnostics if the requested counts cannot be
met under the family constraint; do not silently move relatives across roles
or adjust counts after viewing test results.

The expected result (“near-perfect and similar”) is a hypothesis, not a sound
acceptance criterion. Twenty test individuals provide limited precision,
especially for per-population and INDEL metrics. Report per-sample and
per-superpopulation results and uncertainty. Compare models with paired,
sample-level resampling or another predeclared method; do not treat individual
variants as independent replicates.

There is a specific scientific warning in the repository's prior WES pilot:
the 1KGP labels missed GIAB variants in the one overlapping HG001 sample, and
the report describes reduced recall after fine-tuning, especially for indels.
That audit is limited to one sample and does not establish the label error rate
for this 70-person cohort, but it makes a near-perfect result against the same
1KGP labels especially uninformative about biological accuracy. Include the
untouched stock model and an independent truth benchmark where possible, and
report label-source limitations prominently.

The matched 1KGP WGS calls are a **concordance comparator**, not independent
GIAB truth. Describe the endpoint as WES-to-WGS genotype concordance. If the
claim is accuracy against truth, add a separate appropriate truth benchmark
and do not conflate it with this 20-person 1KGP test.

“All chromosomes” must mean all supported contigs in the validated intersection
of the 1KGP WES targets, WES reads, matched WGS label callsets, and GRCh38
reference. Exome data do not provide genome-wide coverage. At minimum, remove
the current chr1–19 restriction and include every supported autosome; specify
whether X/Y are included per sample. Do not assume a label VCF or target BED
covers a chromosome just because it is present in the reference. Keep target
and callable/confident-region restrictions in training, validation, and test
manifests.

Use a fixed two-round pilot if retaining the current pilot setting. For a clean
comparison, run the locked test once on the final federated checkpoint and
once on the centralized comparator after both are frozen. Do not inspect test
metrics after round one to select the final round or tune FedProx parameters.

## 2. Experimental protocol

### Cohort roles

First construct the candidate frame, then verify WES/WGS sample matching,
family/relatedness, capture-kit metadata, and usable target/callable intervals.
Only after those audits pass, select and freeze a versioned inventory of
exactly 70 eligible, uniquely identified people. The checked-in 2,546-person
population list is a sampling frame, not proof that 70 people have usable,
matched data.

| Role | Count | Use |
|---|---:|---|
| `train` | 30 | Centralized optimizer data; also partitioned among five clients |
| `validation` | 20 | Centralized validation; also partitioned among five clients |
| `server_eval_test` | 20 | Locked central evaluation only after model freeze |

Split by individual/family before generating any role-specific file inventory.
No individual or close-relatedness component may cross train, validation, or
test. Resolve the known HG001/NA12878 overlap and its relatedness component
before selecting the 70: if that entire component can be assigned to the
20-person central test set without violating eligibility or family separation,
reserve it there; otherwise exclude the component from the candidate frame and
select documented replacements before freezing the cohort. Never place HG001
or a known close relative in a client silo. Keep the exact same 30 training
individuals in the centralized and federated arms. The server test samples
must not appear in any client manifest, controller request, Flower message,
training command, local validation input, or client-visible path.

The role inventory and assignment must be frozen before training or any test
evaluation. If family constraints make the exact 30/20/20 counts infeasible,
stop and revise the protocol before training; do not move relatives across
roles or choose replacements after observing model or test performance.

Assign the 30 training and 20 validation samples to AFR, AMR, EAS, EUR, and SAS
using superpopulation as the primary siloing signal. Keep each validation
sample in the corresponding population silo and do not use validation samples
for optimizer updates. Prefer a balanced allocation where family structure
allows it, and publish achieved per-site counts and population composition.
Do not duplicate a sample across silos to fill counts.

### Model and optimization arms

Both trained arms use the official DeepVariant 1.10.0 WES checkpoint as the
round-zero/centralized initialization. The WES `model.example_info.json`,
`dv_config.py`, image digest, checkpoint shards, and reference are part of the
same versioned model contract. Include the resolved DeepVariant inference
model type and all model-specific calling/example-generation flags in that
contract; verify they match the WES seed and are used consistently for every
arm. The central server does not pretrain a seed for the federated arm.

Use the latest centralized WES cohort profile (`-profile wes_cohort`) as the
initial source for training settings: the `exome` config,
`freeze_through=mixed10`, learning rate `0.0001`, batch size `1024`, and the
pinned training image. That profile sets `num_epochs=2`; the global default is
20. For a two-round federated pilot, use one local epoch per round as the
initial matched-exposure setting, then verify actual optimizer steps and
eligible example counts. The federated config currently says 10 local epochs,
so it must be changed before use. Resolve the remaining optimizer, EMA,
step-count, and checkpoint-selection settings from the actual checked-in WES
process and record them in the experiment config. Both arms must use the same
trainable variable set and compatible training settings. A frozen variable is
excluded from the FedProx penalty and must remain bitwise unchanged in every
client update; it stays in the shared model bundle and therefore passes through
the weighted aggregation unchanged.

For the federated arm, each client starts every round from the immutable
round-start global bundle and applies the FedProx local objective:

```text
local task loss + (mu / 2) * sum((w - w_round_start)^2)
```

Keep `w_round_start` fixed for all local optimizer steps in that round. Log
`mu`, optimizer, learning rate, local epochs/steps, eligible example count,
and the exact aggregated variable schema. The Flower server accepts only
complete, compatible updates from the configured five sites and commits the
example-count-weighted mean atomically. Use a fail-round quorum for the initial
pilot; one missing or invalid client means no global update for that round.

Match optimization exposure when comparing with the centralized baseline. For
example, if clients run one local epoch in each of two rounds, define the
central baseline schedule to provide the same total number of optimizer
examples/steps over the same 30 samples. Do not equate “two rounds” with a
matched training budget without checking actual steps. Freeze the training
schedule before opening the test set.

Use validation under the same model-selection rule in both arms. Client-local
validation must not choose a different “best local” checkpoint per silo before
aggregation. If validation is used for checkpoint selection or round
monitoring, after each eligible aggregation the server must dispatch the
committed global checkpoint for evaluation on each client's own validation
partition. Each client returns only approved sufficient statistics (for
example, per-class TP/FP/FN counts by variant class and filter), not reads,
labels, or per-example predictions. The server validates and pools counts,
then derives the predeclared metric. Returning the local training run's
`validation_loss` is not equivalent: it evaluates a local model, may not be
comparable across sites, and is not a pooled evaluation of the committed global
checkpoint. Evaluate the centralized model on the same 20 validation people at
matched checkpoints using the same metric and tie rule. The initial pilot may
instead use a fixed final checkpoint in both arms; then validation is
monitoring only and cannot trigger early stopping, round selection, or
checkpoint selection in either arm.

### Evaluation

At minimum, evaluate the centralized fine-tuned model and final federated
global model on the same 20 server-held-out samples. The untouched WES seed
may be included as a baseline. Use each person's WES CRAM/BAM for inference
and that same person's matched WGS genotype callset as the concordance
comparator. Run inference from the validated checkpoint bundles; do not use
precomputed VCFs as substitutes for model evaluation.

The locked test manifest and its data paths must be absent from every client
manifest, client allowlist, Flower request/configuration, and client-side
Nextflow parameter set. Only the central evaluation controller may receive
test access, and only after the federated round schedule and both trained model
bundles are frozen. That controller evaluates the centralized and federated
models (and optionally the untouched seed) on the identical test cohort; test
results must not feed back into training, FedProx tuning, round selection, or
model selection.

Use identical caller version/settings, reference, sample-specific target and
callable/confident intervals, and hap.py/vcfeval settings across models. A
per-sample calling/evaluation flow is preferred for this pilot; if joint
genotyping is required, apply the same joint-genotyping procedure to every
model arm and retain model-specific provenance. Record PASS SNP/INDEL
precision, recall, F1, and counts per sample; preserve ALL metrics as
secondary. Report per-sample values and a defined pooled summary, not naïve
averages of per-sample precision/recall/F1.

## 3. Data and manifest contract

The staged cohort inventory must include, at minimum:

- Stable sample and individual IDs, family ID, parent IDs where available,
  population, superpopulation, and audited relatedness edges.
- WES CRAM/BAM and index paths, file checksums, sequencing/source identifiers,
  reference build, and sample identity/QC evidence.
- Matched WGS label VCF and index, source release, sample genotype, checksums,
  and callable/confident regions.
- Per-sample capture kit/library metadata and target BED; target BED checksum
  and coordinate convention.
- Supported contigs and interval rows intersected with the sample's WES
  target, WGS callable/confident regions, and reference contigs.
- Explicit split and site assignment. Allowed split names are `train`,
  `validation`, and `server_eval_test` only for this protocol. Reject
  `server_eval_validation` unless a separately versioned protocol adds a
  distinct server-only validation cohort and defines its isolation rules.

Build the role assignment table from the 70-person list and audited family
graph. Then materialize independent manifests: one pooled central train and
validation manifest, five client train manifests, five client validation
manifests, and one central locked test manifest. The pooled central train and
validation manifests contain the same individuals as the union of the five
client role manifests. Enforce exact sample-set equality across the two arms
and strict family/sample disjointness between roles.

Manifest validation must reject duplicate sample/region/split rows, missing
indexes, checksum mismatches, unsupported reference contigs, intervals outside
capture/callable regions, inconsistent build/kit metadata, held-out samples in
client inputs, and a site's rows assigned to another site. Test paths must be
unavailable to client controllers, not merely omitted by convention.

### Central baseline input area and client isolation

The centralized comparator needs the complete 30-person training and
20-person validation cohort. Stage a separate, read-only central baseline
snapshot; do not point its manifests at the five client input directories.
Use distinct roots, for example:

```text
<authorized-storage>/central_baseline/inputs/  # pooled 30 train + 20 validation only
  manifests/centralized_train.csv
  manifests/centralized_validation.csv
  reads/                                      # WES CRAM/CRAI copies or approved central mounts
  labels/                                     # matched WGS VCF/index copies or approved mounts
  targets/                                    # per-sample capture and callable/confident BEDs
  reference/                                  # GRCh38 FASTA/FAI/SDF as required
  checkpoints/wes_pretrained/                 # validated WES seed and example_info
  training_config/                            # pinned dv_config.py
  audits/                                     # full central assignment/family audit
<authorized-storage>/sites/AFR/inputs/        # AFR train/validation only
<authorized-storage>/sites/AMR/inputs/        # AMR train/validation only
<authorized-storage>/sites/EAS/inputs/        # EAS train/validation only
<authorized-storage>/sites/EUR/inputs/        # EUR train/validation only
<authorized-storage>/sites/SAS/inputs/        # SAS train/validation only
<authorized-storage>/server_eval/inputs/      # locked test, unavailable until final evaluation
```

The central manifests must point only to files under the central baseline
input root and contain exactly the pooled training and validation roles. Stage
copies or authorized read-only mounts of those 50 individuals there. Client
manifests must instead point to copies/mounts under that client's own input
root. Do not reuse one path-bearing inventory for both kinds of manifest unless
the builder remaps every file path to the appropriate central or site snapshot.
Keep the locked test in a separate server-evaluation root; do not include its
manifest or data paths in the central training controller configuration.

Disjoint path allowlists are necessary but do not enforce operating-system
permissions. The shared storage-root map lists the central baseline, all five
client roots, and the distinct server-evaluation root. Each client startup
checks every foreign root in the map, including the locked-test root, and fails
if that root is traversable under its execution identity. Provision the
locked-test directory and its final ACL before starting clients, but leave its
data unstaged until both trained models are frozen. Under every actual Cannon
client identity, record a denial probe for each foreign root: the other four
site roots, `CENTRAL_BASELINE`, and `SERVER_EVAL`. Record the identity,
job/container context, outcome, and denial mechanism (ACL or mount isolation).
A missing path alone does not demonstrate an ACL denial; a path hidden by a
contained mount requires a recorded mount rule. These checks remain
preflights; ACLs or a contained client controller enforce the boundary.
Each client attempt's `request.json` records the root-map checksum, effective
UID, host, timestamp, and per-root check result. A `not_visible` result for
another root is not evidence of ACL denial. Failed storage preflights create a
preflight-only attempt with the report in `request.json`, `status.json`, and
`metrics.json`, then return no update. Store the Cannon denial evidence in the
experiment-private `audits/access_control/<SITE>.json` and keep deployment
paths out of tracked files.
Provision separate filesystem ACLs/identities or run the entire
Flower client controller inside a contained client environment that exposes
only its own input root plus the approved shared model bundle and runtime. A
container around only the DeepVariant command is insufficient if the host-side
client controller can still read every site's files. The central baseline job
may read the pooled central snapshot but must not write into client roots.
Verify these access rules under the actual Cannon job/container identity
before the pilot; fail closed if any client can read another site's or the
central baseline's private inputs. The central controller's storage-root
preflight checks that configured roots do not overlap, and client startup
checks foreign root traversal under its execution identity. These checks are
not a substitute for ACL or mount enforcement.

## 4. Required repository changes

### Config and examples

- Replace the old 80/20 → 60/40 cohort fields in
  `workflows/deepvariant_federated/config/federation.yaml` with explicit
  counts `train=30`, `validation=20`, `test=20`, the full supported contig
  list, five sites, two rounds, `mu`, and the declared validation/test policy.
- Pin the initialization role as `official_deepvariant_1.10.0_wes`; keep
  checkpoint gate status blocked until WES-specific restore, schema, EMA, and
  inference evidence is recorded.
- Change `sites.example.yaml`, `site_controller.example.yaml`,
  `central_controller.example.yaml`, `server_config.example.json`, checkpoint
  validation examples, and evaluation examples from WGS checkpoint paths to
  WES checkpoint paths. Keep private Cannon paths out of tracked examples.
- Configure the central baseline input allowlist to the dedicated
  `central_baseline/inputs` snapshot and omit the locked test manifest from the
  baseline controller config. Supply a private five-site input-root map to the
  central preflight; reject equal, nested, or symlink-resolved overlapping
  central/client and client/client roots. Keep the root map private if it
  contains deployment paths.
- Make the centralized controller example a distinct baseline action on
  `centralized_train.csv` and `centralized_validation.csv`. Remove central
  pretraining as the federated seed path; the server receives the validated
  official WES checkpoint bundle directly.

### Assignment, manifests, and validation

- Replace the current family-aware 80/20 development/test and central/federated
  allocation logic in `build_1kgp_cohort_assignments.py` with the explicit
  30/20/20 role design and population-enriched site assignment.
- Update `build_1kgp_manifests.py`, `validate_manifest.py`, schemas, and config
  validation so supported contigs are data/config driven instead of hardcoded
  to chr1–19. Retain each sample's target/callable restriction. Extend
  inventory/staging inputs so the builder emits separate central-baseline and
  per-site path sets: the central manifests point into the central 50-sample
  snapshot, and each client manifest points only into that site's snapshot.
  The current single-path inventory builder does not yet make these independent
  copies or rewrite paths between manifests.
- Emit diagnostics showing exact role counts, counts by site/superpopulation,
  relatedness components, excluded IDs, hashes, and evidence that the locked
  test is absent from all client artifacts.
- Update `environment_setup.sh` so its 1KGP label staging can supply the full
  declared contig set; the current download loop deliberately skips chr20.
  The setup should verify the WES checkpoint index, all data shard(s), and
  WES `model.example_info.json`, and record checksums. Do not accept an index
  file alone as proof that the checkpoint is usable.

### Centralized and federated workflows

- Centralized comparator: run the existing WES fine-tuning path in an isolated
  baseline output/work root, initialized from the WES checkpoint and supplied
  the pooled 30/20 manifests from the authorized central baseline input area.
  Keep those inputs separate from all five site input areas and from the locked
  test area. Do not write into the existing centralized baseline results or
  mutable work directory.
- Federated path: preserve Flower and the separate federated Nextflow path.
  Each client launches site/round/attempt-scoped training and local validation
  with only its train/validation manifests, the round-start bundle, and its
  allowlisted paths. Reuse the centralized WES runtime/config values, not its
  shared output paths or fixed initial-checkpoint assumptions.
- The server starts from the official WES bundle, aggregates valid updates,
  and runs the locked evaluation only at the declared final milestone. Store
  per-round server validation separately if used; never expose the test
  manifest to Flower clients.
- Keep the stock seed, centralized fine-tuned output, federated checkpoints,
  and evaluation artifacts under separate immutable model/run IDs.

## 5. Evidence gates and acceptance criteria

Do not start the 70-sample pilot until all of the following pass:

1. **Cohort gate:** all 70 identities and WES/WGS matches are verified; family
   and relatedness graph is audited; exact 30/20/20 assignment and five site
   manifests pass checks; all target/callable intervals are valid on declared
   contigs; test leakage is zero. Central baseline manifests resolve to a
   separate central read-only snapshot containing only train/validation; each
   client can read its own site snapshot and cannot read another site, the
   central snapshot, or locked-test data under the actual Cannon execution
   identity/container.
2. **WES checkpoint gate:** official 1.10.0 WES checkpoint, its complete shard
   set, `model.example_info.json`, `dv_config.py`, and container digest are
   hashed; restore, bundle round-trip, and inference smoke test pass on Cannon.
3. **FedProx gate:** the pinned DeepVariant training path includes the fixed
   round-start proximal penalty over exactly the federated variables; the
   `mu=0` result matches ordinary local optimization; nonzero `mu` is observed
   in a training-step probe. Only then may the run be called FedProx.
4. **Pilot lifecycle gate:** one client update and one Flower round complete;
   schema, weighted aggregation, quorum, immutable retry, and client identity
   checks pass. Confirm all five sites can access only their own files.
5. **Evaluation gate:** stock/centralized/federated checkpoint inference and
   hap.py outputs are nonempty for the same 20 samples and intervals, with
   model IDs, checksums, reference, targets, caller settings, and WGS
   comparator provenance recorded.
6. **Comparison gate:** report paired per-sample metrics, population strata,
   confidence intervals, and the actual model deltas. Do not claim “near
   perfect” or equivalence unless a predeclared threshold and uncertainty
   analysis support that conclusion.

## 6. Latest committed WES workflow and cohort inputs

The checkout already contains Adriana's commits `e78d0ff` (`update
finetuning`) and `963396c99cd6836051305bedaf0b3a723222abff` (`update
manifests`); the latter is current `main`/`origin/main`. No merge or cherry-pick
is needed. Use the updated `dv_wes_pipeline.nf` and `wes_cohort` profile as the
centralized WES baseline reference. The changes add an exome-wide path over
autosomes 1–22, a configurable output root and epoch count, and a small-cohort
profile. This centralized workflow is not a substitute for a site-isolated
Flower client or round-specific checkpoint input.

The latest committed files under `workflows/deepvariant_centralized/src/wes/`
currently describe two cohorts:

| Files | Current rows/roles | Fit to this protocol |
|---|---|---|
| `train_manifest_stage.csv` + `manifest_stage_test.csv` | 20 train + 5 tune + 5 test; 4/1/1 per superpopulation | A 30-person staged cohort, not the required 30/20/20 split |
| `train_manifest_cohort.csv` + `manifest_cohort_test.csv` | 2,292 train + 128 tune + 126 test | A 2,546-person cohort with roughly 90/5/5 roles, not the required 70-person split |
| `1kg_trainable_pops.tsv` | 2,546 IDs with population and superpopulation | Candidate metadata only; no family/relatedness, read paths, WGS label paths, or capture metadata |

The manifest row counts and population breakdown were inspected from the
checked-in files. The stage manifests are disjoint by sample and match the
population list, but they do not include family evidence. Do not relabel either
existing split as the requested 30/20/20 protocol. Build a new, versioned
70-person assignment after obtaining family/relatedness and data-eligibility
evidence. The 2,546-person population list can be the candidate sampling frame
if that is the intended source.

The `e78d0ff` diff contains workflow updates to reuse, plus items that must be
resolved before the 70-person run:

- `wes_cohort` currently sets `capture_bed` to the Agilent BED. The pipeline's
  `RegionBed` uses `capture_bed`, while a separate 1KGP exome BED is used for
  label extraction. Verify the actual capture kit/targets for the selected
  1KGP CRAMs and use the matching per-sample targets for examples, calling,
  and evaluation; do not assume the Agilent target definition matches every
  sample.
- The full-exome code extracts labels for chr1–22, but
  `environment_setup.sh` still deliberately skips chr20 when it downloads the
  1KGP label VCFs. The new mode will be missing chr20 labels unless this is
  fixed or chr20 is explicitly excluded from all manifests and claims.
- The workflow's exome target path currently uses chr1–22 autosomes. If “all
  chromosomes” includes X/Y, add and validate those contigs per sample; current
  behavior does not include them.
- `StreamMakeExamples` copies `src/example_info_template.json` instead of
  consuming the official WES checkpoint's `model.example_info.json`. Compare
  the template with the checkpoint metadata and change the workflow to use the
  validated model-matched file. DeepVariant 1.10 uses model-specific example
  metadata to set the example-generation/calling flags.
- `DeepVariantFineTuned` invokes `run_deepvariant --model_type=WGS` while
  consuming a fine-tuned checkpoint in the WES pipeline; the stock/custom
  Parabricks branches use `--use-wes-model`. Verify the correct
  `run_deepvariant` model-type setting and behavior for the pinned DeepVariant
  1.10.0 custom WES checkpoint, including how the supplied
  `example_info.json` affects inference. Record the resolved model type and
  relevant flags in the checkpoint/inference contract, then test them with a
  restore-and-inference smoke run. Do not silently copy the WGS flag into the
  federated evaluator or change it to WES without evidence. All compared model
  arms must use the same validated WES inference settings.
- The environment setup contains account-specific cache paths under the
  Cannon project scratch area. Make these caller-configurable before reuse
  under another account or site.
- Some full-cohort processes use `errorStrategy 'ignore'` after retries. The
  70-person pilot must fail if any required sample is missing, unless the
  assignment and final sample counts are explicitly regenerated before
  training.

The latest WES workflow also hardcodes hap.py environment activation and a
reference SDF path in a process; the federated server evaluator should continue
using configurable runtime paths as required by the federated workflow
contract.

## 7. Remaining implementation mismatch to close

The federated config, site examples, checkpoint validation examples, and
README still refer to a WGS seed; the federated cohort builder still implements
the earlier 80/20 then 60/40 allocation; manifest validation is hardcoded to
chr1–19; and setup excludes chr20 from its 1KGP label download loop. The spec
above supersedes those cohort and seed assumptions. The central WES profile is
a reusable settings reference, not a safe drop-in client workflow because
clients require per-site, per-round input/output isolation.

For this 70-person protocol, validation is silo-local data but global-model
evaluation: the server must send each committed checkpoint to clients for
validation on their own partitions and pool approved sufficient statistics.
The current client-side `validation_loss` from local training does not meet
that contract. The locked test remains centrally accessible to the evaluation
controller only after model freeze. This protocol does not include a separate
`server_eval_validation` split.

The repository now contains a 2,546-person population list and prebuilt 30- and
2,546-person role manifests, but not the requested 70-person family-audited
split, verified sample-level WES/WGS matches, WES checkpoint checksums, or
Cannon runtime evidence. These remain required before an end-to-end pilot.

## References

- DeepVariant 1.10.0 release notes: https://github.com/google/deepvariant/releases
  (model-specific `model.example_info.json` carries inference example-generation
  settings; the matching file must accompany the selected model).
- Latest workflow/manifests inspected: `e78d0ff` and
  `963396c99cd6836051305bedaf0b3a723222abff`.
- Repository implementation references: `workflows/deepvariant_centralized/environment_setup.sh`,
  `workflows/deepvariant_centralized/nextflow.config`,
  `workflows/deepvariant_centralized/dv_wes_pipeline.nf`, and
  `workflows/deepvariant_federated/`.
- Prior label-quality and WES fine-tuning evidence:
  `workflows/deepvariant_centralized/ft_pilot/README.md`.
