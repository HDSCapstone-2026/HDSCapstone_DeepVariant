# Federated WES DeepVariant with Flower and FedProx

## Directory layout

- `scripts/`, `config/`, `manifests/`, and `schemas/` contain the DeepVariant
  federation workflow, its configuration, input contracts, and validation
  tools.
- `flower_app/` is the installable Python/Flower project. Its import package
  remains `federated_variant_calling` under `flower_app/src/`.
- `brev/` contains the Brev-specific preparation, smoke, and E2E runners.

## Current status

The repository contains a completed **run1050 containerized Flower/FedProx
pilot** and the configuration/specification for the larger federated study.
The completed pilot used the Brev/VM container runtime, five Flower clients,
two synchronous FedProx rounds, and a central evaluator. It was not an NVIDIA
FLARE run; the planned FLARE migration was not used for these results.

The completed run1050 pilot included two paired assignment cells, both using
seed 17 and the same official DeepVariant 1.10.0 WES initialization:

| Assignment | Training split across S1–S5 | Tuning split across S1–S5 |
|---|---|---|
| Balanced mixed | 200 / 200 / 200 / 200 / 200 | 10 / 10 / 10 / 10 / 10 |
| Imbalanced mixed | 100 / 100 / 200 / 300 / 300 | 5 / 5 / 10 / 15 / 15 |

The development cohort contained 1,050 samples: 1,000 training and 50 tuning
samples. Both assignments retained the same 20% AFR, AMR, EAS, EUR, and SAS
composition within each silo. A separate locked evaluation cohort contained
50 1KGP exomes, with 10 samples per superpopulation. Tuning samples did not
contribute gradients, and the locked evaluation cohort was not available to
clients during training.

The completed pilot used one local epoch per client per round, two federated
rounds, FedProx with `mu=0.01`, and person-count-weighted FedAvg aggregation.
The reported balanced and imbalanced checkpoints and WES-to-WGS concordance
results are documented in
[`reports/run1050_round2_balanced_mixed_centralized_2026-11-15.md`](../../reports/run1050_round2_balanced_mixed_centralized_2026-11-15.md).

## Run1050 protocol and containerization

The planned run1050 study extends the pilot to a 2 × 2 × 5 matrix:

- assignments: balanced mixed and imbalanced mixed;
- client objectives: FedAvg and FedProx; and
- five fixed training seeds: 17, 29, 42, 73, and 101.

Each planned run has five synchronous rounds and one complete local epoch per
silo per round. FedAvg and FedProx use the same person-count-weighted FedAvg
server aggregation; FedProx differs only through the client-side proximal
penalty relative to the round-start global model. The full 20-run matrix is a
planned study design; the currently reported completed results cover the two
seed-17 FedProx pilot cells and two rounds.

The containerized runtime uses the following pinned images:

| Role | Image |
|---|---|
| Example preparation | `nvcr.io/nvidia/clara/deepvariant_train:4.3.2-1` |
| Training and checkpoint reconstruction | `google/deepvariant:1.10.0-gpu` |
| Variant calling | `nvcr.io/nvidia/clara/clara-parabricks:4.7.1-1` |

The completed pilot ran Flower server/client controllers and DeepVariant
workflows in the Brev/VM container environment. It demonstrated the
containerized software path, but it did not establish independent multi-VM
privacy or Cannon ACL isolation. Those remain deployment gates for the full
production study.

## 12/5 experiment plan

The next experiments use the run1050 cohort and retain the same locked
evaluation protocol. They are ordered by priority.

### Priority 1: FedProx versus FedAvg

This experiment isolates the client optimization method using the balanced
mixed assignment as the controlled federation design.

| Setting | Specification |
|---|---|
| Cohort | 1,000 training and 50 tuning individuals; 50 locked server-evaluation individuals |
| Clients | Five Flower clients: S1–S5 |
| Training split | 200 training individuals per client; 10 tuning individuals per client |
| Population composition | Each client contains 20% AFR, AMR, EAS, EUR, and SAS |
| Methods | One FedAvg arm and one FedProx arm |
| Initialization | Same official DeepVariant 1.10.0 WES checkpoint for both arms |
| Rounds | Five synchronous federation rounds |
| Local training | One complete local epoch per client per round |
| Optimizer | SGD, learning rate `0.0001`, momentum `0.9`, batch size `1024` |
| Model updates | Freeze through `mixed10`; train the classification head; preserve EMA state |
| FedProx | `mu=0.01`, applied to the round-start trainable variables only |
| Aggregation | Person-count-weighted FedAvg; 20% weight per client |
| Evaluation | Same locked 50-person test cohort, intervals, caller settings, and hap.py/vcfeval configuration |

The two arms must use the same assignment ledger, seed, data order, model
schema, number of rounds, optimizer exposure, and evaluation inputs. The only
intended difference is the FedProx proximal term in the local objective. The
initial pilot uses seed 17; additional seeds should be added only after the
two primary arms complete successfully.

### Priority 2: extreme silo imbalance

This experiment stress-tests the effect of a highly concentrated client. The
percentages apply to the 1,000 optimizer-training individuals, not to the
locked test cohort.

| Client | Training individuals | Aggregation weight |
|---|---:|---:|
| S1 | 50 (5%) | 5% |
| S2 | 50 (5%) | 5% |
| S3 | 50 (5%) | 5% |
| S4 | 50 (5%) | 5% |
| S5 | 800 (80%) | 80% |

The training allocation remains population-stratified: each small client
receives 10 individuals from each of AFR, AMR, EAS, EUR, and SAS, while S5
receives 160 from each population. The 50 tuning individuals are allocated
separately using deterministic largest-remainder rounding: 3, 3, 3, 3, and 38
across S1–S5. Tuning individuals do not contribute gradients.

Use the same five-round, one-local-epoch schedule, official WES checkpoint,
optimizer settings, freeze boundary, EMA policy, and locked test cohort as in
Priority 1. Run both FedAvg and FedProx under this assignment so that the
imbalance effect can be separated from the optimizer effect. Aggregation must
use the fixed person-count weights above rather than generated-example counts.
Report per-client update norms, optimizer steps, training time, and test
performance in addition to pooled and per-superpopulation SNP/INDEL metrics.

The extreme-imbalance experiment is a stress test, not a population-composition
comparison. The same 20% superpopulation mixture is maintained in the training
data, and the locked test cohort remains server-only. Results should be
interpreted jointly with the balanced FedAvg and FedProx controls.

## Earlier protocols and readiness gates

This README follows the target protocol in
[`docs/1KGP_WES_CENTRAL_VS_FEDPROX_CRAFTING_SPEC.md`](../../docs/1KGP_WES_CENTRAL_VS_FEDPROX_CRAFTING_SPEC.md).
It describes the 30/20/20 comparison below; the older fractional 80/20 and
central-pretraining instructions have been retired.

The repository also retains the earlier 30/20/20 target protocol, separate root-specific
manifest inventories, WES seed/config paths, and one local epoch per round.
That earlier protocol is still **not ready for the 70-person pilot**: no audited 70-person WES/WGS
cohort or storage snapshots are staged, and the checkpoint, FedProx, Flower
lifecycle, and Cannon ACL evidence gates remain unvalidated. The local code
changes do not substitute for those data and runtime gates.

## Separate 35-sample stage pilot

For the single-host Brev software/GPU E2E path, see
[`workflows/deepvariant_federated/brev/README.md`](brev/README.md). That run is separate from the
Cannon-isolated protocol and records its identity and data-audit limitations.

`config/federation.stage35.yaml` is a separate configuration for the currently
assembled stage roster: 25 train (5 per silo), 5 validation (1 per silo), and
5 server-only test (1 per superpopulation). It does not replace the 70-person
30/20/20 experiment. The centralized workflow's 25-train/5-tune manifest is a
source for this roster, not a centralized training arm. The matching site
assignment CSVs contain sample IDs only; they are not executable inputs.

For this stage pilot, family/relatedness screening is explicitly waived.
Generate a fixed-assignment ledger marked `NOT_AUDITED`; do not describe this
roster as family-safe. The 70-person protocol still requires the full family
audit. Follow
[`manifests/stage35_population_enriched/README.md`](manifests/stage35_population_enriched/README.md)
on Cannon: keep the fixed roster, then use either verified per-sample
capture/callable metadata or the documented centralized-profile defaults for
this software pilot. The default mode reuses the centralized Agilent capture
BED and 1KGP exome BED for all 35 samples and marks them unverified; it does
not establish actual per-sample capture, WGS callability, or WES/WGS identity.
The full 70-person protocol still requires those audits. Then run the
federated Nextflow pipeline with `--action stage35_inputs`, which reuses the
centralized WES files as input references without modifying or running the
centralized workflow. It writes to five site roots and one server-test root; it
does not create a central-baseline copy or train/evaluate. The manifest builder checks
the configured 25/5/5 counts, disjoint roots, file existence, and hashes. It
writes 10 site manifests and one server test manifest. The stage-35 E2E
evaluates the stock WES seed and final federated checkpoint; the centralized
fine-tuned comparator is not part of this run. The evaluation action must pass
`--required_models 'stock federated_final'`, matching the stage-35 evaluation
runtime's `models_to_evaluate`. The staging utility does not
verify biological WES/WGS identity or provision ACLs; those remain explicit
data and Cannon deployment gates.

The checkpoint gate has been promoted on Cannon after restore, round-trip, and
inference checks. The full evidence JSON was written to temporary storage and
was not preserved, so retain the promoted schema/bundle records and rerun the
check on a persistent scratch path if a full evidence file is required. The
stage pilot still needs real data manifests, the FedProx hook, Flower lifecycle,
and server inference/hap.py before training. An isolated Cannon run also needs
separate access groups; the explicitly unisolated smoke below can waive only
that access-boundary check.

### Single-host Cannon software smoke

If the six stage-35 roots are readable by the same Cannon account, the ordinary
client preflight correctly rejects them. For a **software smoke only**,
`scripts/run_cannon_stage35_smoke.py` supports an explicit waiver. It binds
Flower to loopback, requires the `testing` profile and both validated
compatibility gates, requires an empty trusted-proxy map, and records untrusted
client claims and the failed isolation check in the run artifacts. This does
not demonstrate silo privacy, independent site identity, or an isolated Cannon
deployment.

After staging and validating the ten client manifests and locked-test manifest,
prepare private server and site configs. Set
`allow_unisolated_cannon_smoke: true` in each site config. In the server JSON,
set both `allow_untrusted_site_claims` and `allow_unisolated_cannon_smoke` to
`true`, set `server_address` to `127.0.0.1:8080`, and keep
`proxy_site_allowlist` empty (`{}`). In the server evaluation runtime, set
`models_to_evaluate: [federated_final]` and remove the optional `stock_bundle`
entry. Keep these configs private and outside Git.

Run the controller from one Cannon compute allocation with the required
modules loaded and a GPU visible to the server process, since the server runs
checkpoint validation and final inference. The five site clients run on that
same node; their Nextflow controllers submit the DeepVariant GPU tasks to
SLURM. The server certificate must include `127.0.0.1` as an IP subject
alternative name for the loopback connection.

```bash
export REPO="$HOME/HDSCapstone_DeepVariant"
export FED="$REPO/workflows/deepvariant_federated"
export DV="$REPO/workflows/deepvariant_centralized"
export PY="$HOME/.conda/envs/dvfed-controller-py311/bin/python"
export PRIVATE="$HOME/.local/share/dvfed/stage35"

module load jdk/26-fasrc01
"$PY" "$FED/scripts/run_cannon_stage35_smoke.py" \
  --server-config "$PRIVATE/server/server.stage35.json" \
  --site-config-dir "$PRIVATE/sites" \
  --repo "$REPO" \
  --run-dir "$PRIVATE/runs/cannon_smoke_$(date -u +%Y%m%dT%H%M%SZ)" \
  --python "$PY" \
  --nextflow "$DV/bin/nextflow"
```

The server runs two rounds, validates and saves the aggregate, then evaluates
the final model with server-side inference and hap.py on the five test samples.
A successful run writes `e2e_result.json`. Preserve its
`NOT_ISOLATED_SINGLE_HOST` and `UNTRUSTED_CLIENT_CLAIMS` labels; do not report
this as an isolated federation result.

## Earlier 70-person target comparison (not run1050)

The following 30/20/20 protocol is retained as an earlier target design. It is
not the completed run1050 experiment described above.

Use 70 eligible, uniquely identified 1KGP individuals, selected only after
WES/WGS identity matching, family and relatedness audits, capture-kit checks,
and usable target/callable-region validation. Freeze the versioned cohort
inventory after those checks and before any training or test evaluation.

| Role | People | Use |
|---|---:|---|
| Train | 30 | Centralized optimizer data and the union of five client training partitions |
| Validation | 20 | Centralized validation and five site-local validation partitions |
| `server_eval_test` | 20 | Locked, central evaluation after both models are frozen |

No individual or close-relatedness component may cross roles. Resolve HG001/
NA12878 and its relatedness component before freezing the cohort: reserve the
whole component for the 20-person test set if feasible; otherwise exclude it
from the candidate frame and select replacements before freezing. Keep the
same 30 train and 20 validation individuals in both arms. Assign each role to
AFR, AMR, EAS, EUR, and SAS using superpopulation as the primary signal, without
splitting families or duplicating samples. Exact counts take priority over
silently relaxing family constraints; if the exact assignment is infeasible,
stop and revise the protocol before training.

Both trained arms start from the **same official DeepVariant 1.10.0 WES
checkpoint**:

1. **Centralized comparator:** one central Nextflow training job uses all 30
   training people and the same 20 validation people.
2. **Federated arm:** Flower initializes directly from that official WES
   checkpoint. Five clients train on their respective parts of the same 30
   people. The server coordinates and aggregates; it does no central
   pretraining.
3. **Locked comparison:** after the fixed two-round schedule and centralized
   training are frozen, the central evaluator compares the centralized and
   final federated models on the same 20 test people. The untouched WES seed
   may be a third reference model.

Use `mu=0.01` for the FedProx pilot, with the round-start weights fixed during
all local optimizer steps. A one-local-epoch-per-round schedule is the initial
two-round setting. Match the centralized arm's total optimizer exposure to the
federated arm using measured optimizer steps and eligible examples, not round
count alone. Use the same trainable variable set, optimizer settings, validation
rule, and checkpoint policy in both arms. A fixed final checkpoint in both
arms is an acceptable pilot policy; validation is then monitoring only.

If validation affects checkpoint selection or round monitoring, clients must
evaluate each committed global checkpoint on their own validation partition
and return approved sufficient statistics. The server pools those statistics.
The current client `validation_loss` is a local-model metric and does not
implement this policy.

The WGS VCFs are genotype-concordance comparators, not independent truth.
Describe the endpoint as **WES-to-WGS genotype concordance**. Include the
untouched WES seed and an independent truth benchmark where available; do not
claim biological accuracy from WGS concordance. Report paired per-sample
results, population strata, and uncertainty. Twenty test individuals provide
limited precision, especially for population-specific and INDEL metrics.

Use the validated intersection of each WES sample's capture targets, matched
WGS callable/confident regions, and GRCh38 contigs. Include every supported
autosome and define X/Y inclusion per sample. Do not imply exome-wide or
genome-wide coverage beyond those intersections. Apply the same intervals,
caller settings, and hap.py/vcfeval settings to every model. Report per-sample
PASS SNP/INDEL precision, recall, F1, and counts, plus a defined pooled summary;
do not average per-sample F1 values as if they were pooled metrics.

## Storage and access boundaries

The central comparator needs a separate, read-only `central_baseline/inputs`
snapshot containing only the pooled 30 train and 20 validation samples. Each
client input root contains only that site's train and validation samples. The
locked-test files belong in a separate `SERVER_EVAL` root and are staged only
after both trained models are frozen. The central training controller receives
no locked-test manifest or data path.

`config/storage_input_roots.example.json` maps the central baseline, five site,
and server-evaluation input roots. The central preflight rejects overlapping
or nested roots. Client startup records the map checksum, effective UID, host,
time, and per-root result; a failed check creates a preflight-only attempt and
returns no update. These checks are not access controls. Before the pilot,
record an ACL-denial probe for every foreign root under each actual Cannon
client identity: the other four sites, `CENTRAL_BASELINE`, and `SERVER_EVAL`.
Record the identity, job/container context, outcome, and ACL or mount rule. A
`not_visible` result alone is not proof of denial. If using a contained mount,
contain the Flower client controller as well as the DeepVariant subprocess.

The manifest builder accepts separate central, per-site, and test inventories,
checks each path against its disjoint root, and writes manifests inside those
roots. Stage distinct snapshots and run filesystem ACL probes before using the
manifests. Keep Cannon paths, ACL evidence, and private root maps out of
tracked examples.

## Model and runtime contract

The model contract binds the official WES checkpoint's complete index/data
shard set, `model.example_info.json`, `dv_config.py`, DeepVariant 1.10.0 image
digest, reference build, variable schema, EMA mapping, and inference settings.
`deepvariant_train:4.3.2-1` prepares examples; it is not the starting model.
The configured images are:

| Role | Image |
|---|---|
| Example preparation | `nvcr.io/nvidia/clara/deepvariant_train:4.3.2-1` |
| Training and reconstruction | `google/deepvariant:1.10.0-gpu` |
| Parabricks calling | `nvcr.io/nvidia/clara/clara-parabricks:4.7.1-1` |

Use the `exome` training config and the WES profile's `freeze_through=mixed10`,
learning rate `0.0001`, and batch size `1024` as the centralized settings
reference. Federated client training applies the same `mixed10` layer freeze
and preserves it in the EMA model, so only the classification head is updated.
FedProx adds its round-start penalty to those same trainable head variables.
The existing stock WES seed bundle from before this explicit freeze setting is
accepted only as the round-zero official seed; every client update and later
aggregate uses the current hash-bound freeze configuration.
Resolve optimizer, EMA, steps, and checkpoint-selection behavior
from the pinned WES process and record them before training. The federated
The pilot config uses one local epoch per round and two central epochs as an
initial matched-exposure target. Confirm actual optimizer steps and eligible
example counts, then freeze the matched schedule before hashing the final
experiment config. The WES pipeline also invokes
`run_deepvariant --model_type=WGS` for its fine-tuned call path while its
Parabricks branches use `--use-wes-model`. Verify behavior in the pinned
runtime; do not copy or change either flag without restore/inference evidence.

Centralized and federated training now use the `exome` config. The WES
centralized workflow takes `model.example_info.json` from the WES checkpoint
directory. The server's `initial_bundle` must be the validated official WES
bundle, not a centrally pretrained model. Keep the centralized fine-tuned
output, federated checkpoints, and evaluation artifacts under separate
immutable model/run IDs. Inference model-type flags remain unchanged pending
verification in the pinned runtime.

## Remaining implementation and evidence gates

The following work remains before the full isolated deployment and the complete
run1050 matrix:

1. Stage the frozen 70-person roster and audited family graph. Run the exact
   assignment builder, then stop if it reports any infeasible family-safe
   role counts.
2. For stage-35, stage the centralized `wes_cohort` target/label intervals to
   the five site roots and server-test root, with no central-baseline root, and
   retain the unverified-assumption flag in the audit; for the full cohort,
   stage verified sample-specific target/callable intervals. Validate hashes,
   provenance, exact sample-set equality, and zero test leakage. Validate
   client access denial against every foreign root under each Cannon identity.
3. Stage and hash the official WES checkpoint, every shard, WES
   `model.example_info.json`, `dv_config.py`, reference, and pinned image.
   Pass Cannon restore, bundle round-trip, and inference smoke checks before
   promoting the checkpoint gate.
4. Validate the actual pinned DeepVariant FedProx training hook, fixed
   round-start penalty, `mu=0` equivalence, and nonzero-`mu` optimizer probe.
   Promote the FedProx gate only with evidence.
5. Pass one real client update and one Flower aggregation round. Verify schema,
   example-weighted aggregation, fail-round quorum, immutable retry behavior,
   client identity, and site-specific file access.
6. Complete the remaining run1050 assignment/method/seed cells. The completed
   seed-17 FedProx balanced and imbalanced two-round cells are not evidence that
   the planned five-round, 20-run matrix is complete.

Do not hand-edit checkpoint or FedProx gate status to `validated`. Local
configuration checks cannot promote either gate; retain the Cannon evidence
with the versioned model contract and experiment record.
