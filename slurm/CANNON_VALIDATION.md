# Cannon validation — 2026-09-10

Latest status: **Slurm smoke test PASSED** on `shared` (job `45849140`).
Production-ready: **NO** — actual project/GATK execution is not yet validated.
Earlier authorization failures below are historical; see the successful recovery at the end.

| Item | Observed result |
| --- | --- |
| Login node | `holylogin08.rc.fas.harvard.edu` |
| User | `hwang1` |
| Remote project root | `/n/home12/hwang1/HDSCapstone_DeepVariant` |
| Project staging | Copied validation scripts, Nextflow GATK workflow, tests and existing Nextflow launcher into a new directory; not a full Git clone |
| Slurm available | Yes: `sbatch`, `sinfo`, `squeue`, `scontrol`, `sacctmgr` |
| Partition inspected | `test`, UP, permits `cluster_users,cluster_users_2,slurm-admin` |
| Unix membership | `sromerobrufau_lab`, `starfish_users`, `training`, `cluster_users` |
| Slurm association | Initially absent; subsequently `odyssey|sromerobrufau_lab|hwang1||normal` |
| Python module | `python/3.12.11-fasrc02` |
| Python version | `Python 3.12.11` |
| Python executable | `/n/sw/Miniforge3-25.3.1-0/bin/python3` |
| Smoke-test job ID | None: submission rejected |
| Smoke-test state/exit code | No job state; submission client exited 1 |
| Compute hostname | Not available: no allocation |
| stdout/stderr files | Not created; `logs/` exists |
| Project-test job/command | Not submitted: generic smoke-test gate has not passed |

## Submission attempted

From the remote project root:

```bash
export LOGIN_HOSTNAME="$(hostname)"
export PYTHON_MODULE=python/3.12.11-fasrc02
sbatch --parsable --partition=test --export=ALL slurm/smoke_test.sh
```

Result:

```text
sbatch: error: Batch job submission failed: User's group not permitted to use this partition
```

After the Slurm association appeared, a non-submitting eligibility check also failed:

```bash
sbatch --test-only --account=sromerobrufau_lab --partition=test \
  --export=ALL slurm/smoke_test.sh
```

```text
allocation failure: User's group not permitted to use this partition
```

`squeue -u hwang1` showed no jobs. The allowed partition groups and Unix membership
appear compatible, so scheduler-side group propagation/cache or provisioning is a
possible cause, not a confirmed diagnosis. `spart` additionally failed with
`KeyError: 'TRES'`; `sinfo -a` and `scontrol -a show partition test` provided partition
information instead. Do not change account/group permissions or increase resources
to work around this rejection.

## Next action

Ask FASRC support to verify Cannon Slurm partition access/group propagation for
`hwang1` (account `sromerobrufau_lab`). After access is restored, rerun the eligibility
check, then submit the same smoke test once. Require COMPLETED, exit code 0:0,
compute-node hostname and expected logs before creating a project validation job.
The GATK manifest still contains placeholder `/cluster/project/...` paths; actual
BAM/reference/container paths have not been established on Cannon.

## Resource recommendation

Keep the next generic smoke test at partition `test` (once authorized), 1 CPU,
1 GB RAM, 5 minutes, no GPU. Production partition/CPU/memory/runtime choices are
**not validated** and should be determined after the smoke and minimal project tests.

## Partition eligibility recovery — 2026-09-10

User: `hwang1` (UID 69332). Unix groups: `sromerobrufau_lab` (GID 10975),
`starfish_users` (10242), `training` (11432), `cluster_users` (34540).
The lab group is present.

All reported Slurm associations:

```text
Cluster|Account|User|Partition|QOS|Def QOS
odyssey|sromerobrufau_lab|hwang1||normal|
```

Default account, independently verified with
`sacctmgr -P show user hwang1 format=User,DefaultAccount`:
`sromerobrufau_lab`. No other account associations were returned.

`sshare -U` returned the account/user row with RawShares `parent`, NormShares
`0.000200`, RawUsage `0`, EffectvUsage `0.000001`, FairShare `0.998218`.

| Candidate | Explicit account `sromerobrufau_lab` | Default account (no `--account`) |
| --- | --- | --- |
| test | DENIED | Not repeated in this recovery |
| shared | DENIED | DENIED |
| sapphire | DENIED | Not tested |
| serial_requeue | DENIED | Not tested |

Each of the five `sbatch --test-only` probes exited 1 with:

```text
allocation failure: User's group not permitted to use this partition
```

Exact probe pattern, executed individually in order `shared`, `sapphire`,
`serial_requeue`, `test` from the remote project root:

```bash
export LOGIN_HOSTNAME="$(hostname)"
export PYTHON_MODULE=python/3.12.11-fasrc02
sbatch --test-only --account=sromerobrufau_lab --partition=shared \
  --export=ALL slurm/smoke_test.sh
# Repeat --test-only with sapphire, serial_requeue, and test.
sbatch --test-only --partition=shared --export=ALL slurm/smoke_test.sh
```

Partition inspection: `sinfo -s` returned only its header; ordinary `scontrol show
partition` returned "Partition ... not found" for each candidate. Using read-only
`scontrol -a show partition` exposed all four configurations. All were UP and all
specified `AllowGroups=cluster_users,cluster_users_2,slurm-admin` and `AllowQos=ALL`.
`test` specified `AllowAccounts=ALL`; the other three had a `DenyAccounts` list
that did not include `sromerobrufau_lab`. No DenyGroups or DenyQos fields were
reported. `spart` again failed with `KeyError: 'TRES'`.

Selected account: none for submission; both explicit and default account checked.
Selected partition: none eligible.
Final test-only result: DENIED on every tested combination.
Real smoke test submitted during recovery: **NO**.
Job ID / job state / job exit code / compute hostname: **N/A** (no job created).
Application code, smoke-test resources and partition directives were not modified.

**BLOCKER: Slurm account exists, but no tested Cannon public CPU partition permits
submission for this user/account association.**

Stopped without probing other partitions or submitting real jobs, as required.
FASRC support or the PI/lab administrator must investigate scheduler group/account
authorization. Unix group membership appears compatible with partition rules,
but that alone does not establish scheduler eligibility. No GATK/DeepVariant
workload has been started.


## Successful recovery — 2026-09-10 11:22 EDT

`spart` now succeeds and lists `shared`, `sapphire`, `serial_requeue`, and `test`
as UP, among other partitions. A fresh `sbatch --test-only` for `shared` with
account `sromerobrufau_lab` succeeded. The other partitions were not re-probed for
submission eligibility in this check. No account/group settings were changed.

The smoke script now selects `shared` and emits the requested
`SMOKE_TEST_SUCCESS` marker. Resources remain 1 CPU, 1 GB, 5 minutes. After a
second eligibility check, exactly one real job was submitted:

```bash
cd /n/home12/hwang1/HDSCapstone_DeepVariant
export LOGIN_HOSTNAME="$(hostname)"
export PYTHON_MODULE=python/3.12.11-fasrc02
sbatch --parsable --account=sromerobrufau_lab --partition=shared \
  --export=ALL slurm/smoke_test.sh
```

| Item | Result |
| --- | --- |
| Job ID | `45849140` |
| Account / partition | `sromerobrufau_lab` / `shared` |
| State | `COMPLETED` |
| Exit code | `0:0` |
| Elapsed | `00:00:06` |
| Allocated CPUs | 1 |
| Batch MaxRSS reported by sacct | 60K (scheduler-reported value, not a production estimate) |
| Login hostname | `holylogin08.rc.fas.harvard.edu` |
| Compute hostname | `holy7c04101.rc.fas.harvard.edu` |
| Python | 3.12.11, `/n/sw/Miniforge3-25.3.1-0/bin/python3` |
| Modules | `Miniforge3/25.3.1-fasrc02`, `python/3.12.11-fasrc02` |
| stdout | `logs/smoke_45849140.out` in remote project root |
| stderr | `logs/smoke_45849140.err` in remote project root |

stdout contains `Smoke test passed.`, `SMOKE_TEST_SUCCESS`, and `=== SUCCESS ===`.
stderr contains the normal module listing; no errors were observed.
The earlier partition authorization blocker is resolved for `shared`.
GATK, the container, and real data inputs have not been validated; the next step
is a separate minimal project test, not a production dataset run.

## Nextflow pipeline scheduling test — 2026-09-10

The GATK Nextflow graph was submitted through Slurm using synthetic two-sample
fixtures and Nextflow's `-stub-run` mode. This was necessary because Cannon has
no GATK, Nextflow, or samtools module available to this account, and no GATK
Singularity image, indexed reference, or analysis-ready BAM input was present in
the remote home or lab scratch locations inspected. Stub tasks do not invoke
GATK; their published `.vcf.gz` files contain placeholder text and must not be
used as variant calls.

| Stage | Slurm job | State | Exit code |
| --- | --- | --- | --- |
| Nextflow coordinator | 45900006 | COMPLETED | 0:0 |
| HaplotypeCaller (A) stub | 45900035 | COMPLETED | 0:0 |
| HaplotypeCaller (B) stub | 45900036 | COMPLETED | 0:0 |
| CombineGVCFs stub | 45900147 | COMPLETED | 0:0 |
| GenotypeGVCFs stub | 45900150 | COMPLETED | 0:0 |

The coordinator ran in `shared` for 1 minute 12 seconds, requesting one CPU.
Each child task requested one CPU and completed on `shared`. The coordinator log
contains `NEXTFLOW_SLURM_STUB_SUCCESS`; the generated trace records the expected
two parallel calling tasks followed by the combine and genotype tasks. Remote
artifacts are in:

```text
/n/home12/hwang1/HDSCapstone_DeepVariant/validation-results/slurm-stub-45900006/
```

The job script is [test_nextflow_stub.sh](test_nextflow_stub.sh). It creates
fixture and result directories named with the Slurm job ID, so repeated tests do
not overwrite earlier validation artifacts. The work directory is deliberately
in the remote project home for this tiny test because `/n/netscratch/sromerobrufau_lab`
does not currently permit writes by `hwang1`.

**Production-ready: NO.** Scheduler orchestration is validated. A real GATK
validation still requires a pinned GATK image containing GATK and Python 3, a
writable shared work location, an exact indexed reference (`.fa`, `.fai`,
`.dict`), and at least one indexed, analysis-ready BAM with matching read-group
sample name.
