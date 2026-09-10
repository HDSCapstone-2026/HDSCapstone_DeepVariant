# GATK baseline with Nextflow and Slurm

This is the Nextflow implementation of the interval-limited diploid germline
baseline, organized like `NF_cram2bam`. It starts with analysis-ready BAMs,
not CRAM downloads or FASTQs. It produces **unfiltered** joint SNP/indel calls;
filtering, truth-set benchmarking, alignment and BQSR are outside its scope.
The original Python implementation remains in `workflows/gatk` as an alternative.

## Files and execution

| File | Role |
| --- | --- |
| `gatk_baseline.nf` | DSL2 workflow: one HaplotypeCaller task per sample, then CombineGVCFs and GenotypeGVCFs |
| `nextflow.config` | Local, Slurm/Singularity and stub profiles; separate calling/cohort resource settings |
| `nextflow_test.sbatch` | Slurm coordinator launcher; submit from the repository root |
| `samples.example.tsv` | Two-column sample manifest, compatible with the Python runner |
| `bin/validate_data.py` | Python standard-library BAM-header and final VCF checks, explicitly staged into tasks |

The manifest is fully checked before task submission (unique safe IDs, existing
nonempty BAMs/indexes, reference sidecars, interval bounds). Header checks require
coordinate sorting and every BAM read group's SM to equal the manifest ID. These
checks do not prove the whole BAM is intact, sorted or preprocessed; GATK performs
its own read/reference/index validation during calling.

HaplotypeCaller tasks run independently. Their output tuples contain the sample,
gVCF and `.tbi`. A `toList()` barrier waits for every sample; the collected tuples
are sorted by sample name and their gVCFs **and indexes** are staged into one
CombineGVCFs task. GenotypeGVCFs consumes that combined gVCF and its index. The
same explicit interval is passed to all three stages. Each task receives the
reference as `reference.fa`, `reference.fa.fai`, and `reference.dict` so sidecar
names remain consistent even when input files live in different directories.

## Required setup

- Nextflow >=24.10 and a Java runtime supported by the installed Nextflow release,
  available on the coordinator node. Use the site's versioned modules. The launcher
  in `NF_cram2bam/bin` can be added to PATH if needed; no duplicate launcher is included.
- Slurm and Singularity available on the appropriate cluster nodes. The coordinator
  node must be allowed to submit jobs using `sbatch`.
- A versioned local GATK 4 Singularity `.sif` containing `gatk`, `python3`, and Bash.
  Prepare the image before submission and check both `gatk --version` and
  `python3 --version` using `singularity exec IMAGE.sif ...`. The workflow does not
  download images or assume a Harvard module name. Use a fixed release or digest
  when preparing an image, and keep the same image for resumed tasks.
- Indexed reference FASTA plus `.dict`, analysis-ready coordinate-sorted BAMs with
  `.bam.bai` or same-stem `.bai` indexes, and one autosomal test interval. All paths,
  including the Nextflow work directory, must be on storage visible to compute nodes
  and mounted inside the container.

Create the reference dictionary once if missing:

```bash
singularity exec "$GATK_CONTAINER" gatk CreateSequenceDictionary \
  -R /cluster/refs/GRCh38_full.fa -O /cluster/refs/GRCh38_full.dict
```

`NF_cram2bam/save_ref_files.sh` creates the FASTA and `.fai` only. Use the exact
reference matching the BAM alignment, not merely another file labeled GRCh38.

Copy `samples.example.tsv` and replace paths. The header is exactly `sample<TAB>bam`.
Relative BAM paths resolve against the manifest directory. Sample IDs must match
BAM read-group SM tags, start with a letter or number, and contain only letters,
numbers, `.`, `_`, `-`; `cohort` is reserved. One BAM per sample.

For CRAM extraction outputs, a row could be:

```text
HG00096<TAB>/cluster/project/NF_cram2bam/results/HG00096/HG00096_chr20_1000000-2000000.bam
```

Replace `<TAB>` with an actual tab. Call only within the extracted region; for
future extractions include flanking sequence around the intended calling interval.
Confirm duplicate marking and applicable recalibration upstream: CRAM extraction
itself performs neither operation.

## Submit from the repository root

Load Nextflow/Java and Singularity through your site's environment first.

```bash
export REFERENCE=/cluster/refs/GRCh38_full.fa
export SAMPLES=/cluster/project/samples.tsv
export INTERVAL=chr20:1100000-1200000
export OUTPUT=/cluster/project/results/gatk-nextflow-test-001
export WORK_DIR=/cluster/project/work/gatk-test-001
export GATK_CONTAINER=/cluster/containers/gatk-VERSION.sif
export ACCOUNT=YOUR_ACCOUNT
export PARTITION=YOUR_CPU_PARTITION

sbatch --account="$ACCOUNT" --partition="$PARTITION" \
  --export=ALL NF_gatk_baseline/nextflow_test.sbatch
```

`ACCOUNT` and `PARTITION` also configure **child jobs**; the outer sbatch options
alone do not. Omit these environment variables/options if your cluster provides
appropriate defaults. The coordinator requests 1 CPU, 4 GB and 8 hours; adjust
its wall time to cover queue waits and the entire workflow. HaplotypeCaller tasks
request 4 CPUs, 16 GB, 2 hours; each cohort task requests 1 CPU, 16 GB, 2 hours.
Java heaps use 75% of each task's memory. These are starting allocations, not
measured full-genome requirements. Change task resources in `nextflow.config` or
an additional Nextflow config; changing coordinator memory does not change them.

To resume the same run, retain both the launch directory's `.nextflow` cache and
`WORK_DIR`, keep the same inputs/output path, and submit with `export RESUME=1`.
Nextflow reuses eligible completed tasks and reruns unfinished ones. Use a **new
OUTPUT directory for different inputs/settings**: published files are protected
with `overwrite: false` and could otherwise retain older results. A stub run must
also use its own output directory. Do not delete work directories needed to resume.

The local profile is also available for a workstation with `gatk` and `python3`
on PATH (no container), using the same parameters:

```bash
nextflow run NF_gatk_baseline/gatk_baseline.nf -profile local \
  --reference "$REFERENCE" --samples "$SAMPLES" --interval "$INTERVAL" \
  --outdir "$OUTPUT" -work-dir "$WORK_DIR"
```

## Outputs and monitoring

```text
OUTPUT/
├── gvcfs/
│   ├── SAMPLE.g.vcf.gz
│   ├── SAMPLE.g.vcf.gz.tbi
│   └── SAMPLE.versions.txt
├── cohort/
│   ├── cohort.g.vcf.gz + cohort.g.vcf.gz.tbi
│   ├── cohort.raw.vcf.gz + cohort.raw.vcf.gz.tbi
│   └── summary.json
└── reports/
    ├── trace-*.tsv
    ├── report-*.html
    └── timeline-*.html
```

`summary.json` records verified sample names and the final variant record count;
a zero-variant VCF with the correct header is allowed. Intermediate gVCFs are not
final variant calls. Nextflow exits nonzero on failed tasks and retains task
`.command.sh`, `.command.out`, `.command.err`, and `.command.log` in the work
directory. The launch directory contains `.nextflow.log` and coordinator Slurm
logs `gatk-nextflow-JOB_ID.out/.err`. Trace/report files provide task status, resource usage and timing; exact shell
commands are retained in each work directory's `.command.sh`.
Inspect Nextflow's final status as well as Slurm accounting before considering a
run complete; presence of a published intermediate does not indicate success.
This workflow does not produce the Python runner's `run.json` or `logs/` layout.

## Tests

```bash
python3 -m unittest discover -s tests -v
bash -n NF_gatk_baseline/nextflow_test.sbatch

# Requires working Java and Nextflow, but no GATK, Slurm or biological dataset:
NEXTFLOW_TEST=1 python3 -m unittest discover -s tests -p test_nextflow_gatk.py -v
```

The optional integration tests exercise the actual Nextflow graph with one sample,
two samples, and an invalid duplicate manifest using `-profile stub -stub-run`.
A second integration test runs the normal task scripts with a mock GATK executable
and checks staged sidecars and the final summary. It tests orchestration, not
biological calling. Stub outputs contain `STUB ONLY` and are **not valid VCFs**; final summary status
is `stub`. Python unit tests check BAM sample/sort headers and VCF sample/count
validation. All 12 tests passed locally using Nextflow 26.04.6 and a temporary Java 21 runtime,
including both integration tests. Real GATK execution on the cluster and biological validation are
separate acceptance steps; start with a small covered autosomal interval.

References: [Nextflow Slurm executor](https://docs.seqera.io/nextflow/executor),
[Nextflow process and stub documentation](https://nextflow.io/docs/edge/process.html),
[GATK HaplotypeCaller](https://gatk.broadinstitute.org/hc/en-us/articles/360056969012-HaplotypeCaller).
