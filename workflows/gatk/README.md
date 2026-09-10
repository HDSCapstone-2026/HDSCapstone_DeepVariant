# GATK baseline test on Slurm

This workflow runs a small diploid germline SNP/indel baseline from analysis-ready
BAMs over one explicit interval. Start with 1–3 samples and approximately 100 kb
on an autosome with adequate coverage. No GPU is required. The linked project
SharePoint document was inaccessible during implementation; dataset, reference
build, cluster account/partition and project acceptance criteria remain unverified.

## Implementation

1. Validate manifest, FASTA sidecars, interval bounds and BAM index presence.
   On execution, run samtools quickcheck, check coordinate-sort/read-group headers
   and inspect index statistics. GATK performs further reference compatibility checks.
2. Run GATK HaplotypeCaller sequentially for each sample, using `-ERC GVCF`,
   diploid ploidy and the allocated CPU count for native PairHMM threads.
3. Combine the per-sample gVCFs with CombineGVCFs, including for a one-sample test.
4. Run GenotypeGVCFs to produce a jointly genotyped raw cohort VCF.
5. Require nonempty compressed outputs and their `.tbi` indexes; read the final
   VCF to verify sample membership and count variant records. Zero variants is
   allowed: an interval can contain no called variants.

The same interval is used at all three calling stages. CombineGVCFs is appropriate
for this small smoke test; large cohorts require a separately designed scattered
workflow, normally using GenomicsDBImport. Samples run sequentially in one Slurm
allocation. Increasing CPUs chiefly helps HaplotypeCaller, not every stage.

## Required inputs and software

- Python 3.8+, GATK 4, samtools and a Java runtime compatible with your GATK release
  on the compute-node PATH. Load **versioned** cluster modules or activate a pinned
  environment before submission. Exact installed versions are saved in the output.
  No software or genomic datasets are automatically downloaded.
- Reference FASTA, its adjacent `.fai`, and a same-basename `.dict` (for example,
  `GRCh38.fa`, `GRCh38.fa.fai`, `GRCh38.dict`). Prepare once if necessary with
  `samtools faidx GRCh38.fa` and `gatk CreateSequenceDictionary -R GRCh38.fa`.
- Coordinate-sorted, indexed, analysis-ready BAM for each sample, aligned to that
  exact reference. Duplicate marking and applicable base-quality recalibration
  must already be complete. Alignment, duplicate marking and BQSR are outside
  this workflow; do not feed raw FASTQs or unprocessed BAMs into it.
- Adjacent `sample.bam.bai` or `sample.bai` indexes. Create missing indexes with
  `samtools index sample.bam` after confirming coordinate sorting.
- A tab-separated manifest with exactly `sample` and `bam` columns; copy
  [samples.example.tsv](samples.example.tsv). Every read group's `SM` in each BAM
  must match the unique manifest sample ID. BAM paths can be absolute or relative
  to the manifest. Sample IDs use letters, numbers, underscores, dots and hyphens,
  starting with a letter or number; `cohort` is reserved. One BAM per sample; merge lanes upstream.
- An explicit `contig:start-end` interval, **1-based, inclusive**, matching the
  FASTA contig spelling (`chr20` and `20` are different). BED files are not accepted.
- A new output directory on shared storage visible from compute nodes. Reference,
  BAMs, indexes and manifest must also be accessible there.

## Submit from the repository root

Load your site's versioned software environment first. Replace the following
paths, account and partition with actual cluster values; no Harvard-specific
module names or scheduler settings are assumed.

```bash
export REFERENCE=/cluster/reference/GRCh38.fa
export SAMPLES=/cluster/project/samples.tsv
export INTERVAL=chr20:10000000-10100000
export OUTPUT=/cluster/project/results/gatk-test-001

# Safe on a login node: validates paths and prints commands without calling GATK.
python3 workflows/gatk/run_baseline.py \
  --reference "$REFERENCE" --samples "$SAMPLES" --interval "$INTERVAL" \
  --output "$OUTPUT" --dry-run

sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION \
  workflows/gatk/baseline.slurm
```

The default allocation is 1 node, 1 task, 4 CPUs, 16 GB RAM and 2 hours. Java heap
is 12 GB, leaving room for native code and Python. These are starting values for a
small interval, not measured requirements. Override scheduler resources on the
`sbatch` command line; if changing memory, set `JAVA_MEMORY_GB` below the allocation
with room for native memory. CPU count follows `SLURM_CPUS_PER_TASK`.
Slurm logs are written in the submission directory, which must be writable.
Use `squeue -j JOB_ID` to monitor and, where accounting is enabled,
`sacct -j JOB_ID --format=JobID,State,Elapsed,MaxRSS,ExitCode` to inspect resource use.

## Outputs

| File within OUTPUT | Meaning |
| --- | --- |
| `<sample>.g.vcf.gz` and `.tbi` | Per-sample reference-confidence calls; intermediate, not final calls |
| `cohort.g.vcf.gz` and `.tbi` | Combined intermediate gVCF |
| `cohort.raw.vcf.gz` and `.tbi` | Raw jointly genotyped SNP/indel sites with genotypes for each sample |
| `logs/call.<sample>.log`, `combine.log`, `genotype.log` | Tool stdout/stderr |
| `logs/versions.log` | GATK and samtools versions |
| `run.json` | Arguments, resolved inputs, Slurm job ID, executed stage commands, elapsed seconds, status and final record count |

GATK may create additional sidecars. Slurm additionally writes
`gatk-baseline-JOB_ID.out` and `.err` outside OUTPUT. A successful run exits zero
and records `status: complete`. Failed stages exit nonzero and preserve logs and
partial results; use a **new output path** when retrying. Existing directories are
never reused. Termination by the scheduler may leave status `running`; Slurm's
job state is authoritative in that case.

The final VCF is **unfiltered**: this test does not apply VQSR/hard filters or
produce precision, recall or F1. Biological evaluation requires sample-matched
truth VCFs and confident-region BEDs on the same reference, an agreed filtering
policy, and a comparison tool such as hap.py. Compare GATK and DeepVariant on the
same samples, reference and evaluation regions. This implementation is not a
validated full-genome or clinical pipeline.

## Local verification

```bash
python3 -m unittest discover -s tests -v
bash -n workflows/gatk/baseline.slurm
```

Tests cover command generation, malformed inputs, interval bounds, BAM sample
mismatch, mocked end-to-end execution, failure propagation and overwrite protection.
They do not execute real GATK or validate biological calls. Run the small real-data
Slurm job before scaling up; inspect sample names, coverage and calls against a
known dataset as a separate acceptance step.

## References

- [GATK germline short variant discovery](https://gatk.broadinstitute.org/hc/en-us/articles/360035535932-Germline-short-variant-discovery-SNPs-Indels)
- [GATK HaplotypeCaller](https://gatk.broadinstitute.org/hc/en-us/articles/360056969012-HaplotypeCaller)
- [GATK CombineGVCFs](https://gatk.broadinstitute.org/hc/en-us/articles/360047217791-CombineGVCFs)
- [Slurm sbatch options](https://slurm.schedmd.com/sbatch.html)
