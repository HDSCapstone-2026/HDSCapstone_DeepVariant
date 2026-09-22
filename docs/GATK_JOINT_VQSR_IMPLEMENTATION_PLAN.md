# GATK Joint Calling and VQSR Implementation Plan

## 1. Goal

Extend the current `workflows/gatk_centralized` baseline into a reproducible
Cannon workflow that accepts per-sample gVCFs and produces a jointly genotyped,
VQSR-filtered cohort VCF.

Target graph:

```text
per-sample gVCFs
    -> input validation
    -> interval-sharded GenomicsDBImport
    -> interval-sharded GenotypeGVCFs
    -> gather raw interval VCFs
    -> SNP VariantRecalibrator / ApplyVQSR
    -> INDEL VariantRecalibrator / ApplyVQSR
    -> final filtered cohort VCF
    -> QC and version manifest
```

This is a new joint-calling/VQSR stage. It should not replace the validated
CRAM-to-gVCF baseline until the new workflow passes its own tests.

## 2. Current state and required change

The current centralized workflow performs:

```text
regional CRAM -> BAM -> HaplotypeCaller -> CombineGVCFs -> GenotypeGVCFs
```

The new implementation must:

- accept existing indexed gVCFs through a sample map;
- replace `CombineGVCFs` with `GenomicsDBImport`;
- shard imports and genotyping by explicit genomic intervals;
- gather interval VCFs in reference-contig order;
- run separate SNP and INDEL VQSR passes;
- publish a final filtered cohort VCF and indexes;
- retain the existing baseline workflow for comparison and debugging.

Do not remove the current `gatk_central_pipeline.nf` until the replacement is
validated. Prefer a new subdirectory or clearly named entrypoint so baseline
and VQSR workflows cannot be confused.

## 3. Proposed repository layout

Create a dedicated implementation under:

```text
workflows/gatk_joint_vqsr/
├── README.md
├── config/
│   ├── config.sh.example
│   ├── intervals.tsv
│   └── sample_map.tsv.example
├── scripts/
│   ├── 00_validate_inputs.sh
│   ├── 01_genomicsdbimport.sbatch
│   ├── 02_genotype_gvcfs.sbatch
│   ├── 03_gather_raw_vcfs.sbatch
│   ├── 04_vqsr_snp.sbatch
│   ├── 05_vqsr_indel.sbatch
│   ├── 06_qc.sbatch
│   └── submit_pipeline.sh
├── resources/
│   └── vqsr/
├── work/
├── results/
│   ├── raw/
│   ├── recalibrated/
│   └── qc/
└── logs/
```

Keep large workspaces and intermediate VCFs on Cannon project or scratch
storage. The repository should contain templates, scripts, and documentation,
not cohort-scale gVCFs or GenomicsDB workspaces.

## 4. Configuration design

`config/config.sh` must define or require:

```bash
ACCOUNT=
PARTITION=
REFERENCE=
SAMPLE_MAP=
INTERVALS=
WORK_ROOT=
RESULTS_ROOT=
GATK_IMAGE=
```

The script must fail with a clear message when `ACCOUNT`, `PARTITION`,
`REFERENCE`, `SAMPLE_MAP`, `INTERVALS`, or `GATK_IMAGE` is unset. Do not hard-
code Cannon account or partition names in the workflow.

Derived paths should include:

```text
REFERENCE.fai
REFERENCE.dict
WORK_ROOT/genomicsdb/<interval>/
RESULTS_ROOT/raw/<interval>.vcf.gz
RESULTS_ROOT/recalibrated/
RESULTS_ROOT/qc/
```

Use a single immutable run configuration for all array jobs. Record it in
`results/qc/run_config.txt`.

## 5. Input contracts

### Sample map

Use a tab-delimited file with exactly two columns and no header:

```text
sample001    /absolute/path/sample001.g.vcf.gz
sample002    /absolute/path/sample002.g.vcf.gz
```

Validation must check:

- each row has exactly two fields;
- sample IDs are unique and filename-safe;
- each gVCF exists and is nonempty;
- each gVCF index exists and is nonempty;
- paths are absolute or resolved deterministically against the map directory;
- every gVCF contains the expected sample name;
- contig naming and reference build are consistent;
- the input set contains at least one sample.

The validated Cannon gVCFs from the six-sample 1 Mb smoke test may be used for
orchestration tests, but they are not sufficient evidence for production VQSR.

### Reference

Require:

```text
REFERENCE
REFERENCE.fai
REFERENCE.dict
```

Validate that the reference sequence dictionary and gVCF contigs agree. Do not
silently rebuild or substitute a dictionary from another reference build.

### VQSR resources

Configure every resource explicitly with fields equivalent to:

```text
path
known
training
truth
prior
```

Minimum production resource groups:

- SNP: HapMap, Omni, 1000 Genomes high-confidence SNPs, and dbSNP, with roles
  and priors matching the selected GATK resource bundle;
- INDEL: the bundled Mills-and-1000G high-confidence indel resource, plus
  dbSNP and the Axiom/1000G training resource when supplied by the bundle.

Use 99.5% as the initial SNP tranche target and 99.0% as the initial INDEL
tranche target. Keep both configurable. Use four Gaussians for the INDEL model
as recommended by the current GATK resource guidance; allow an explicit SNP
override for small callsets. The six-sample 1 Mb fixture is an orchestration
test, not evidence that VQSR is statistically valid.

Every compressed resource VCF must have an index. The implementation must not
infer that a resource is truth, training, or known solely from its filename.
Resource bundle version, URL/source, checksum, and reference build must be
recorded in `results/qc/resource_manifest.tsv`.

## 6. Implementation phases

### Phase A - Freeze the baseline and create fixtures

1. Preserve the currently validated `gatk_centralized` baseline.
2. Add a small synthetic fixture set with multiple samples and one interval.
3. Add a sample map and interval file for the fixture set.
4. Define expected output names and status markers.
5. Add tests for malformed rows, missing indexes, duplicate samples, and
   inconsistent contigs.

### Phase B - Input validation

Implement `00_validate_inputs.sh` to:

1. load the configured GATK/htslib tools;
2. print `gatk --version`, `bcftools --version`, and `tabix --version`;
3. validate reference sidecars;
4. validate sample-map paths and indexes;
5. inspect VCF headers and sample names;
6. validate interval names against the reference dictionary;
7. validate VQSR resources and indexes;
8. write a human-readable report to `results/qc/input_validation.txt`;
9. exit nonzero on critical failures.

Use `bcftools query -l`, `bcftools view -h`, `tabix -l`, and GATK validation
commands where available. Avoid scanning full cohort files more than needed.

### Phase C - Interval-sharded GenomicsDBImport

Implement `01_genomicsdbimport.sbatch` as an interval-array job.

For each row in `config/intervals.tsv`:

```bash
gatk --java-options "-Xmx${MEM}g" GenomicsDBImport \
  --genomicsdb-workspace-path "${WORK_ROOT}/genomicsdb/${INTERVAL}" \
  --sample-name-map "${SAMPLE_MAP}" \
  --reader-threads "${CPUS}" \
  -L "${INTERVAL}"
```

Requirements:

- use an explicit interval file rather than deriving contigs from the array ID;
- use a unique workspace per interval;
- use a completion marker only after the workspace passes validation;
- fail if a workspace already exists with a conflicting configuration;
- write per-interval logs and resource usage;
- support `--array` without assuming `chr1` is array index 1;
- retain workspace paths for resume/debugging.

For production, interval sharding should be configurable beyond whole
chromosomes because very large chromosomes may still exceed practical memory
or wall-time limits.

### Phase D - Interval GenotypeGVCFs

Implement `02_genotype_gvcfs.sbatch` as a dependent interval-array job.

Each task consumes the matching GenomicsDB workspace:

```bash
gatk --java-options "-Xmx${MEM}g" GenotypeGVCFs \
  -R "${REFERENCE}" \
  -V "gendb://${WORK_ROOT}/genomicsdb/${INTERVAL}" \
  -O "${RESULTS_ROOT}/raw/${INTERVAL}.vcf.gz"
```

Index every output and write a completion marker. Submit only after every
required GenomicsDB interval succeeds. Validate that each output has the
expected sample columns.

### Phase E - Gather raw interval VCFs

Implement `03_gather_raw_vcfs.sbatch` after all interval genotype jobs finish.

Gather in the exact reference dictionary order, not lexical filename order.
Use GATK `GatherVcfs` or an equivalent reference-aware method. Produce:

```text
results/raw/cohort.raw.vcf.gz
results/raw/cohort.raw.vcf.gz.tbi
```

Validate the gathered VCF header, contig order, sample set, and index before
starting VQSR.

### Phase F - SNP VQSR

Implement `04_vqsr_snp.sbatch`:

1. run `VariantRecalibrator -mode SNP`;
2. pass explicitly configured SNP resources and annotations;
3. produce the recalibration table and tranches file;
4. run `ApplyVQSR -mode SNP`;
5. write a SNP-filtered intermediate VCF and index.

Suggested configurable annotations include `QD`, `MQ`, `MQRankSum`,
`ReadPosRankSum`, `FS`, `SOR`, and `DP` where available. Omit
`InbreedingCoeff` for cohorts with fewer than ten samples, and do not
hard-code an annotation that is absent from the cohort VCF.

### Phase G - INDEL VQSR

Implement `05_vqsr_indel.sbatch` using the SNP-filtered intermediate as input:

1. run `VariantRecalibrator -mode INDEL`;
2. pass explicitly configured INDEL resources and annotations;
3. produce the INDEL recalibration table and tranches file;
4. run `ApplyVQSR -mode INDEL`;
5. publish the final filtered cohort VCF and index.

Expected final outputs:

```text
results/recalibrated/cohort.vqsr.vcf.gz
results/recalibrated/cohort.vqsr.vcf.gz.tbi
results/recalibrated/cohort.snp.recal
results/recalibrated/cohort.snp.tranches
results/recalibrated/cohort.indel.recal
results/recalibrated/cohort.indel.tranches
```

### Phase H - QC and provenance

Implement `06_qc.sbatch` to record:

- software versions;
- input sample count and sample IDs;
- input and output contig lists;
- raw and final VCF record counts;
- SNP/INDEL counts before and after VQSR;
- FILTER distribution;
- resource manifest and checksums;
- interval completion status;
- Slurm job IDs, exit codes, elapsed time, and peak memory.

Write a concise `results/qc/summary.json` and human-readable text summaries.

## 7. Submission orchestration

Implement `submit_pipeline.sh` to execute the stages in order:

```text
validate
  -> GenomicsDBImport array
  -> GenotypeGVCFs array
  -> gather
  -> SNP VQSR
  -> INDEL VQSR
  -> QC
```

Use Slurm dependencies (`afterok`) so downstream stages cannot begin after a
failed upstream stage. Record all submitted job IDs in a run manifest. Do not
submit downstream jobs merely because output files exist; require completion
markers and successful `sacct` states.

The launcher must support:

```bash
ACCOUNT=...
PARTITION=...
WORK_ROOT=...
RESULTS_ROOT=...
```

and must not assume that `test`, `shared`, or any other Cannon partition is
available.

## 8. Testing strategy

### Static tests

```bash
bash -n scripts/*.sh
```

Test configuration errors, path validation, duplicate samples, malformed
intervals, missing indexes, and missing VQSR resources.

### Stub/orchestration tests

Use small synthetic gVCFs and synthetic resource VCFs to validate:

- interval-array mapping;
- GenomicsDB workspace naming;
- Slurm dependency construction;
- gather ordering;
- VQSR command construction;
- output/index checks;
- resume behavior.

Stub outputs must be clearly marked and must not be reported as biological
results.

### Cannon acceptance tests

1. Run input validation on the six-sample 1 Mb gVCF fixture.
2. Run one interval through GenomicsDBImport.
3. Run GenotypeGVCFs and gather the interval VCF.
4. Confirm that actual GRCh38 VQSR resources are available before attempting
   VQSR.
5. Run SNP and INDEL VQSR on a sufficiently variant-rich interval.
6. Inspect `sacct` for every job and require `COMPLETED`, `0:0`.
7. Confirm final VCF/index readability and sample names.

The existing 1 Mb NA12878 hap.py benchmark remains a separate caller-accuracy
check. It does not validate VQSR.

## 9. Risks and decisions requiring confirmation

- The pasted specification ends during the SNP VQSR section; exact resource
  URLs, annotations, and tranche settings remain to be finalized.
- VQSR is unreliable or inapplicable on very small test intervals with too few
  variants. A small interval is suitable for orchestration only, not for
  claiming production VQSR performance.
- The current six-sample gVCFs were generated from a regional smoke test and
  are not a production whole-genome cohort input.
- GenomicsDBImport is the intended production replacement for CombineGVCFs;
  retain CombineGVCFs only for baseline comparison.
- The final resource bundle must match the exact GRCh38 reference and contig
  naming used by the gVCFs.

## 10. Definition of done

The implementation is complete when:

- validation fails safely on malformed or inconsistent inputs;
- all 23+ intervals can be imported and genotyped through Slurm dependencies;
- raw interval VCFs gather in reference order;
- SNP and INDEL VQSR complete with configured resources;
- the final filtered VCF and index are readable and contain the expected
  samples;
- QC/provenance files identify every input, resource, software version, and
  Slurm job;
- a clean rerun with `-resume` or equivalent markers does not repeat completed
  stages unnecessarily;
- Cannon acceptance logs demonstrate successful jobs with `0:0` exit codes;
- README documentation explains setup, submission, outputs, limitations, and
  the distinction between smoke tests and biological validation.
