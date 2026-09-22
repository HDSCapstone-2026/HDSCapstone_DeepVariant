# GATK Joint Calling and VQSR

This workflow is the production-oriented companion to `workflows/gatk_centralized`.
It accepts indexed per-sample gVCFs, imports them into interval-sharded
GenomicsDB workspaces, jointly genotypes them, applies SNP and INDEL VQSR, and
publishes a final filtered cohort VCF.

The existing CRAM-to-gVCF centralized baseline is intentionally preserved.
Large gVCFs, GenomicsDB workspaces, and VQSR bundles belong on Cannon storage,
not in Git.

## Configure and run on Cannon

```bash
cd ~/HDSCapstone_DeepVariant/workflows/gatk_joint_vqsr
cp config/config.sh.example config/config.sh
cp config/sample_map.tsv.example config/sample_map.tsv
$EDITOR config/config.sh config/sample_map.tsv
chmod +x scripts/*.sh
CONFIG_FILE="$PWD/config/config.sh" bash scripts/submit_pipeline.sh
```

Set absolute paths for the reference, sample map, interval file, work/results
roots, GATK image, and every VQSR resource in `config/config.sh`. The resource
roles are explicit; do not rely on filenames to imply truth, training, or
known-sites status.

The checked-in example is prefilled with the Cannon paths used for the
six-sample `chr20:1000000-2000000` smoke test. Its VQSR paths intentionally
contain `/TODO/` placeholders because no GRCh38 VQSR resource bundle was
downloaded during the earlier Cannon setup. Replace those paths before running
`00_validate_inputs.sh` or submitting the pipeline. For chromosome-wide runs,
set `INTERVALS` to `config/intervals.tsv` and provide gVCFs covering those
contigs.

The VQSR resource roles follow the Broad definition: truth resources are
high-confidence variants used for training and tranche sensitivity, training
resources contribute to model training but are not treated as truth, and known
sites are used for annotation/stratification without training the model. SNPs
and INDELs are recalibrated separately.

VQSR is not appropriate evidence of production performance for the six-sample,
1 Mb smoke dataset. The Broad guidance says human VQSR generally needs at least
one whole genome or about 30 exomes. The configuration defaults to four
Gaussians for the INDEL model, as recommended in the current GATK resource
guidance, while leaving the SNP override empty. Record any SNP override in the
run plan.

The default tranche levels are 99.5% for SNPs and 99.0% for INDELs. These are
starting points, not universal truth; review the tranche plots and adjust them
for the project's desired sensitivity/specificity tradeoff.

The default annotations are the standard germline set used here. They remain
configurable because annotation distributions are dataset-dependent; omit
`MQ` if it destabilizes the model, and do not add `InbreedingCoeff` for cohorts
with fewer than ten samples.

## Outputs

The final callset is:

```text
RESULTS_ROOT/recalibrated/cohort.vqsr.snp.indel.vcf.gz
RESULTS_ROOT/recalibrated/cohort.vqsr.snp.indel.vcf.gz.tbi
```

Intermediate outputs include interval raw VCFs, SNP/INDEL recalibration files,
`results/qc/input_validation.txt`, `results/qc/run_config.txt`, and
`results/qc/final_stats.txt`.

The six-sample 1 Mb Cannon dataset is suitable for testing orchestration and
file contracts, but is not a production-quality training cohort for VQSR.
