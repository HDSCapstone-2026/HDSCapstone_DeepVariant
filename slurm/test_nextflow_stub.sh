#!/usr/bin/env bash
#SBATCH --job-name=gatk-nf-stub
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/gatk-nf-stub_%j.out
#SBATCH --error=logs/gatk-nf-stub_%j.err

# Validate the Nextflow dependency graph through Slurm without running GATK.
# The generated files are intentional stub artifacts and are not valid VCFs.
set -euo pipefail

: "${SLURM_SUBMIT_DIR:?Submit with sbatch from the Cannon project root}"
: "${NEXTFLOW_WORK_DIR:?Set persistent shared Nextflow work storage}"
cd "$SLURM_SUBMIT_DIR"

module load jdk/21.0.2-fasrc01
export NXF_HOME="${NXF_HOME:-$PWD/.nextflow}"
export NXF_OPTS="${NXF_OPTS:-} -Xmx3g"

run_id="slurm-stub-${SLURM_JOB_ID}"
fixture_dir="$PWD/validation-fixtures/$run_id"
output_dir="$PWD/validation-results/$run_id"
config_file="$fixture_dir/slurm-stub.config"
mkdir -p "$fixture_dir" "$output_dir"

printf '>chr20\nA\n' > "$fixture_dir/ref.fa"
printf 'chr20\t1000\t0\t1\t2\n' > "$fixture_dir/ref.fa.fai"
printf '@SQ\tSN:chr20\tLN:1000\n' > "$fixture_dir/ref.dict"
printf 'sample\tbam\nA\tA.bam\nB\tB.bam\n' > "$fixture_dir/samples.tsv"
printf 'fixture only; stub mode does not read BAM contents\n' > "$fixture_dir/A.bam"
printf 'fixture only\n' > "$fixture_dir/A.bam.bai"
printf 'fixture only; stub mode does not read BAM contents\n' > "$fixture_dir/B.bam"
printf 'fixture only\n' > "$fixture_dir/B.bam.bai"

cat > "$config_file" <<'EOF'
process {
    executor = 'slurm'
    queue = 'shared'
    clusterOptions = '--account=sromerobrufau_lab'
    withLabel: calling { cpus = 1; memory = '1 GB'; time = '5m' }
    withLabel: cohort { cpus = 1; memory = '1 GB'; time = '5m' }
}
singularity.enabled = false
EOF

NF_cram2bam/bin/nextflow run NF_gatk_baseline/gatk_baseline.nf \
    -c "$config_file" -stub-run \
    --reference "$fixture_dir/ref.fa" \
    --samples "$fixture_dir/samples.tsv" \
    --interval chr20:1-100 \
    --outdir "$output_dir" \
    -work-dir "$NEXTFLOW_WORK_DIR/$run_id"

test -s "$output_dir/gvcfs/A.g.vcf.gz"
test -s "$output_dir/gvcfs/B.g.vcf.gz"
test -s "$output_dir/cohort/cohort.raw.vcf.gz"
grep -qx '{"status":"stub"}' "$output_dir/cohort/summary.json"
printf 'NEXTFLOW_SLURM_STUB_SUCCESS\n'
