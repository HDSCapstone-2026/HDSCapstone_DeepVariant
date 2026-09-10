#!/usr/bin/env bash
#SBATCH --job-name=gatk-baseline-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=gatk-baseline-%j.out
#SBATCH --error=gatk-baseline-%j.err

set -euo pipefail
# Submit from the repository root; load versioned GATK, samtools and Python
# modules (or activate your environment) before sbatch --export=ALL.
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository root}"
: "${REFERENCE:?Set REFERENCE to an indexed FASTA}"
: "${SAMPLES:?Set SAMPLES to the sample TSV}"
: "${INTERVAL:?Set INTERVAL to contig:start-end}"
: "${OUTPUT:?Set OUTPUT to a NEW results directory}"

python3 workflows/gatk/run_baseline.py \
    --reference "$REFERENCE" \
    --samples "$SAMPLES" \
    --interval "$INTERVAL" \
    --output "$OUTPUT" \
    --threads "${SLURM_CPUS_PER_TASK:-4}" \
    --java-memory-gb "${JAVA_MEMORY_GB:-12}"
