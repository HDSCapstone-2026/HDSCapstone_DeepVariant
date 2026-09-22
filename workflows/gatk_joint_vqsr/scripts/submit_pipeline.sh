#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/lib.sh"
for v in ACCOUNT PARTITION REFERENCE SAMPLE_MAP INTERVALS WORK_ROOT RESULTS_ROOT GATK_IMAGE; do require_var "$v"; done
mkdir -p "$WORK_ROOT" "$RESULTS_ROOT" "$ROOT/logs"
"$SCRIPT_DIR/00_validate_inputs.sh"
N="$(interval_count)"
[[ "$N" -gt 0 ]] || { echo "No intervals configured" >&2; exit 1; }
ARRAY="0-$((N - 1))"
COMMON=(--account "$ACCOUNT" --partition "$PARTITION" --export="ALL,CONFIG_FILE=$CONFIG_FILE")
IMPORT_JOB="$(sbatch --parsable "${COMMON[@]}" --array="$ARRAY" --cpus-per-task="$CPUS_IMPORT" --mem="${MEM_IMPORT_GB}G" --time="$TIME_IMPORT" "$SCRIPT_DIR/01_genomicsdbimport.sbatch")"
GENOTYPE_JOB="$(sbatch --parsable "${COMMON[@]}" --dependency="afterok:$IMPORT_JOB" --array="$ARRAY" --cpus-per-task="$CPUS_GENOTYPE" --mem="${MEM_GENOTYPE_GB}G" --time="$TIME_GENOTYPE" "$SCRIPT_DIR/02_genotype_gvcfs.sbatch")"
GATHER_JOB="$(sbatch --parsable "${COMMON[@]}" --dependency="afterok:$GENOTYPE_JOB" --mem="${MEM_GENOTYPE_GB}G" --time="$TIME_GENOTYPE" "$SCRIPT_DIR/03_gather_raw_vcfs.sbatch")"
SNP_JOB="$(sbatch --parsable "${COMMON[@]}" --dependency="afterok:$GATHER_JOB" --mem="${MEM_VQSR_GB}G" --time="$TIME_VQSR" "$SCRIPT_DIR/04_vqsr_snp.sbatch")"
INDEL_JOB="$(sbatch --parsable "${COMMON[@]}" --dependency="afterok:$SNP_JOB" --mem="${MEM_VQSR_GB}G" --time="$TIME_VQSR" "$SCRIPT_DIR/05_vqsr_indel.sbatch")"
QC_JOB="$(sbatch --parsable "${COMMON[@]}" --dependency="afterok:$INDEL_JOB" --mem="8G" --time="01:00:00" "$SCRIPT_DIR/06_qc.sbatch")"
printf 'import=%s\ngenotype=%s\ngather=%s\nsnp_vqsr=%s\nindel_vqsr=%s\nqc=%s\n' "$IMPORT_JOB" "$GENOTYPE_JOB" "$GATHER_JOB" "$SNP_JOB" "$INDEL_JOB" "$QC_JOB"
