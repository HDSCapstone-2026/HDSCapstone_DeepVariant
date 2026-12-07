#!/bin/bash
#SBATCH -J filter_unpad
#SBATCH -p gpu
#SBATCH -A datasci
#SBATCH -c 64
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o filter_unpad_%j.log
# Keeps only the padded examples whose variant start lies inside the UNPADDED
# targets -> $DV_WORK/examples_unpad (same file names). Safe to resubmit: files
# already finished (.done marker) are skipped.

source ~/.bashrc
cd "$SLURM_SUBMIT_DIR"
PY="$(dirname "$DV_CONDA_SH")/../../bin/python3"     # Miniforge python (3.x, no extra packages needed)
BED=training_config/unpad_filter.bed                    # made in step 1 of the guide

"$PY" -u src/filter_examples_bed.py \
    --bed "$BED" \
    --in_dir "$DV_SCRATCH/examples_stjude" \
    --out_dir "$DV_WORK/examples_unpad" \
    --jobs 60 --level 3
