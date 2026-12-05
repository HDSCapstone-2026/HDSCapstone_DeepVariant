#!/bin/bash
#SBATCH -J dv_setup
#SBATCH -p gpu
#SBATCH -A datasci
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o setup_%j.log
cd "$SLURM_SUBMIT_DIR"
hostname
bash environment_setup_stjude.sh
