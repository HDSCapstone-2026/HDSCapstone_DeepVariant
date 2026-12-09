#!/bin/bash
#SBATCH -J deepvariant_central_test         # Job name
#SBATCH -o logs/%x_%j.out                   # Output file name
#SBATCH --mail-type=NONE                    # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --partition=test                    # partition name (CHANGE TO: <gpu_h200> for full data)
#SBATCH --cpus-per-task=1                   # Number of CPU cores per task (for slurm only)
#SBATCH --mem=4GB                           # Memory (for slurm only)
#SBATCH --time=02:30:00                     # Time limit hrs:min:sec
#SBATCH --error=logs/error_%j.log           # Error output

# ---- CONFIGS BELOW ARE NOT NECESSARY; ORCHESTRATION COMPLETED BY NEXTFLOW -----------------------------------
# #SBATCH --gpus=nvidia_a100-sxm4-40gb:1      # GPU type : total GPUs (CHANGE TO: <nvidia_h200> for full data)
# #SBATCH --array=1
# salloc --partition test --mem-per-cpu 4G --time 00:15:00

# --- SSL cert fix for Singularity/htslib S3 access ---
export SINGULARITYENV_SSL_CERT_FILE=$HOME/certs/ca-bundle.crt
export SINGULARITYENV_CURL_CA_BUNDLE=$HOME/certs/ca-bundle.crt

# load modules
module load jdk/26-fasrc01

echo "Running on: $(hostname)"

# cd <whatever directory this file is in>

# wes_cohort = FASRC WES inputs; run600 = experiment settings (listed last so it overrides)
nextflow run dv_wes_pipeline.nf -profile wes_cohort,run600 -resume
