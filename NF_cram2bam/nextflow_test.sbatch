#!/bin/bash
#SBATCH -J amanjon_cram_extraction_test		# Job name
#SBATCH -o logs/%x_%j.out                   # Output file name
#SBATCH --mail-type=NONE                    # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --cpus-per-task=2                   # Number of CPU cores per task
#SBATCH --mem=8GB                           # Memory
#SBATCH --time=00:30:00                     # Time limit hrs:min:sec
#SBATCH --error=logs/error_%j.log           # Error output
#SBATCH --array=1

# salloc --partition test --mem-per-cpu 4G --time 00:15:00

# --- SSL cert fix for Singularity/htslib S3 access ---
export SINGULARITYENV_SSL_CERT_FILE=$HOME/certs/ca-bundle.crt
export SINGULARITYENV_CURL_CA_BUNDLE=$HOME/certs/ca-bundle.crt

# load modules
module load jdk/26-fasrc01

echo "Running on: $(hostname)"

# cd <whatever directory this file is in>

nextflow run samtools_test.nf -resume
