#!/bin/bash
#SBATCH -J dv_wes_head
#SBATCH -p gpu
#SBATCH -A datasci
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 3-00:00:00
#SBATCH -o head_%j.log

source ~/.bashrc                       # Java 17 (NXF_JAVA_HOME), DV_SCRATCH, DV_WORK, PATH to nextflow
export NXF_OPTS="-Xms1g -Xmx6g"
cd "$SLURM_SUBMIT_DIR"
echo "java: $($NXF_JAVA_HOME/bin/java -version 2>&1 | head -1)  work: $DV_WORK"

export SBATCH_ACCOUNT=datasci     # every task job is submitted with -A datasci
nextflow run dv_wes_pipeline.nf \
    -profile newhpc,unpad \
    -resume a4253dfe-c9c2-4772-ad73-7df1d0fe83df \
    -with-trace trace_longwarm_unpad_2.txt \
    -with-report report_longwarm_unpad_2.html
