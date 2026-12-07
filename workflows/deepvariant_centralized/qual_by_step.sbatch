#!/bin/bash
#SBATCH -J qual_by_step
#SBATCH -p gpu
#SBATCH -A datasci
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=nodegpu303
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o qual_by_step_%j.log
source ~/.bashrc
cd $SLURM_SUBMIT_DIR
T=/lustre_scratch/user_scratch/amanjon/dv/work_newhpc/99/2617d092b04795510c910f8678d02c
DVROOT=/lustre_scratch/user_scratch/amanjon/dv/work_newhpc/99/2617d092b04795510c910f8678d02c/dvzip/runfiles/com_google_deepvariant
OUT=$DV_SCRATCH/training_evaluation_results/run600_longwarm_unpad/qual_dist
apptainer exec --nv -B /research/rgs01,/lustre_scratch --env PYTHONPATH=$DVROOT \
    $DV_SCRATCH/containers/deepvariant_latest-gpu.sif python3 $DV_SCRATCH/src/qual_by_step.py \
    $OUT $T/checkpoints/ema "$T/*_tune.tfrecord-*.gz" $DV_SCRATCH/checkpoints/wes_pretrained/deepvariant.wes.ckpt
