#!/usr/bin/env bash
#SBATCH --job-name=cd-qe-xcode
#SBATCH --partition=parallel
#SBATCH --account=pclancy3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/qe-crosscode-%j.out
#SBATCH --error=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/logs/qe-crosscode-%j.err

set -euo pipefail
CAMPAIGN_ROOT=/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load qe/7.3.1-cpu
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export QE_TMP_DIR="$CAMPAIGN_ROOT/qe/crosscode_q0/qe_tmp"
mkdir -p "$QE_TMP_DIR"
cd "$CAMPAIGN_ROOT/qe/crosscode_q0"
srun --mpi=pmix -n "$SLURM_NTASKS" pw.x -in qe_crosscode_q0.in > qe_crosscode_q0.out
grep -E "!    total energy|Total force|total magnetization|JOB DONE" qe_crosscode_q0.out | tail -n 20
