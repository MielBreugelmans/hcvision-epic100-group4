#!/bin/bash -l
#SBATCH --job-name=VideoMAE_Anti_ExtraAug_tempCont_FULL
#SBATCH --output=logs/VideoMAE_Anti_ExtraAug_tempCont_FULL%j.out
#SBATCH --error=logs/VideoMAE_Anti_ExtraAug_tempCont_FULL%j.err
#SBATCH --clusters=wice
#SBATCH --partition=gpu_v100
#SBATCH --account=lp_edu_rdlab
#SBATCH --nodes=1
#SBATCH --time=2-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

module purge
module load FFmpeg/4.3.2-GCCcore-10.3.0
module load Python/3.14.2-GCCcore-15.2.0
source "$VSC_DATA/venvs/RD/bin/activate"

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

mkdir -p logs

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# Standaard 10 epochs. Zelf kiezen: export EPOCHS=5
python VideoMAE_Anti_ExtraAug_tempCont_FULL.py
