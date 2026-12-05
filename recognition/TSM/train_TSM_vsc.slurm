#!/bin/bash -l
#SBATCH --job-name=train_TSM
#SBATCH --output=logs/train_TSM_%j.out
#SBATCH --error=logs/train_TSM_%j.err
#SBATCH --clusters=wice
#SBATCH --partition=gpu_v100
#SBATCH --account=lp_edu_rdlab
#SBATCH --nodes=1
#SBATCH --time=1-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

# Submit from the project root (the folder with train_TSM_vsc.py, data/ and TCM/):
#   sbatch train_TSM_vsc.slurm                                   -> augmented run with validation
#   sbatch train_TSM_vsc.slurm --run-name baseline --no-augment  -> baseline without augmentation
#   sbatch train_TSM_vsc.slurm --mode full --run-name final --epochs 8
# Arguments given after the file name replace the defaults below.

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

mkdir -p logs

source /data/leuven/393/vsc39388/venvs/rd/bin/activate

module load FFmpeg/4.3.2-GCCcore-10.3.0

echo "Python:"
python --version

echo "Torch:"
python -c "import torch; print(torch.__version__)"

echo "CUDA:"
python -c "import torch; print(torch.cuda.is_available())"

echo "TorchCodec:"
python -c "import torchcodec; print(torchcodec.__version__)"

if [ "$#" -eq 0 ]; then
    set -- --mode split --run-name aug --epochs 10
fi

# One DataLoader worker per CPU (the main process mostly waits on the GPU); a --num-workers you pass yourself still wins.
python -u train_TSM_vsc.py --num-workers "$SLURM_CPUS_PER_TASK" "$@"