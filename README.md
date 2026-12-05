# hcvision-epic100-group4

Action Recognition (AR) and Short-Term Action Anticipation (STA) on EPIC-KITCHENS-100, video modality only.
KU Leuven, R&D Experience: HCVISION 2026–2027, group 4.

## Final solution
Download the checkpoints from the [v1.0 release](https://github.com/MielBreugelmans/hcvision-epic100-group4/releases/tag/v1.0)
and put into `weights/recognition/`:

| Task | Model |
|---|---|
| AR | Late-fusion ensemble of TSM (ResNet-50, SSv2) and VideoMAE-B (SSv2), fully fine-tuned |
| STA | VideoMAE-B (SSv2), fully fine-tuned on the observed segment before the 1 s anticipation gap |

## Repository layout

```
data_prep/       clip extraction from full videos
recognition/     AR training: TSM and VideoMAE scripts, frozen-backbone and TSM pilot notebooks
anticipation/    STA training: ???
ensemble/        late fusion of TSM + VideoMAE logits
results/         configs, training histories and test metrics of every run in the report
weights/         downloaded checkpoints from release and put in here
```

## 1. Installation

Our repository contains both notebooks and Python scripts. The compute-intensive experiments were run on our
institute's supercomputer (VSC, NVIDIA V100) through SLURM. The less demanding experiments, the preliminary TSM
ablation on 2000 samples and the VideoMAE frozen-backbone experiments, were run locally on an Apple silicon
M5 Pro with 24 GB of unified memory.

To set up the Python environment on a UNIX-based system (Linux or macOS):

**1. Install FFmpeg** (needed by `torchcodec` to decode the videos)

```bash
sudo apt install ffmpeg          # Linux (Debian/Ubuntu)
brew install ffmpeg              # macOS
# VSC (in slurm file): module load FFmpeg/4.3.2-GCCcore-10.3.0
```

**2. Create and activate an environment with Python 3.14**

```bash
conda create -n hcvision python=3.14 -y
conda activate hcvision
```

**3. Install PyTorch, then the other packages**

```bash
pip install --upgrade pip

# Linux with an NVIDIA GPU (CUDA 12.6; for other versions see https://pytorch.org/get-started/locally/)
pip install torch==2.14.1 torchvision==0.29.1 torchcodec==0.17.0 --index-url https://download.pytorch.org/whl/cu126

# macOS (Apple silicon, uses the MPS backend)
pip install torch==2.14.1 torchvision==0.29.1 torchcodec==0.17.0

pip install -r requirements.txt
```

**4. Check the installation**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"
```
## 2. Data

TODO: where to get the 640x360 videos, how to run the clip extraction, expected folder layout.

Our split of the training participants (22 train / 5 val / 5 test, seed 42) is in
`data_prep/{train,val,test}_split.csv`. The official test labels are not used anywhere.

## 3. Model weights

TODO: download links (split checkpoints for the report numbers, final checkpoints for the Codabench submission).

## 4. Evaluation

TODO: `evaluate.py`.

## 5. Reproducing the experiments

TODO: one row per experiment in the report → command → folder in `results/`.

## Acknowledgements

- TSM: Lin et al., *TSM: Temporal Shift Module for Efficient Video Understanding*, ICCV 2019 —
  code from https://github.com/mit-han-lab/temporal-shift-module.
- VideoMAE: Tong et al., NeurIPS 2022 — checkpoint `MCG-NJU/videomae-base-finetuned-ssv2` from Hugging Face.
- Generative AI (GitHub Copilot, Claude) was used for parts of the code. If so, it was mentioned with a comment.
