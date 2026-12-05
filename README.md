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

### 2.1 Annotations

The annotation files were provided by the course and are included in the repository root:

| File | Content |
|---|---|
| `EPIC_100_train.csv` | all labelled training segments (67,217) |
| `EPIC_100_test.csv` | the hidden test set used on Codabench (9,668 segments, no labels) |
| `train_split.csv`, `val_split.csv`, `test_split.csv` | our split of the training participants: 22 train / 5 val / 5 test, seed 42 |

All model selection is done on our val participants and all reported test numbers are on our test participants.
The official test labels are not used anywhere.

### 2.2 Videos

We used the EPIC-KITCHENS-100 videos downscaled to 640x360, which the course organizers provided internally;
this version is not publicly available. To rebuild it, download the original videos with the official
download scripts (https://github.com/epic-kitchens/epic-kitchens-download-scripts), including the videos of the test set, and downscale them. The provided videos have the following properties:

| Property     | Value                                                                  |
| ------------ | ---------------------------------------------------------------------- |
| Resolution   | 640 x 360 (16:9)                                                       |
| Video codec  | H.264, variable bitrate (0.5–1.1 Mbit/s in the videos we checked)       |
| Frame rate   | unchanged from the original (59.94 fps, 50 fps for the P37 recordings)  |
| Colour space | ITU-R BT.709                                                           |
| Audio        | AAC stereo, 48 kHz (not used: our models are video-only)               |

Expected layout:

```
EPIC-KITCHENS/
  P01/
    P01_01.MP4
    P01_02.MP4
    ...
  P02/
    ...
```

### 2.3 Clip extraction

The models do not read the full videos but short clips, one per annotated segment. Open the notebooks from the`data_prep/` folder, set `video_dir` to the folder with the 640x360 videos and run all cells:

| Notebook | Task | Frames per clip | Sampled from |
|---|---|---|---|
| `Data_loading_prep.ipynb` | AR | 16 | uniformly between the start and stop time of the segment |
| `Data_loading_prep_anticipation.ipynb` | STA | 48 | uniformly over the 6 s that end 1 s before the action starts (shorter at the start of a video) |

For STA no frame from the 1 s anticipation gap or from the action itself is used. Actions that start within the
first second of a video get no clip. Clips are extracted in parallel with `dask`. Clips that already exist are
skipped, so an interrupted run can be restarted. Output:

```
data/<participant_id>/<video_id>/<narration_id>.mp4                       AR, train/val/test participants
data/codatest/<participant_id>/<video_id>/<narration_id>.mp4              AR, Codabench test set
data_anticipation_long/<participant_id>/<video_id>/<narration_id>.mp4     STA
data_anticipation_long/codatest/...                                       STA, Codabench test set
```

The training scripts read the annotations and the clips from the folder given with `--root`, which must contain `EPIC_100_train.csv`, `EPIC_100_test.csv` and `data/`: pass `--root` pointing to the repository root, or to a copy of these files on a scratch disk on a cluster.

## 3. Reproducing the experiments

### 3.1 Action recognition

#### 3.1.1 TSM

| Experiment (report)                          | How to run                                                   | Results                                           |
| -------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------- |
| Pilot experiments on 2000 segments (Table 8) | `recognition/TSM/Train_TSM.ipynb`, set `SUBSET = 2000`, `EPOCHS = 2` | not stored                                        |
| No augmentation, 10 ep. (Table 1)            | `python recognition/TSM/train_TSM_vsc.py --root XXX --mode split --run-name tsm_split_noaug_e10 --epochs 10 --no-augment` | `results/recognition/TSM/tsm_split_noaug_e10/`    |
| Augmentation, 10 ep. (Table 1)               | `python recognition/TSM/train_TSM_vsc.py --root XXX --mode split --run-name tsm_split_aug_e10 --epochs 10` | `results/recognition/TSM/tsm_split_aug_e10/`      |
| Augmentation, 15 ep. (Table 1)               | `python recognition/TSM/train_TSM_vsc.py --root XXX --mode split --run-name tsm_split_aug_e15 --epochs 15` | `results/recognition/TSM/tsm_split_aug_e15/`      |
| Final model (Codabench) (Table )             | `python recognition/TSM/train_TSM_vsc.py --root XXX --mode full --run-name tsm_final_full_aug_e15 --epochs 15` | `results/recognition/TSM/tsm_final_full_aug_e15/` |

#### 3.1.2 VideoMAE

All fine-tuning runs use `recognition/VideoMAE/train_VideoMAE_vsc.py`, run from the repository root.
Every command below starts with

```bash
python recognition/VideoMAE/train_VideoMAE_vsc.py --root XXX --mode split --run-name <run> ...
```

The backbone (`MCG-NJU/videomae-base-finetuned-ssv2`) is downloaded from Hugging Face on the first run.
`--mode split` trains on our train participants, keeps the best epoch on val and scores it on our test
participants (`test_metrics.json`). `--mode full` trains on all training data and writes `submission.pt` for Codabench.
The exact arguments of every run are in `config.json` in its results folder.

**Fine-tuning ablation** (10 epochs, Table *videomae_ablation*)

| Configuration                      | Arguments                                                    | Results in `results/recognition/VideoMAE/` |
| ---------------------------------- | ------------------------------------------------------------ | ------------------------------------------ |
| Baseline (no aug.)                 | `--epochs 10 --no-augment`                                   | `mae_full_split_noaug_e10`                 |
| + Aug.                             | `--epochs 10`                                                | `mae_full_split_aug_e10`                   |
| + Aug. + Cosine                    | `--epochs 10 --cosine`                                       | `mae_full_split_aug_cosine`                |
| + Aug. + LS 0.1                    | `--epochs 10 --label-smoothing 0.1`                          | `mae_full_split_aug_ls01`                  |
| + Aug. + LD 0.75                   | `--epochs 10 --layer-decay 0.75`                             | `mae_full_split_aug_ld075`                 |
| + Aug. + Cosine + LS 0.1           | `--epochs 10 --cosine --label-smoothing 0.1`                 | `mae_full_split_aug_cosine_ls01`           |
| + Aug. + Cosine + LS 0.1 + LD 0.75 | `--epochs 10 --cosine --label-smoothing 0.1 --layer-decay 0.75` | `mae_full_split_aug_cosine_ls01_ld075`     |

**Mixup / CutMix and longer training** (on top of Aug. + Cosine + LS 0.1)

| Configuration               | Arguments                                                    | Results                       |
| --------------------------- | ------------------------------------------------------------ | ----------------------------- |
| 20 epochs                   | `--epochs 20 --cosine --label-smoothing 0.1`                 | `mae_aug_cosine_ls01_e20`     |
| + Mixup                     | `--epochs 10 --cosine --label-smoothing 0.1 --mixup 0.8`     | `mae_aug_cosine_ls01_mixup`   |
| + Mixup + CutMix            | `--epochs 10 --cosine --label-smoothing 0.1 --mixup 0.8 --cutmix 1.0` | `mae_aug_cosine_ls01_mix`     |
| + Mixup + CutMix, 20 epochs | `--epochs 20 --cosine --label-smoothing 0.1 --mixup 0.8 --cutmix 1.0` | `mae_aug_cosine_ls01_mix_e20` |

**Final models for Codabench** (`--mode full`, Table *codabench*)

| Configuration                                                | Arguments                                                    | Results                                  |
| ------------------------------------------------------------ | ------------------------------------------------------------ | ---------------------------------------- |
| Aug., 8 epochs                                               | `--mode full --epochs 8`                                     | `mae_final_full_aug_e8`                  |
| Aug. + Cosine + LS 0.1                                       | `--mode full --epochs 10 --cosine --label-smoothing 0.1`     | `mae_final_full_aug_cosine_ls01`         |
| Aug. + Cosine + LS 0.1 + Mixup + CutMix, 20 epochs (**used in the final ensemble**) | `--mode full --epochs 20 --cosine --label-smoothing 0.1 --mixup 0.8 --cutmix 1.0` | `mae_final_full_aug_cosine_ls01_mix_e20` |

**Frozen backbone** (Tables *videomae_frozen_heads* and *videomae_frozen_vs_finetune*)

These experiments use `recognition/VideoMAE/VideoMAE_SSv2.ipynb`. The notebook extracts the features of the frozen backbone once and then trains only the verb and noun heads on them (50 epochs).

## Acknowledgements

- TSM: Lin et al., *TSM: Temporal Shift Module for Efficient Video Understanding*, ICCV 2019 —
  code from https://github.com/mit-han-lab/temporal-shift-module.
- VideoMAE: Tong et al., NeurIPS 2022 — checkpoint `MCG-NJU/videomae-base-finetuned-ssv2` from Hugging Face.
- Generative AI (GitHub Copilot, Claude Opus 5.5) was used for parts of the code. If so, it was mentioned with a comment.
