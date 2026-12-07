# hcvision-epic100-group4

Action Recognition (AR) and Short-Term Action Anticipation (STA) on EPIC-KITCHENS-100, video modality only.
KU Leuven, [R&D Experience: HCVISION 2026–2027](https://onderwijsaanbod.kuleuven.be/syllabi/e/T4EHC2), group 4.

## Final solution

| Task | Model | Checkpoints ([v1.0 release](https://github.com/MielBreugelmans/hcvision-epic100-group4/releases/tag/v1.0)) |
|---|---|---|
| AR | Late-fusion ensemble of TSM (ResNet-50, SSv2) and VideoMAE-B (SSv2), fully fine-tuned; verb and noun probabilities are averaged with weights 0.80 / 0.75 for VideoMAE | `tsm_final.pt`, `videomae_final.pt` |
| STA | VideoMAE-B (SSv2), fully fine-tuned on the 6 s observed before the 1 s anticipation gap, split into 3 windows of 2 s whose features are combined by a GRU (multi-window) | `final_VideoMAE_Anti_Aug_tempCont.pt` |

Download the AR checkpoints into `weights/recognition/` and the STA checkpoints into `weights/anticipation/`, in a
subfolder with the same name as the script that made them (e.g.
`weights/anticipation/full_training/VideoMAE_Anti_Aug_tempCont_FULL/final_VideoMAE_Anti_Aug_tempCont.pt`).
All final checkpoints were trained on all training data; see section 3 for how they were made. The release also
contains the `best_*.pt` checkpoints of the STA runs Aug. + LA, Aug. + MW, Aug. + MW + LA and Extra aug. + MW on our
split (section 3.2).

## Repository layout

```
EPIC_100_train.csv, EPIC_100_test.csv   annotations (section 2.1)
train_split.csv, val_split.csv, test_split.csv   our participant split
epic_dataset.py   PyTorch dataset that reads the extracted clips
data_prep/        clip extraction from the full videos
recognition/
  TSM/            TSM training script and notebook; TCM/ holds the TSM model code
  VideoMAE/       VideoMAE training script and frozen-backbone notebook
  ensemble/       late fusion of TSM + VideoMAE
anticipation/     STA training: full_training/ (final models), testing/ (runs on our split)
results/          configs, training histories and test metrics of every run in the report
weights/          put the downloaded checkpoints here
runs/             created by the training scripts: outputs of new runs (not in git)
```

The scripts are run from the repository root. Open the notebooks from the folder they are in
(Jupyter's working directory must be the notebook's folder): they find the repository root from there.

## 1. Installation

Our repository contains both notebooks and Python scripts. The compute-intensive experiments were run on our
institute's supercomputer (VSC, NVIDIA V100) through SLURM; the `.slurm` files next to the scripts are the job
scripts we used there. The less demanding experiments, the preliminary TSM ablation on 2000 samples and the VideoMAE
frozen-backbone experiments, were run locally on an Apple silicon M5 Pro with 24 GB of unified memory.

To set up the Python environment on a UNIX-based system (Linux or macOS):

**1. Install FFmpeg** (needed by `torchcodec` to decode the videos)

```bash
sudo apt install ffmpeg          # Linux (Debian/Ubuntu)
brew install ffmpeg              # macOS
# VSC (in the slurm file): module load FFmpeg/4.3.2-GCCcore-10.3.0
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

**5. Pre-trained weights that are downloaded separately**

- TSM: download `TSM_somethingv2_RGB_resnet50_shift8_blockres_avg_segment16_e45.pth` (and, for the preliminary
  experiments, `TSM_kinetics_RGB_resnet50_shift8_blockres_avg_segment16_e50.pth`) from
  https://github.com/mit-han-lab/temporal-shift-module and put them in `recognition/TSM/TCM/`.
- VideoMAE: `MCG-NJU/videomae-base-finetuned-ssv2` is downloaded automatically from Hugging Face on the first run.
- The TSM code also downloads the ImageNet ResNet-50 weights from torchvision on the first run; they are
  overwritten by the Something-Something V2 checkpoint.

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
download scripts (https://github.com/epic-kitchens/epic-kitchens-download-scripts), including the videos of the
test set, and downscale them. The provided videos have the following properties:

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

The models do not read the full videos but short clips, one per annotated segment. Open the notebooks from the
`data_prep/` folder, set `video_dir` to the folder with the 640x360 videos and run all cells:

| Notebook | Task | Frames per clip | Sampled from |
|---|---|---|---|
| `Data_loading_prep.ipynb` | AR | 16 | uniformly between the start and stop time of the segment |
| `Data_loading_prep_anticipation.ipynb` | STA | 48 | uniformly over the 6 s that end 1 s before the action starts (shorter at the start of a video) |
| `Data_loading_prep_anticipation.ipynb` with `NUM_FRAMES = 16`, `observation_time = 2` and `output_dir = REPO_ROOT / "data_anticipation"` | STA, single-window models (No aug., Aug., Aug. + LA) | 16 | uniformly over the 2 s that end 1 s before the action starts |

For STA no frame from the 1 s anticipation gap or from the action itself is used. Actions that start within the
first second of a video get no clip. Clips are extracted in parallel with `dask`. Clips that already exist are
skipped, so an interrupted run can be restarted. Output, in the repository root:

```
data/<participant_id>/<video_id>/<narration_id>.mp4                       AR, train/val/test participants
data/codatest/<participant_id>/<video_id>/<narration_id>.mp4              AR, Codabench test set
data_anticipation_long/<participant_id>/<video_id>/<narration_id>.mp4     STA
data_anticipation_long/codatest/...                                       STA, Codabench test set
data_anticipation/...                                                     STA 16-frame clips (single-window models), same layout
```

The training scripts read the annotation csv's and `data/` from `--root`, which defaults to the repository root.
On a cluster, copy the csv's and `data/` to a scratch disk and pass that folder with `--root`.

## 3. Reproducing the experiments

### 3.1 Action recognition

Both training scripts have two modes. `--mode split` trains on our train participants, keeps the epoch with the best
action top-1 on val and scores it on our test participants. `--mode full` trains on all training data for a fixed
number of epochs and writes `submission.pt` for Codabench. A run writes its checkpoints, `config.json`,
`history.json` and (split mode) `test_metrics.json` to `runs/<run-name>/`; ours are in `results/` (without the
checkpoints). The exact arguments of every run are in its `config.json`.

#### 3.1.1 TSM

```bash
python recognition/TSM/train_TSM_vsc.py --mode split --run-name <run> ...
```

| Experiment (report) | Arguments | Results in `results/recognition/TSM/` |
|---|---|---|
| No augmentation, 10 ep. | `--mode split --epochs 10 --no-augment` | `tsm_split_noaug_e10` |
| Augmentation, 10 ep. | `--mode split --epochs 10` | `tsm_split_aug_e10` |
| Augmentation, 15 ep. | `--mode split --epochs 15` | `tsm_split_aug_e15` |
| Final model (Codabench) | `--mode full --epochs 15` | `tsm_final_full_aug_e15` |

**Preliminary experiments** use `recognition/TSM/Train_TSM.ipynb` on a subset of 2000 segments (`SUBSET_SIZE = 2000`), 2 epochs, batch size 6, no augmentation, AdamW (weight decay 0.01) with a head learning rate of 1e-3, verb weight 1 and gradient clipping at 1.0. The notebook is set to the baseline row; for the other rows change:

| Row | Checkpoint (cell *Foundation model*) | `TRAIN_LAYER3_RESNET` | `LR_BACKBONE` | `NOUN_W` |
|---|---|---|---|---|
| SSv2, layer4 + heads (baseline) | SSv2 | `False` | `1e-5` | `2.0` |
| SSv2, layer3 + layer4 + heads | SSv2 | `True` | `1e-5` | `2.0` |
| Kinetics, layer4 + heads | Kinetics | `False` | `1e-5` | `2.0` |
| Kinetics, layer3 + layer4 + heads | Kinetics | `True` | `1e-5` | `2.0` |
| Noun weight 1 | SSv2 | `False` | `1e-5` | `1.0` |
| Noun weight 3 | SSv2 | `False` | `1e-5` | `3.0` |
| Backbone LR 3e-5, noun weight 1 | SSv2 | `False` | `3e-5` | `1.0` |
| Backbone LR 3e-5, noun weight 2 | SSv2 | `False` | `3e-5` | `2.0` |

For Kinetics, use the commented `PATH_CHECKPOINT` line.

#### 3.1.2 VideoMAE

```bash
python recognition/VideoMAE/train_VideoMAE_vsc.py --mode split --run-name <run> ...
```

**Fine-tuning ablation** (10 epochs)

| Configuration | Arguments | Results in `results/recognition/VideoMAE/` |
|---|---|---|
| Baseline (no aug.) | `--epochs 10 --no-augment` | `mae_full_split_noaug_e10` |
| + Aug. | `--epochs 10` | `mae_full_split_aug_e10` |
| + Aug. + Cosine | `--epochs 10 --cosine` | `mae_full_split_aug_cosine` |
| + Aug. + LS 0.1 | `--epochs 10 --label-smoothing 0.1` | `mae_full_split_aug_ls01` |
| + Aug. + LD 0.75 | `--epochs 10 --layer-decay 0.75` | `mae_full_split_aug_ld075` |
| + Aug. + Cosine + LS 0.1 | `--epochs 10 --cosine --label-smoothing 0.1` | `mae_full_split_aug_cosine_ls01` |
| + Aug. + Cosine + LS 0.1 + LD 0.75 | `--epochs 10 --cosine --label-smoothing 0.1 --layer-decay 0.75` | `mae_full_split_aug_cosine_ls01_ld075` |

**Mixup / CutMix and longer training** (on top of Aug. + Cosine + LS 0.1)

| Configuration | Arguments | Results |
|---|---|---|
| 20 epochs | `--epochs 20 --cosine --label-smoothing 0.1` | `mae_aug_cosine_ls01_e20` |
| + Mixup | `--epochs 10 --cosine --label-smoothing 0.1 --mixup 0.8` | `mae_aug_cosine_ls01_mixup` |
| + Mixup + CutMix | `--epochs 10 --cosine --label-smoothing 0.1 --mixup 0.8 --cutmix 1.0` | `mae_aug_cosine_ls01_mix` |
| + Mixup + CutMix, 20 epochs | `--epochs 20 --cosine --label-smoothing 0.1 --mixup 0.8 --cutmix 1.0` | `mae_aug_cosine_ls01_mix_e20` |

**Final models for Codabench** 

| Configuration | Arguments | Results |
|---|---|---|
| Aug., 8 epochs | `--mode full --epochs 8` | `mae_final_full_aug_e8` |
| Aug. + Cosine + LS 0.1 | `--mode full --epochs 10 --cosine --label-smoothing 0.1` | `mae_final_full_aug_cosine_ls01` |
| Aug. + Cosine + LS 0.1 + Mixup + CutMix, 20 epochs (**used in the final ensemble**) | `--mode full --epochs 20 --cosine --label-smoothing 0.1 --mixup 0.8 --cutmix 1.0` | `mae_final_full_aug_cosine_ls01_mix_e20` |

**Frozen backbone**

This experiment uses `recognition/VideoMAE/VideoMAE_SSv2.ipynb`. The notebook extracts the features of the frozen
backbone once (cached in `features/`) and then trains only two linear heads on them, `nn.Linear(768, 97)` for verbs and `nn.Linear(768, 300)` for nouns, for 50 epochs. The last part of the notebook retrains the heads on all training data and writes the Codabench submission to `runs/mae_frozen_final_full/`.

#### 3.1.3 Ensemble

`recognition/ensemble/ensemble.ipynb` (open it from `recognition/ensemble/`):

1. runs the split-mode TSM (`tsm_split_aug_e15`) and VideoMAE (`mae_aug_cosine_ls01_mix_e20`) models over our val
   and test participants and caches their logits;
2. chooses the fusion weights for verb and noun on val (grid search over 0–1 in steps of 0.05, by action top-1) and
   reports the single models and the ensembles on test (`test_comparison.csv`);
3. fuses the codatest logits in the `submission.pt` of the two final (full-mode) runs into the final submission.

It expects the checkpoints and submissions of these four runs in `results/recognition/` (the paths are set in the first code cell). Our outputs are in`results/recognition/ensemble/ens_mae_cosine_ls01_mix_e20_tsm_e15_wv0.80_wn0.75/`.

### 3.2 Short-term action anticipation

All STA models are VideoMAE-B (SSv2) with a verb and a noun head, fully fine-tuned with AdamW (lr 1e-4, weight
decay 0.01), batch size 6 (for the multi-window models 2 clips with 3 gradient-accumulation steps), without a
learning-rate scheduler. Each experiment has its own script and SLURM job
script in `anticipation/`:

- `anticipation/testing/<experiment>/`: trains on our train participants for 10 epochs (30 for Extra aug.), keeps
  the epoch with the best mean top-5 recall (MT5R, average of verb and noun) on val and scores it on our test participants. Writes
  `best_<experiment>.pt`, `history_<experiment>.pt` and `test_<experiment>.pt`.
- `anticipation/full_training/<experiment>/`: trains on all training data for a fixed number of epochs (environment
  variable `EPOCHS` in the `_FULL` scripts) and writes `final_<experiment>.pt` and the Codabench submission. The
  `_FULL` scripts also write the zip for Codabench; set `AR_SUBMISSION` to the AR `submission.pt` to include it.

The scripts do not take command-line arguments: set `ROOT_PATH` at the top of the script to the folder that holds the
annotation csv's and the clips (all outputs are written there too) and run `python <script>.py`, or submit the
`.slurm` file. The `_FULL` scripts read the number of epochs from the environment variable `EPOCHS` (default 10),
so pass it when you start them, e.g.

```bash
sbatch --export=ALL,EPOCHS=8 VideoMAE_Anti_Aug_tempCont_FULL.slurm   # on the VSC
EPOCHS=8 python VideoMAE_Anti_Aug_tempCont_FULL.py                    # locally
```

The single-window models read 16-frame clips from `<ROOT_PATH>/data_anticipation/`; the multi-window (MW) models read
the 48-frame clips from `<ROOT_PATH>/data_anticipation_long/` (section 2.3) and feed them as 3 windows of 16 frames.

| Experiment (report) | Script | Results in `results/anticipation/VideoMAE/` |
|---|---|---|
| No aug. | `full_training/VideoMAE_Anti_NoAug` (split part of the script) | `anti_split_noaug_e10` |
| Aug. | `full_training/VideoMAE_Anti_Aug` (split part of the script) | `anti_split_aug_e10` |
| Aug. + LA (logit adjustment, τ = 1) | `testing/VideoMAE_Anti_Aug_logitAdj` | `anti_split_aug_logitadj_e10` |
| Aug. + MW (3 × 2 s windows + GRU) | `testing/VideoMAE_Anti_Aug_tempCont` | `anti_split_aug_tempcont_e10` |
| Aug. + MW + LA | `testing/VideoMAE_Anti_Aug_tempCont_logitAdj` | `anti_split_aug_tempcont_logitadj_e10` |
| Extra aug. (Mixup + CutMix + LS 0.1) + MW, 30 epochs planned, 28 completed | `testing/VideoMAE_Anti_ExtraAug_tempCont` | `anti_split_extraaug_tempcont_e30` |

In `VideoMAE_Anti_NoAug.py` and `VideoMAE_Anti_Aug.py` the split run is the commented-out part of the script;
uncomment it to reproduce these two rows. For No aug. only this split run was used: the full-training part of
`VideoMAE_Anti_NoAug.py` was not used for any result (it reads the AR clips in `data/` and saves no `final_*.pt`).
The Extra aug. + MW run stopped during its 29th epoch because of an input/output error of the cluster's scratch disk
while reading a clip. The best checkpoint up to then (epoch 18, counted from 0; val MT5R 9.9 %) is kept in the
release, but this run has no test evaluation and its results come from the SLURM log only. Because its val MT5R
stays below that of Aug. + MW (12.5 %), it was not trained on all data for Codabench.

`results/anticipation/VideoMAE/test_comparison.csv` and `val_mt5r_comparison.csv` collect the test metrics and the
val MT5R per epoch of all runs. The `config.json`, `history.json` and `test_metrics.json` in `results/anticipation/`
were made from the `history_*.pt` and `test_*.pt` files and, where available, the SLURM logs (`.out`, copied next to them) of each run.

**Final models for Codabench**

| Configuration | Script | Results |
|---|---|---|
| Aug. + LA, 3 epochs | `full_training/VideoMAE_Anti_Aug_logitAdj_FULL` (`EPOCHS=3`) | `anti_final_full_aug_logitadj_e3` |
| Aug. + MW, 8 epochs (**final STA model**) | `full_training/VideoMAE_Anti_Aug_tempCont_FULL` (`EPOCHS=8`) | `anti_final_full_aug_tempcont_e8` |



## Acknowledgements

- TSM: Lin et al., *TSM: Temporal Shift Module for Efficient Video Understanding*, ICCV 2019 —
  code in `recognition/TSM/TCM/` from https://github.com/mit-han-lab/temporal-shift-module.
- VideoMAE: Tong et al., NeurIPS 2022 — checkpoint `MCG-NJU/videomae-base-finetuned-ssv2` from Hugging Face.
- Generative AI (GitHub Copilot, Claude Opus 5.5) was used for parts of the code; where this is the case, it is marked with a comment in the code.
