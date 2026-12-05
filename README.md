# hcvision-epic100-group4

Action Recognition (AR) and Short-Term Action Anticipation (STA) on EPIC-KITCHENS-100, video modality only.
KU Leuven, R&D Experience: HCVISION 2026–2027, group 4.

> **Status: work in progress.** Sections marked TODO are still being filled in.

## Final solution

| Task | Model | Weights |
|---|---|---|
| AR | Late-fusion ensemble of TSM (ResNet-50, SSv2) and VideoMAE-B (SSv2), fully fine-tuned | TODO link |
| STA | VideoMAE-B (SSv2), fully fine-tuned on the observed segment before the 1 s anticipation gap | TODO link |

## Repository layout

```
data_prep/       clip extraction from full videos
recognition/     AR training: TSM and VideoMAE scripts, frozen-backbone and TSM pilot notebooks
anticipation/    STA training: ???
ensemble/        late fusion of TSM + VideoMAE logits
results/         configs, training histories and test metrics of every run in the report
third_party/tsm/ TSM code (ops/) from mit-han-lab/temporal-shift-module
weights/         downloaded checkpoints go here (not in git)
```

## 1. Installation

TODO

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
  code in `third_party/tsm/` from https://github.com/mit-han-lab/temporal-shift-module.
- VideoMAE: Tong et al., NeurIPS 2022 — checkpoint `MCG-NJU/videomae-base-finetuned-ssv2` from Hugging Face.
- Generative AI (GitHub Copilot, Claude) was used for parts of the code; TODO: describe where.
