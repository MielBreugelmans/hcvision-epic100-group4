# %% [markdown]
# # Ensemble

# %%
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import pathlib
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchcodec.decoders import VideoDecoder
from torchvision import transforms
from timeit import default_timer as timer
import os
from epic_dataset import EpicKitchensDataset


device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(device)

# if not os.path.exists("/content/EPIC-KITCHENS"):
#     !rsync -ah --info=progress2 \
#     "/content/drive/MyDrive/R&D_Project/EPIC-KITCHENS/" \
#     "/content/EPIC-KITCHENS/"
#     print("Dataset copied")
# else:
#     print("Dataset is already locally available")


RANDOM_STATE = 42
BATCH_SIZE = 6
NUM_WORKERS = 4  # 8 workers per loader ran out of shared memory on the Mac

## All paths are built from ROOT_PATH: change only this line when running somewhere else (e.g. VSC)
ROOT_PATH = Path("/scratch/leuven/393/vsc39388/RD")
train_csv_path = ROOT_PATH / "train_split.csv"
val_csv_path = ROOT_PATH / "val_split.csv"
test_csv_path = ROOT_PATH / "test_split.csv"
coda_test_csv_path = ROOT_PATH / "EPIC_100_test.csv"
df_train = pd.read_csv(train_csv_path)
df_val = pd.read_csv(val_csv_path)
df_test = pd.read_csv(test_csv_path)
df_coda_test = pd.read_csv(coda_test_csv_path)

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE) 

## Final (full-mode) runs: trained on all participants, only used for the Codabench submission.
## Their submission.pt already holds the codatest logits of checkpoint_last.pt, so no extra forward pass is needed.
mae_final_submission = ROOT_PATH / "runs" / "mae_final_full_aug_cosine_ls01_mix_e20" / "submission.pt"
tsm_final_submission = ROOT_PATH / "TSM" / "runs" / "final" / "submission.pt"

## Split runs: never saw the val/test participants, so these are used to compare single models vs ensemble.
## CHECKPOINT = "best": the epoch with the highest val action top-1, the same checkpoint as in the ablation
## tables (test_metrics.json), so the single-model rows of the ensemble table match the other tables.
## CHECKPOINT = "last": the last epoch, the closest proxy for the final (full-mode) runs used on Codabench.
CHECKPOINT = "best"

mae_model_split_ckpt = ROOT_PATH / "runs" / "mae_aug_cosine_ls01_mix_e20" / f"checkpoint_{CHECKPOINT}.pt"
tsm_model_split_ckpt = ROOT_PATH / "TSM" / "runs" / "tsm_split_aug_e15" / f"checkpoint_{CHECKPOINT}.pt"

## Separate output folder per checkpoint choice, so the earlier last-epoch logits and results are not overwritten.
OUT_DIR = ROOT_PATH / "runs" / ("ensemble" if CHECKPOINT == "last" else f"ensemble_{CHECKPOINT}")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# %%
eval_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
])

# %%
data_path = ROOT_PATH / "data"

def make_loader(df):
    dataset = EpicKitchensDataset(annotations_df=df, folder_path=data_path, transform=eval_transform)
    # shuffle=False keeps the rows in df order, so logits of different models line up clip by clip.
    # persistent_workers=False: workers are freed after each pass instead of piling up across loaders.
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                      num_workers=NUM_WORKERS, prefetch_factor=2, persistent_workers=False)

val_dataloader = make_loader(df_val)
test_dataloader = make_loader(df_test)
print(f"val: {len(df_val)} clips, test: {len(df_test)} clips")

# %% [markdown]
# ## Loading the models from their checkpoint

# %% [markdown]
# ### TSM

# %%
from TCM.ops.models import TSN
## Class for own model
class EpicTSM(nn.Module):
    def __init__(self, backbone):
        super().__init__()

        self.backbone = backbone

        self.verb_head = nn.Linear(2048, 97)
        self.noun_head = nn.Linear(2048, 300)

    def forward(self, x):
        features = self.backbone(x)

        verb_logits = self.verb_head(features)
        noun_logits = self.noun_head(features)

        return verb_logits, noun_logits
    

def load_tsm_model(tsm_model_ckpt): 
    foundation_model = TSN(
        num_class=174,   # Something-Something V2 (https://www.qualcomm.com/developer/software/something-something-v-2-dataset)
        num_segments=16,
        modality="RGB",
        base_model="resnet50",
        dropout=0.5,
        is_shift=True, # Enable the Temporal Shift Modules
        causality=False
    )

    ## Loading checkpoint
    PATH_CHECKPOINT = ROOT_PATH / "TSM" / "TCM" / "TSM_somethingv2_RGB_resnet50_shift8_blockres_avg_segment16_e45.pth"
    #PATH_CHECKPOINT = ROOT_PATH / "TCM" / "TSM_kinetics_RGB_resnet50_shift8_blockres_avg_segment16_e50.pth"
    checkpoint = torch.load(
        PATH_CHECKPOINT,
        map_location="cpu"
    )
    state_dict = { ## Fix because checkpoint used DataParallel and we don'
        k.replace("module.", ""): v
        for k, v in checkpoint["state_dict"].items()
    }
    foundation_model.load_state_dict(state_dict)

    # Remove the original fully connected NN
    foundation_model.new_fc = nn.Identity() ## Just a shortcut of the data

    tsm_model = EpicTSM(foundation_model) ## Get our fine-tuning model
    tsm_ckpt = torch.load(tsm_model_ckpt, map_location="cpu")
    tsm_model.load_state_dict(tsm_ckpt["model"])
    print("Loaded epoch", tsm_ckpt["epoch"])
    tsm_model.to(device)
    return tsm_model

# %% [markdown]
# ### Mae

# %%
# Assistance of AI (Copilot and ClaudeAI)

from transformers import VideoMAEModel, TimesformerModel
from transformers import VideoMAEForVideoClassification


# 1. Definieer de Multi-Task Model klasse
class VideoMAEForEpicKitchens(nn.Module):

    def __init__(self, model_name="MCG-NJU/videomae-base-finetuned-ssv2", num_verbs=97, num_nouns=300):
        super().__init__()
        # Laad de VideoMAE backbone (zonder de standaard classificatiekop)
        full = VideoMAEForVideoClassification.from_pretrained("MCG-NJU/videomae-base-finetuned-ssv2")
        self.videomae = full.videomae
        self.fc_norm = full.fc_norm 
        #self.timesformer = TimesformerModel.from_pretrained(model_name)

        hidden_size = self.videomae.config.hidden_size

        # Maak twee aparte lineaire koppen aan voor EPIC-KITCHENS-100
        # self.verb_classifier = mlp_head(768, 97).to(device)
        # self.noun_classifier = mlp_head(768, 300).to(device)
        self.verb_classifier = nn.Linear(hidden_size, num_verbs)
        self.noun_classifier = nn.Linear(hidden_size, num_nouns)

    def forward(self, pixel_values):
        # Haal de features uit de video backbone
        outputs = self.videomae(pixel_values=pixel_values)

        # Pas mean pooling toe over de tijdsas/sequence
        # De backbone returned een feature vector per token/patch
        sequence_output = outputs.last_hidden_state
        pooled_output = sequence_output.mean(dim=1)
        pooled_output = self.fc_norm(pooled_output)

        # Bereken de logits voor zowel werkwoorden als zelfstandige naamwoorden
        verb_logits = self.verb_classifier(pooled_output)
        noun_logits = self.noun_classifier(pooled_output)

        return verb_logits, noun_logits

def load_mae_model(mae_model_ckpt):
    # 2. Initialiseer het model en zet het op je device (bijv. 'cuda' of 'cpu')
    # Pas num_verbs en num_nouns aan op basis van de exacte EPIC-KITCHENS-100 splits die je gebruikt
    mae_model = VideoMAEForEpicKitchens(
        model_name="MCG-NJU/videomae-base-finetuned-ssv2", num_verbs=97, num_nouns=300
    )

    # Bevries de backbone
    # Enkel de verb_classifier en noun_classifier worden getrained
    for param in mae_model.videomae.parameters():
        param.requires_grad = False

    mae_ckpt = torch.load(mae_model_ckpt, map_location="cpu")
    mae_model.load_state_dict(mae_ckpt["model"])
    print("Loaded epoch", mae_ckpt["epoch"])
    model = mae_model.to(device)
    return mae_model


# %% [markdown]
# ### Testing
# Each split model runs once over val and test; the logits are cached as `.npz` in `OUT_DIR`.
# All comparisons (single models, ensembles with different weights) then run on these cached logits in NumPy.

# %%
def dump_logits(model, loader, out_path):
    """Run model over loader and save raw logits + labels. Skips the run if out_path already exists."""
    if out_path.exists():
        print(f"Using cached {out_path.name}")
        return
    model.eval()
    verbs, nouns = [], []
    with torch.inference_mode():
        for batch in tqdm(loader, desc=out_path.stem):
            v, n = model(batch["frames"].to(device))
            verbs.append(v.float().cpu().numpy())
            nouns.append(n.float().cpu().numpy())
    df = loader.dataset.df  # same order as the batches because shuffle=False
    np.savez_compressed(out_path, narration_id=df["narration_id"].to_numpy(str),
                        verb_logits=np.concatenate(verbs), noun_logits=np.concatenate(nouns),
                        verb_label=df["verb_class"].to_numpy(), noun_label=df["noun_class"].to_numpy())
    print(f"Saved {out_path.name}")


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)  # subtract max for numerical stability
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def topk_acc(scores, labels, k):
    topk = np.argsort(-scores, axis=1)[:, :k]
    return (topk == labels[:, None]).any(axis=1).mean()


def metrics(verb_scores, noun_scores, verb_labels, noun_labels):
    """Works on logits or probabilities: only the ranking matters."""
    verb_ok = verb_scores.argmax(1) == verb_labels
    noun_ok = noun_scores.argmax(1) == noun_labels
    return {"verb_top1": verb_ok.mean(), "noun_top1": noun_ok.mean(),
            "action_top1": (verb_ok & noun_ok).mean(),  # primary leaderboard metric
            "verb_top5": topk_acc(verb_scores, verb_labels, 5), "noun_top5": topk_acc(noun_scores, noun_labels, 5)}

# %%
# Dump val + test logits of the split models. Each model is freed afterwards to keep memory low.
# We need the val logits to choose the weight in the ensemble later on
tsm_split_model = load_tsm_model(tsm_model_split_ckpt)
dump_logits(tsm_split_model, val_dataloader, OUT_DIR / "tsm_val_logits.npz")
dump_logits(tsm_split_model, test_dataloader, OUT_DIR / "tsm_test_logits.npz")
del tsm_split_model
torch.mps.empty_cache() if device == "mps" else None

mae_split_model = load_mae_model(mae_model_split_ckpt)
dump_logits(mae_split_model, val_dataloader, OUT_DIR / "mae_val_logits.npz")
dump_logits(mae_split_model, test_dataloader, OUT_DIR / "mae_test_logits.npz")
del mae_split_model
torch.mps.empty_cache() if device == "mps" else None

# %%
def load_probs(split):
    """Softmax probabilities of both models on 'val' or 'test', plus the labels."""
    mae, tsm = np.load(OUT_DIR / f"mae_{split}_logits.npz"), np.load(OUT_DIR / f"tsm_{split}_logits.npz")
    assert (mae["narration_id"] == tsm["narration_id"]).all(), "clips are not in the same order"
    return {"mae_verb": softmax(mae["verb_logits"]), "mae_noun": softmax(mae["noun_logits"]),
            "tsm_verb": softmax(tsm["verb_logits"]), "tsm_noun": softmax(tsm["noun_logits"]),
            "verb_label": mae["verb_label"], "noun_label": mae["noun_label"]}


def fuse(p_mae, p_tsm, w):
    """Combine the class probabilities of VideoMAE and TSM into one ensemble prediction.

    p_mae, p_tsm: arrays of shape [num_clips, num_classes], each row sums to 1.
    w: weight of VideoMAE in [0, 1]; TSM gets the rest.
    Returns an array of the same shape.
    """
    return w*p_mae + (1-w)*p_tsm
    


val, test = load_probs("val"), load_probs("test")

# Choose w_verb and w_noun on the VALIDATION participants by action top-1 (never on test).
grid = np.round(np.arange(0.0, 1.0001, 0.05), 2)
best_action, w_verb, w_noun = -1, None, None
for wv in grid:
    fused_verb = fuse(val["mae_verb"], val["tsm_verb"], wv)
    for wn in grid:
        fused_noun = fuse(val["mae_noun"], val["tsm_noun"], wn)
        action = metrics(fused_verb, fused_noun, val["verb_label"], val["noun_label"])["action_top1"]
        if action > best_action:
            best_action, w_verb, w_noun = action, wv, wn
print(f"Chosen on val: w_verb={w_verb}, w_noun={w_noun} (val action top-1 {best_action:.4f})")

# Report everything on the held-out TEST participants.
d = test
rows = {
    "VideoMAE": metrics(d["mae_verb"], d["mae_noun"], d["verb_label"], d["noun_label"]),
    "TSM": metrics(d["tsm_verb"], d["tsm_noun"], d["verb_label"], d["noun_label"]),
    "Ensemble w=0.5": metrics(fuse(d["mae_verb"], d["tsm_verb"], 0.5), fuse(d["mae_noun"], d["tsm_noun"], 0.5),
                              d["verb_label"], d["noun_label"]),
    f"Ensemble tuned": metrics(fuse(d["mae_verb"], d["tsm_verb"], w_verb), fuse(d["mae_noun"], d["tsm_noun"], w_noun),
                               d["verb_label"], d["noun_label"]),
}
results = pd.DataFrame(rows).T * 100
results.to_csv(OUT_DIR / "test_comparison.csv")
results.round(2)

# %% [markdown]
# ### Submission
# Fuses the codatest logits that the final (full-mode) runs already wrote to their `submission.pt`,
# with the weights chosen on val above.

# %%
mae_sub = torch.load(mae_final_submission, weights_only=False)
tsm_sub = torch.load(tsm_final_submission, weights_only=False)
assert [p["narration_id"] for p in mae_sub] == [p["narration_id"] for p in tsm_sub], "submissions not aligned"

ar_predictions = []
for m, t in zip(mae_sub, tsm_sub):
    ar_predictions.append({
        "narration_id": m["narration_id"],
        # [None] adds a batch dimension so softmax/fuse get shape [1, num_classes]; [0] removes it again.
        "verb_output": fuse(softmax(m["verb_output"][None]), softmax(t["verb_output"][None]), w_verb)[0].astype(np.float32),
        "noun_output": fuse(softmax(m["noun_output"][None]), softmax(t["noun_output"][None]), w_noun)[0].astype(np.float32),
    })

run_dir = OUT_DIR / f"ens_mae_cosine_ls01_mix_e20_tsm_aug_e15_wv{w_verb:.2f}_wn{w_noun:.2f}"
run_dir.mkdir(parents=True, exist_ok=True)
torch.save(ar_predictions, run_dir / "submission.pt")
print(f"Wrote {len(ar_predictions)} predictions to {run_dir / 'submission.pt'}")



