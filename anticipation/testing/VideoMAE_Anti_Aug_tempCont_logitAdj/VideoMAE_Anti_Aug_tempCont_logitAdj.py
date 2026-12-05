# %%
# Combinatie van VideoMAE_Anti_Aug_tempCont.py en VideoMAE_Anti_Aug_logitAdj.py:
#   - tempCont: 6 s context = 3 vensters van 2 s (16 frames), elk door VideoMAE, samengevat door een GRU
#   - logitAdj: logit-adjusted cross-entropy (+ tau * log(prior) tijdens training) tegen de long tail
# Train op de train-split, model selectie op de val-split (MT5R), evaluatie op de unseen test-split.
import multiprocessing as mp
mp.set_start_method("fork", force=True)
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms
from timeit import default_timer as timer
from contextlib import nullcontext
from epic_dataset import EpicKitchensDataset
from torchmetrics.classification import MulticlassRecall
from transformers import VideoMAEForVideoClassification

def autocast(device):
    """float16 mixed precision on CUDA (V100 tensor cores); plain float32 on MPS/CPU."""
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(device)

RANDOM_STATE = 42
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

NAME = "VideoMAE_Anti_Aug_tempCont_logitAdj"
## All paths are built from ROOT_PATH: change only this line when running somewhere else (e.g. locally)
ROOT_PATH = Path("/scratch/leuven/394/vsc39405/RD")
DATA_ROOT = ROOT_PATH / "data_anticipation_long"  # 48-frame clips (6 s, eindigend 1 s voor de actie)
NUM_VERBS, NUM_NOUNS = 97, 300
NUM_WINDOWS = 3     # 3 vensters van 2 s -> 6 s context
WINDOW_FRAMES = 16  # VideoMAE verwacht 16 frames per venster
BATCH_SIZE = 2      # 2 clips * 3 vensters = 6 vensters door de backbone
ACCUM_STEPS = 3     # effectieve batch size 2 * 3 = 6
NUM_WORKERS = 4
EPOCHS = 10
TAU = 1.0           # sterkte van de logit adjustment (0 = gewone CE)

df_all = pd.read_csv(ROOT_PATH / "EPIC_100_train.csv")

# %% [markdown]
# ## Split per participant (zelfde split als de andere scripts)
# 70% train (22 participanten), 15% validatie (5), 15% unseen test (5)

# %%
participants = np.unique(df_all["participant_id"])
np.random.seed(RANDOM_STATE)
random_indices = np.random.permutation(32)
train_p = participants[random_indices[:22]]
val_p = participants[random_indices[22:27]]
test_p = participants[random_indices[27:32]]

df_train = df_all[df_all["participant_id"].isin(train_p)].reset_index(drop=True)
df_val = df_all[df_all["participant_id"].isin(val_p)].reset_index(drop=True)
df_test = df_all[df_all["participant_id"].isin(test_p)].reset_index(drop=True)
print(f"Train {len(df_train)} | val {len(df_val)} | test {len(df_test)} segmenten")

# %%
# filter de clips die niet zijn meegenomen eruit
def keep_existing(df, root):
    exists = df.apply(lambda r: (root / r["participant_id"] / r["video_id"] / f"{r['narration_id']}.mp4").exists(), axis=1)
    print(f"{(~exists).sum()} van {len(df)} clips ontbreken, worden overgeslagen")
    return df[exists].reset_index(drop=True)

df_train = keep_existing(df_train, DATA_ROOT)
df_val = keep_existing(df_val, DATA_ROOT)
df_test = keep_existing(df_test, DATA_ROOT)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(size=224, scale=(0.3, 1.0), ratio=(0.75, 1.333), antialias=True),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = EpicKitchensDataset(df_train, folder_path=DATA_ROOT, transform=train_transform)
val_dataset = EpicKitchensDataset(df_val, folder_path=DATA_ROOT, transform=eval_transform)
test_dataset = EpicKitchensDataset(df_test, folder_path=DATA_ROOT, transform=eval_transform)

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              persistent_workers=True, prefetch_factor=2, num_workers=NUM_WORKERS)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            persistent_workers=True, prefetch_factor=2, num_workers=NUM_WORKERS)
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# %% [markdown]
# ## Logit adjustment
# Prior enkel uit de TRAIN-split (nooit uit val/test). Bij validatie/test worden de gewone logits gebruikt.

# %%
def log_prior(labels, num_classes):
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float() + 1  # +1 tegen log(0)
    return torch.log(counts / counts.sum()).to(device)

verb_log_prior = log_prior(df_train["verb_class"].values, NUM_VERBS)
noun_log_prior = log_prior(df_train["noun_class"].values, NUM_NOUNS)

# %% [markdown]
# ## Model: VideoMAE per venster + GRU over de vensters

# %%
class VideoMAEForEpicKitchens(nn.Module):
    def __init__(self, model_name="MCG-NJU/videomae-base-finetuned-ssv2", num_verbs=97, num_nouns=300):
        super().__init__()
        full = VideoMAEForVideoClassification.from_pretrained(model_name)
        self.videomae = full.videomae
        self.fc_norm = full.fc_norm
        hidden_size = self.videomae.config.hidden_size
        self.verb_classifier = nn.Linear(hidden_size, num_verbs)
        self.noun_classifier = nn.Linear(hidden_size, num_nouns)


class VideoMAEMultiWindow(nn.Module):
    def __init__(self, base, num_windows, window_frames):
        super().__init__()
        self.num_windows = num_windows
        self.window_frames = window_frames
        self.videomae = base.videomae
        self.fc_norm = base.fc_norm
        self.verb_classifier = base.verb_classifier
        self.noun_classifier = base.noun_classifier
        hidden_size = self.videomae.config.hidden_size
        self.temporal = nn.GRU(hidden_size, hidden_size, batch_first=True)

    def forward(self, pixel_values):
        # pixel_values: (B, K*T, C, H, W)
        B, KT = pixel_values.shape[:2]
        K, T = self.num_windows, self.window_frames
        if KT != K * T:
            raise ValueError(f"Clip heeft {KT} frames, verwacht {K}*{T}={K*T}. Klopt NUM_FRAMES in de prep?")
        windows = pixel_values.reshape(B * K, T, *pixel_values.shape[2:])
        features = self.videomae(pixel_values=windows).last_hidden_state.mean(dim=1)
        features = self.fc_norm(features).view(B, K, -1)  # venster 0 = oudste, venster K-1 = dichtst bij de actie
        _, hidden = self.temporal(features)
        context = hidden[-1]
        return self.verb_classifier(context), self.noun_classifier(context)


base_model = VideoMAEForEpicKitchens(num_verbs=NUM_VERBS, num_nouns=NUM_NOUNS)
model = VideoMAEMultiWindow(base_model, NUM_WINDOWS, WINDOW_FRAMES).to(device)
print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

# %% [markdown]
# ## Training + validatie

# %%
verb_recall5 = MulticlassRecall(num_classes=NUM_VERBS, top_k=5, average=None).to(device)
noun_recall5 = MulticlassRecall(num_classes=NUM_NOUNS, top_k=5, average=None).to(device)

def mean_over_present(per_class_recall, metric):
    present = (metric.tp + metric.fn) > 0  # enkel klassen die in de set voorkomen
    return per_class_recall[present].mean().item()

def topk_correct(logits, target, k):
    predictions = logits.topk(k, dim=1).indices
    return (predictions == target.unsqueeze(1)).any(dim=1).sum().item()

def evaluate(dataloader, dataset):
    """Gewone logits (zonder logit adjustment), zoals bij de andere scripts."""
    model.eval()
    total_loss = total_v = total_n = 0.0
    v1 = n1 = v5 = n5 = 0
    verb_recall5.reset()
    noun_recall5.reset()
    with torch.inference_mode():
        for batch in dataloader:
            x = batch["frames"].to(device)
            y_verb = batch["verb_label"].to(device)
            y_noun = batch["noun_label"].to(device)
            with autocast(device):
                verb_logits, noun_logits = model(x)
                v_loss = verb_loss_fn(verb_logits, y_verb)
                n_loss = noun_loss_fn(noun_logits, y_noun)
            total_loss += (v_loss + n_loss).item() * x.size(0)
            total_v += v_loss.item() * x.size(0)
            total_n += n_loss.item() * x.size(0)
            v1 += topk_correct(verb_logits, y_verb, 1)
            n1 += topk_correct(noun_logits, y_noun, 1)
            v5 += topk_correct(verb_logits, y_verb, 5)
            n5 += topk_correct(noun_logits, y_noun, 5)
            verb_recall5.update(verb_logits, y_verb)
            noun_recall5.update(noun_logits, y_noun)
    n = len(dataset)
    return {
        "loss": total_loss / n, "verb_loss": total_v / n, "noun_loss": total_n / n,
        "verb_top1": v1 / n, "noun_top1": n1 / n, "verb_top5": v5 / n, "noun_top5": n5 / n,
        "verb_mt5r": mean_over_present(verb_recall5.compute(), verb_recall5),
        "noun_mt5r": mean_over_present(noun_recall5.compute(), noun_recall5),
    }

verb_loss_fn = nn.CrossEntropyLoss()
noun_loss_fn = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-2)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

history = {"train_loss": [], "val_loss": [], "val_verb_top1": [], "val_noun_top1": [],
           "val_verb_top5": [], "val_noun_top5": [], "val_verb_mt5r": [], "val_noun_mt5r": [],
           "train_verb_loss": [], "train_noun_loss": [], "val_verb_loss": [], "val_noun_loss": []}

BEST_MODEL_PATH = ROOT_PATH / f"best_{NAME}.pt"
best_score = -1.0
best_epoch = -1

train_time_start = timer()
for epoch in range(EPOCHS):
    model.train()
    train_loss = train_verb_loss = train_noun_loss = 0.0
    optimizer.zero_grad()
    pbar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{EPOCHS}", mininterval=30)  # mininterval: log-bestand niet laten ontploffen
    for step, batch in enumerate(pbar):
        x = batch["frames"].to(device)
        y_verb = batch["verb_label"].to(device)
        y_noun = batch["noun_label"].to(device)

        with autocast(device):
            verb_logits, noun_logits = model(x)
            # logit-adjusted loss: + tau * log(prior) enkel tijdens training
            v_loss = verb_loss_fn(verb_logits + TAU * verb_log_prior, y_verb)
            n_loss = noun_loss_fn(noun_logits + TAU * noun_log_prior, y_noun)
            loss = v_loss + n_loss

        # Gradient accumulation: loss delen door ACCUM_STEPS zodat de opgetelde gradient een gemiddelde is
        scaler.scale(loss / ACCUM_STEPS).backward()
        if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_dataloader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        train_loss += loss.item() * x.size(0)
        train_verb_loss += v_loss.item() * x.size(0)
        train_noun_loss += n_loss.item() * x.size(0)
        pbar.set_postfix(loss=f"{loss.item():.3f}")
    n = len(train_dataset)
    train_loss, train_verb_loss, train_noun_loss = train_loss / n, train_verb_loss / n, train_noun_loss / n

    val = evaluate(val_dataloader, val_dataset)
    for k, v in zip(history, [train_loss, val["loss"], val["verb_top1"], val["noun_top1"], val["verb_top5"],
                              val["noun_top5"], val["verb_mt5r"], val["noun_mt5r"], train_verb_loss,
                              train_noun_loss, val["verb_loss"], val["noun_loss"]]):
        history[k].append(v)

    # Beste model opslaan op basis van de gemiddelde MT5R (officiële metric voor anticipation)
    score = (val["verb_mt5r"] + val["noun_mt5r"]) / 2
    if score > best_score:
        best_score = score
        best_epoch = epoch
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"Nieuw beste model (epoch {epoch}, MT5R {score:.3f}) opgeslagen in {BEST_MODEL_PATH}")

    print(f"Epoch {epoch} | train loss {train_loss:.4f} | val loss {val['loss']:.4f} | "
          f"verb top1/top5 {val['verb_top1']:.3f}/{val['verb_top5']:.3f} | "
          f"noun top1/top5 {val['noun_top1']:.3f}/{val['noun_top5']:.3f} | "
          f"MT5R verb/noun {val['verb_mt5r']:.3f}/{val['noun_mt5r']:.3f}")
    torch.save(history, ROOT_PATH / f"history_{NAME}.pt")  # na elk epoch, zodat een timeout niet alles kost

print(f"Train time on {device}: {timer() - train_time_start:.3f} seconds")
print(f"Beste epoch: {best_epoch} met gemiddelde MT5R {best_score:.3f}")

# %% [markdown]
# ## Plots van de training

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.plot(history["train_verb_loss"], label="Train verb")
plt.plot(history["val_verb_loss"], label="Val verb")
plt.plot(history["train_noun_loss"], label="Train noun")
plt.plot(history["val_noun_loss"], label="Val noun")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"Train vs Validation Loss per Epoch ({NAME})")
plt.legend()
plt.grid(True)
plt.savefig(ROOT_PATH / f"loss_curve_{NAME}.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history["val_verb_top1"], label="Verb Top 1")
plt.plot(history["val_noun_top1"], label="Noun Top 1")
plt.plot(history["val_verb_top5"], label="Verb Top 5")
plt.plot(history["val_noun_top5"], label="Noun Top 5")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"Validation Accuracy per Epoch ({NAME})")
plt.legend()
plt.grid(True)
plt.savefig(ROOT_PATH / f"accuracy_curve_{NAME}.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history["val_verb_mt5r"], label="Verb MT5R")
plt.plot(history["val_noun_mt5r"], label="Noun MT5R")
plt.axvline(best_epoch, color="grey", linestyle="--", label=f"Beste epoch ({best_epoch})")
plt.xlabel("Epoch")
plt.ylabel("Mean Top-5 Recall")
plt.title(f"Validation MT5R per Epoch ({NAME})")
plt.legend()
plt.grid(True)
plt.savefig(ROOT_PATH / f"mt5r_curve_{NAME}.png", dpi=150)
plt.close()

# %% [markdown]
# ## Test op de unseen participanten (beste model volgens val MT5R)

# %%
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
test = evaluate(test_dataloader, test_dataset)
test_results = {"test_loss": test["loss"], **{k: v for k, v in test.items() if k not in ("loss", "verb_loss", "noun_loss")},
                "best_epoch": best_epoch}

print(f"Test loss: {test_results['test_loss']:.4f}")
print(f"Test verb top-1 accuracy: {test_results['verb_top1']:.2%}")
print(f"Test noun top-1 accuracy: {test_results['noun_top1']:.2%}")
print(f"Test verb top-5 accuracy: {test_results['verb_top5']:.2%}")
print(f"Test noun top-5 accuracy: {test_results['noun_top5']:.2%}")
print(f"Test verb MT5R: {test_results['verb_mt5r']:.2%}")
print(f"Test noun MT5R: {test_results['noun_mt5r']:.2%}")

torch.save(test_results, ROOT_PATH / f"test_{NAME}.pt")
