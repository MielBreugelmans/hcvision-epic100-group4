# %%
# Finale run voor VideoMAE_Anti_ExtraAug_tempCont:
#   1. trainen op ALLE trainingsdata (train + val + unseen participanten = volledige EPIC_100_train.csv)
#   2. voorspellen op de Codabench test-set en een submissie maken
# Zelfde instellingen als VideoMAE_Anti_ExtraAug_tempCont.py (3 vensters van 16 frames + GRU, fp16,
# AdamW lr 1e-4, batch 2 met gradient accumulation 3) met alle augmentatie: RandomResizedCrop + flip,
# Mixup (0.8) / CutMix (1.0) en label smoothing 0.1.
# Er is geen validatieset meer: vast aantal epochs (standaard 10, aan te passen met env-variabele EPOCHS).
import multiprocessing as mp
mp.set_start_method("fork", force=True)
import os
import zipfile
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms, tv_tensors
from torchvision.transforms import v2
from timeit import default_timer as timer
from contextlib import nullcontext
from epic_dataset import EpicKitchensDataset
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

NAME = "VideoMAE_Anti_ExtraAug_tempCont"
ROOT_PATH = Path("/scratch/leuven/394/vsc39405/RD")
DATA_ROOT = ROOT_PATH / "data_anticipation_long"  # 48-frame clips (6 s); train- en codatest-clips in dezelfde map
NUM_VERBS, NUM_NOUNS = 97, 300
NUM_WINDOWS = 3 # 3 vensters van 2 s -> 6 s context
WINDOW_FRAMES = 16 # VideoMAE verwacht 16 frames per venster
BATCH_SIZE = 2
ACCUM_STEPS = 3 # effectieve batch size 2 * 3 = 6
NUM_WORKERS = 4

# Extra augmentatie zoals in de VideoMAE fine-tuning recipe (Table 10); enkel tijdens training
MIXUP_ALPHA = 0.8        # 0 = uit
CUTMIX_ALPHA = 1.0       # 0 = uit
MIXUP_PROB = 1.0         # fractie van de trainingsbatches die gemixt worden
MIXUP_SWITCH_PROB = 0.5  # als beide aan staan: kans op CutMix i.p.v. mixup per batch
LABEL_SMOOTHING = 0.1    # enkel op de trainingsloss

df_full = pd.read_csv(ROOT_PATH / "EPIC_100_train.csv")
df_coda = pd.read_csv(ROOT_PATH / "EPIC_100_test.csv")

# %% [markdown]
# ## Aantal epochs
# Vast aantal (zelfde als de val-run), onafhankelijk van test_<NAME>.pt. Overschrijven kan met de env-variabele EPOCHS.

# %%
EPOCHS = int(os.environ.get("EPOCHS", 10))
print(f"Trainen voor {EPOCHS} epochs")

# %% [markdown]
# ## Data

# %%
def clip_exists(df, root):
    return df.apply(lambda r: (root / r["participant_id"] / r["video_id"] / f"{r['narration_id']}.mp4").exists(), axis=1)

# Codabench-clips (48 frames): in DATA_ROOT/codatest of rechtstreeks in DATA_ROOT
candidates = [DATA_ROOT / "codatest", DATA_ROOT]
found = [(root, clip_exists(df_coda, root)) for root in candidates]
for root, ex in found:
    print(f"Codabench in {root}: {ex.sum()} van {len(df_coda)} clips gevonden")
CODA_ROOT, coda_exists = max(found, key=lambda t: t[1].sum())
if coda_exists.mean() < 0.9:
    print(f"WAARSCHUWING: slechts {coda_exists.sum()}/{len(df_coda)} Codabench-clips gevonden. "
          "De ontbrekende krijgen de class prior als voorspelling; de submissie wordt toch gemaakt.")

train_exists = clip_exists(df_full, DATA_ROOT)
print(f"Train: {(~train_exists).sum()} van {len(df_full)} clips ontbreken, worden overgeslagen")
df_full = df_full[train_exists].reset_index(drop=True)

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

train_dataset = EpicKitchensDataset(df_full, folder_path=DATA_ROOT, transform=train_transform)
train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              persistent_workers=True, prefetch_factor=2, num_workers=NUM_WORKERS)

df_coda_present = df_coda[coda_exists].reset_index(drop=True)
submission_dataset = EpicKitchensDataset(df_coda_present, folder_path=CODA_ROOT, transform=eval_transform, submission=True)
submission_dataloader = DataLoader(submission_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# %% [markdown]
# ## Mixup / CutMix

# %%
def build_mixer():
    """torchvision MixUp/CutMix, of None als beide uit staan.

    Verb en noun moeten met dezelfde partner en dezelfde lambda gemixt worden, maar de transforms nemen
    1 label-tensor. Daarom wordt elk (verb, noun)-paar gecodeerd als 1 klasse verb * NUM_NOUNS + noun;
    het zachte label dat terugkomt wordt in mix_batch weer opgesplitst.
    """
    num_classes = NUM_VERBS * NUM_NOUNS
    mixup = v2.MixUp(alpha=MIXUP_ALPHA, num_classes=num_classes) if MIXUP_ALPHA > 0 else None
    cutmix = v2.CutMix(alpha=CUTMIX_ALPHA, num_classes=num_classes) if CUTMIX_ALPHA > 0 else None
    if mixup and cutmix:
        return v2.RandomChoice([mixup, cutmix], p=[1 - MIXUP_SWITCH_PROB, MIXUP_SWITCH_PROB])
    return mixup or cutmix

def mix_batch(mixer, x, y_verb, y_noun):
    """Mix een trainingsbatch x [B, K*T, C, H, W]. Targets: indices (niet gemixt) of kansen [B, klassen] (gemixt)."""
    if mixer is None or np.random.rand() >= MIXUP_PROB:
        return x, y_verb, y_noun
    # Als tv_tensors.Video: CutMix-box op (H, W), dus dezelfde box in elk frame en elk venster
    x, y_soft = mixer(tv_tensors.Video(x), y_verb * NUM_NOUNS + y_noun)
    y_soft = y_soft.view(-1, NUM_VERBS, NUM_NOUNS)
    return x.as_subclass(torch.Tensor), y_soft.sum(2), y_soft.sum(1)

mixer = build_mixer()
print(f"mixup {MIXUP_ALPHA}, cutmix {CUTMIX_ALPHA}, label smoothing {LABEL_SMOOTHING}" + (" (mix uit)" if mixer is None else ""))

# %% [markdown]
# ## Model (vers geïnitialiseerd, zelfde architectuur als de val-run)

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

# %% [markdown]
# ## Training

# %%
verb_loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
noun_loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-2)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

FINAL_MODEL_PATH = ROOT_PATH / f"final_{NAME}.pt"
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
        x, y_verb, y_noun = mix_batch(mixer, x, y_verb, y_noun)  # Mixup/CutMix

        with autocast(device):
            verb_logits, noun_logits = model(x)
        # Loss in float32 (zachte targets van mixup/cutmix + label smoothing)
        v_loss = verb_loss_fn(verb_logits.float(), y_verb)
        n_loss = noun_loss_fn(noun_logits.float(), y_noun)
        loss = v_loss + n_loss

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
    print(f"Epoch {epoch} | train loss {train_loss/n:.4f} (verb {train_verb_loss/n:.4f}, noun {train_noun_loss/n:.4f})")
    torch.save(model.state_dict(), FINAL_MODEL_PATH)  # na elk epoch, zodat een timeout niet alles kost
print(f"Train time on {device}: {timer() - train_time_start:.1f} seconds")
print(f"Model opgeslagen in {FINAL_MODEL_PATH}")

# %% [markdown]
# ## Voorspellingen op de Codabench test-set
# Clips die niet bestaan (actie start < 1 s na het begin van de video -> geen observatievenster)
# krijgen de class prior (klassefrequentie in de trainingsdata) als voorspelling,
# want Codabench wil voor elk segment een voorspelling.

# %%
def log_prior(labels, num_classes):
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float() + 1
    return torch.log(counts / counts.sum()).numpy().astype(np.float32)

verb_log_prior = log_prior(df_full["verb_class"].values, NUM_VERBS)
noun_log_prior = log_prior(df_full["noun_class"].values, NUM_NOUNS)

model.eval()
ar_predictions = []
with torch.inference_mode():
    for batch in tqdm(submission_dataloader):
        x = batch["frames"].to(device)
        with autocast(device):
            verb_logits, noun_logits = model(x)
        verb_logits = verb_logits.float().cpu()
        noun_logits = noun_logits.float().cpu()
        for i, nid in enumerate(batch["narration_id"]):
            ar_predictions.append({"narration_id": nid,
                                   "verb_output": verb_logits[i].numpy().astype(np.float32),
                                   "noun_output": noun_logits[i].numpy().astype(np.float32)})

for nid in df_coda.loc[~coda_exists, "narration_id"]:
    ar_predictions.append({"narration_id": str(nid),
                           "verb_output": verb_log_prior,
                           "noun_output": noun_log_prior})

assert len(ar_predictions) == len(df_coda), (len(ar_predictions), len(df_coda))
torch.save(ar_predictions, ROOT_PATH / f"submission_{NAME}.pt")
print(f"{len(ar_predictions)} voorspellingen opgeslagen in {ROOT_PATH / f'submission_{NAME}.pt'}")

# %% [markdown]
# ## Zip voor Codabench (cursus-formaat)
# De zip bevat aan de root:
#   - submission_sta.pt : deze STA-voorspellingen (lijst van dicts: narration_id, verb_output (97), noun_output (300))
#   - submission.pt     : de AR-voorspellingen (van het action recognition model), indien gevonden
# Pad naar het AR-bestand: env-variabele AR_SUBMISSION, standaard ROOT_PATH / "submission.pt".

# %%
# Controles die Codabench ook doet: geen dubbele/ontbrekende IDs, juiste vormen, enkel eindige waarden
ids = [p["narration_id"] for p in ar_predictions]
assert len(set(ids)) == len(ids), "Dubbele narration_ids"
assert set(ids) == set(df_coda["narration_id"].astype(str)), "IDs komen niet overeen met EPIC_100_test.csv"
for p in ar_predictions:
    assert p["verb_output"].shape == (NUM_VERBS,) and p["noun_output"].shape == (NUM_NOUNS,), p["narration_id"]
    assert np.isfinite(p["verb_output"]).all() and np.isfinite(p["noun_output"]).all(), p["narration_id"]

AR_SUBMISSION = Path(os.environ.get("AR_SUBMISSION", ROOT_PATH / "submission.pt"))
zip_path = ROOT_PATH / f"submission_{NAME}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ROOT_PATH / f"submission_{NAME}.pt", arcname="submission_sta.pt")
    if AR_SUBMISSION.exists():
        z.write(AR_SUBMISSION, arcname="submission.pt")
        print(f"AR-voorspellingen toegevoegd uit {AR_SUBMISSION}")
    else:
        print(f"WAARSCHUWING: {AR_SUBMISSION} niet gevonden, de zip bevat enkel submission_sta.pt. "
              "Voeg submission.pt (AR) zelf toe vóór het uploaden.")
print(f"Codabench-submissie: {zip_path}")
