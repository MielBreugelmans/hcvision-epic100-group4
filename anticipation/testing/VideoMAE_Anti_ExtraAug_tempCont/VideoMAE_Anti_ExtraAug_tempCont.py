# %%
import multiprocessing as mp
mp.set_start_method("fork", force=True)
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import pathlib
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as F
from torchvision import transforms, tv_tensors
from torchvision.transforms import v2
from torchcodec.decoders import VideoDecoder
from timeit import default_timer as timer
import os
from epic_dataset import EpicKitchensDataset
from torchmetrics.classification import MulticlassRecall

from contextlib import nullcontext

def autocast(device):
    """float16 mixed precision on CUDA (V100 tensor cores); plain float32 on MPS/CPU."""
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


print(device)


RANDOM_STATE = 42
## All paths are built from ROOT_PATH: change only this line when running somewhere else (e.g. locally)
ROOT_PATH = Path("/scratch/leuven/394/vsc39405/RD")
train_csv_path = ROOT_PATH / "EPIC_100_train.csv"
test_csv_path = ROOT_PATH / "EPIC_100_test.csv"
df_train = pd.read_csv(train_csv_path)
df_coda_test = pd.read_csv(test_csv_path)

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# %% [markdown]
# ## Make the dataset for training
# What we want is that the train loop goes through the annotations and calls the frames for that annotation. To make this work we first have to add the path of the video to the csv.
# ### 1. Splitting the dataset
# We need to split the train data into a training set, a validation set and an unseen set.
# <br>
# We need to split per participant because then we can trully measure the generelisation to new participants (and that we don't have if we split per video -> data leakage)

# %% [markdown]
# #### Split the participants
# There are 32 participants in the training set. Like seen below participants 18, 32, 33, 34 and 36 are missing, so there are not 37 participants.
# <br>
# We only need to group the training data, for the test data we will just do inference based on the "narration_id"

# %% [markdown]
# #### First get all the unique participants

# %%
np.random.seed(RANDOM_STATE)
train_participants = np.unique(df_train["participant_id"]) # this returns a numpy array
print(train_participants)
print(type(train_participants))

# %% [markdown]
# #### Then we need to group the data per participant
# We will get a list of dataframes, with each a different participant

# %%
grouped_data = []

for participant in train_participants:
    participant_df = df_train[df_train["participant_id"] == participant]
    grouped_data.append(participant_df)

print(type(grouped_data))
print(type(grouped_data[0]))
print(len(grouped_data))

# %% [markdown]
# #### Split in train, validation and unseen set
# - 70% train (~22 participants)
# - 15% validation (~5 participants)
# - 15% unseen (~5 participants)

# %% [markdown]
# Get the indices:

# %%
np.random.seed(RANDOM_STATE)
random_indices = np.random.permutation(32)
print(random_indices)
train_indices = random_indices[:22]
val_indices = random_indices[22:27]
unseen_indices = random_indices[27:32]
print(train_indices.shape)
print(val_indices.shape)
print(unseen_indices.shape)

# %% [markdown]
# Get data with the indices:

# %%
train_groups  = [grouped_data[i] for i in train_indices]
val_groups    = [grouped_data[i] for i in val_indices]
unseen_groups = [grouped_data[i] for i in unseen_indices]

# %%
df_train = pd.concat(train_groups, ignore_index=True) # ignore index is so that the index start at 0
#df_train.to_csv("train_split.csv", index=False)

df_val = pd.concat(val_groups, ignore_index=True)
#df_val.to_csv("val_split.csv", index=False)

df_test = pd.concat(unseen_groups, ignore_index=True)
#df_test.to_csv("test_split.csv", index=False)

# %% [markdown]
# ## Model loading
# Het volledige model wordt niet tijdens elke trainingsepoch uitgevoerd. Om de training te versnellen, wordt het model opgesplitst in 2 delen. Eerst berekent de bevroren VideoMAE-backbone 1 keer de featurevectoren van alle videoclips. Vervolgens worden tijdens de training alleen de verb- en noun-classifiers op deze vooraf berekende features uitgevoerd.

# %% [markdown]
# To change from VideoMAE to TimeSformer
# - NUM_FRAMES = 8
# 
# In model loading:
# - self.timesformer everywhere
# - model_name
# 
# In def extract:
# - model.timesformer.eval()
# - normalisatie (mean and std)
# - out
# 
# **To use kinetics finetuned fill in below two time model_name="MCG-NJU/videomae-base-finetuned-kinetics"**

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


# 2. Initialiseer het model en zet het op je device (bijv. 'cuda' of 'cpu')
# Pas num_verbs en num_nouns aan op basis van de exacte EPIC-KITCHENS-100 splits die je gebruikt
base_model = VideoMAEForEpicKitchens(
    model_name="MCG-NJU/videomae-base-finetuned-ssv2", num_verbs=97, num_nouns=300
)

# 3. Meer temporele context: meerdere opeenvolgende vensters
# made with Claude AI
# Elke clip bevat NUM_WINDOWS * WINDOW_FRAMES frames (bv. 6 s video, 48 frames, eindigend 1 s voor de actie).
# De clip wordt opgesplitst in NUM_WINDOWS vensters van 2 s (16 frames). Elk venster gaat apart door VideoMAE,
# daarna vat een GRU de feature-vectoren samen in chronologische volgorde (de volgorde van wat er gebeurde is informatief).
NUM_WINDOWS = 3     # aantal vensters van 2 s -> 6 s context in totaal
WINDOW_FRAMES = 16  # frames per venster (VideoMAE verwacht 16 frames)

class VideoMAEMultiWindow(nn.Module):

    def __init__(self, base, num_windows, window_frames):
        super().__init__()
        self.num_windows = num_windows
        self.window_frames = window_frames
        # Dezelfde backbone en classificatiekoppen als het gewone model
        self.videomae = base.videomae
        self.fc_norm = base.fc_norm
        self.verb_classifier = base.verb_classifier
        self.noun_classifier = base.noun_classifier

        hidden_size = self.videomae.config.hidden_size
        # GRU over de vensters: de laatste hidden state vat de hele context samen
        self.temporal = nn.GRU(hidden_size, hidden_size, batch_first=True)

    def forward(self, pixel_values):
        # pixel_values: (B, K*T, C, H, W) -> zoals de dataset het teruggeeft
        B, KT = pixel_values.shape[:2]
        K, T = self.num_windows, self.window_frames
        if KT != K * T:
            raise ValueError(f"Clip heeft {KT} frames, verwacht {K}*{T}={K*T}. Klopt NUM_FRAMES in de prep?")

        # Alle vensters van alle clips als 1 grote batch door de backbone: (B*K, T, C, H, W)
        windows = pixel_values.reshape(B * K, T, *pixel_values.shape[2:])
        features = self.videomae(pixel_values=windows).last_hidden_state.mean(dim=1)
        features = self.fc_norm(features).view(B, K, -1) # (B, K, hidden_size), venster 0 = oudste, venster K-1 = dichtst bij de actie

        _, hidden = self.temporal(features) # GRU zal de 3 vectoren (3 keer 2s venster) lezen achter elkaar, heeft een soort van geheugen
        context = hidden[-1] # (B, hidden_size)

        verb_logits = self.verb_classifier(context)
        noun_logits = self.noun_classifier(context)
        return verb_logits, noun_logits


model = VideoMAEMultiWindow(base_model, NUM_WINDOWS, WINDOW_FRAMES)

# Bevries de backbone
# Enkel de verb_classifier en noun_classifier worden getrained
# for param in model.videomae.parameters():
#     param.requires_grad = False


model = model.to(device)
print(model)
print("Trainable parameter: ", sum(p.numel() for p in model.parameters() if p.requires_grad), "/", sum(p.numel() for p in model.parameters()))


# %% [markdown]
# To take a subset:

# %%
# Before train/test loop:
NUM_FRAMES = 16 ## NUM_FRAMES determines how many temporal information we give to the model
# TSM pre-trained on Something-Something V2 expects 16 frames
BATCH_SIZE = 2 ## Elke sample bevat nu NUM_WINDOWS vensters -> 2 * 3 = 6 vensters door de backbone, evenveel als vroeger (past in het GPU-geheugen)
ACCUM_STEPS = 3 ## Gradient accumulation: gradients van 3 batches optellen voor 1 optimizer-stap -> effectieve batch size 2 * 3 = 6, zoals vroeger
NUM_WORKERS = 4
## Training dataframe:
if (df_train is not None):
    print("Loaded training dataframe successfully")
else:
    raise RuntimeError("Could not load training dataframe")

if (df_val is not None):
    print("Loaded validation dataframe successfully")
else:
    raise RuntimeError("Could not load training dataframe")

if (df_test is not None):
    print("Loaded test dataframe successfully")
else:
    raise RuntimeError("Could not load training dataframe")

print(df_train.columns)

# %% [markdown]
# ## Training on all data

# %%
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(size=224, scale=(0.3, 1.0), ratio=(0.75, 1.333), antialias=True),

    transforms.RandomHorizontalFlip(p=0.5),


    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

eval_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
])

# %% [markdown]
# ## Extra augmentatie: Mixup / CutMix + label smoothing
# Zoals in de VideoMAE fine-tuning recipe (Table 10): mixup 0.8, cutmix 1.0, elke batch 1 van de 2
# (50/50), label smoothing 0.1. Enkel tijdens training; val/test zien altijd de originele clips.

# %%
NUM_VERBS, NUM_NOUNS = 97, 300
MIXUP_ALPHA = 0.8        # 0 = uit
CUTMIX_ALPHA = 1.0       # 0 = uit
MIXUP_PROB = 1.0         # fractie van de trainingsbatches die gemixt worden
MIXUP_SWITCH_PROB = 0.5  # als beide aan staan: kans op CutMix i.p.v. mixup per batch
LABEL_SMOOTHING = 0.1    # enkel op de trainingsloss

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
    """Mix een trainingsbatch x [B, K*T, C, H, W]. Geeft x en de verb/noun targets terug.

    Targets zijn klasse-indices als de batch niet gemixt wordt en kansen [B, klassen] als dat wel zo is;
    nn.CrossEntropyLoss aanvaardt beide (en past label smoothing ook toe op de kansen).
    Partners: elke clip wordt gemixt met de vorige clip in de batch, dus de loader moet shufflen.
    """
    if mixer is None or np.random.rand() >= MIXUP_PROB:
        return x, y_verb, y_noun
    # Als tv_tensors.Video aanvaarden de transforms 5 dimensies; de CutMix-box wordt op de laatste twee
    # (H, W) toegepast, dus dezelfde box in elk frame (en in elk van de vensters).
    x, y_soft = mixer(tv_tensors.Video(x), y_verb * NUM_NOUNS + y_noun)
    y_soft = y_soft.view(-1, NUM_VERBS, NUM_NOUNS)
    # De andere taak wegsommeren geeft lam op de eigen klasse van de clip en 1 - lam op die van de partner.
    return x.as_subclass(torch.Tensor), y_soft.sum(2), y_soft.sum(1)

mixer = build_mixer()
print(f"mixup {MIXUP_ALPHA}, cutmix {CUTMIX_ALPHA}, label smoothing {LABEL_SMOOTHING}" + (" (mix uit)" if mixer is None else ""))

# %%
# df_final_train = pd.read_csv(train_csv_path) ## EPIC_100_TRAIN (so df_train + df_val + df_test)

# final_train_dataset = EpicKitchensDataset(df_final_train, folder_path=ROOT_PATH / "data")
# submission_dataset = EpicKitchensDataset(df_coda_test, folder_path=ROOT_PATH / "data" / "codatest", submission=True)
# final_train_dataloader = DataLoader(
#     final_train_dataset,
#     batch_size=BATCH_SIZE,
#     shuffle=True,
#     persistent_workers=True,
#     prefetch_factor=2,
#     num_workers=NUM_WORKERS
# )
# submission_dataloader = DataLoader(
#     submission_dataset,
#     batch_size=BATCH_SIZE,
#     shuffle=False,
#     persistent_workers=True,
#     prefetch_factor=2,
#     num_workers=NUM_WORKERS
# )


# %%
# filter de clips die niet zijn meegenomen eruit - claude AI 
def keep_existing(df, root):
    exists = df.apply(lambda r: (root / r["participant_id"] / r["video_id"] / f"{r['narration_id']}.mp4").exists(), axis=1)
    print(f"{(~exists).sum()} van {len(df)} clips ontbreken, worden overgeslagen")
    return df[exists].reset_index(drop=True)

train_root = ROOT_PATH / "data_anticipation_long"
val_root   = ROOT_PATH / "data_anticipation_long"
df_train = keep_existing(df_train, train_root)
df_val   = keep_existing(df_val, val_root)

train_dataset = EpicKitchensDataset(df_train, folder_path=train_root, transform=train_transform)
val_dataset   = EpicKitchensDataset(df_val,   folder_path=val_root,   transform=eval_transform)

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              persistent_workers=True, prefetch_factor=2, num_workers=NUM_WORKERS)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                              persistent_workers=True, prefetch_factor=2, num_workers=NUM_WORKERS)

# %%
verb_recall5 = MulticlassRecall(num_classes=97,  top_k=5, average=None).to(device)
noun_recall5 = MulticlassRecall(num_classes=300, top_k=5, average=None).to(device)

def mean_over_present(per_class_recall, metric):
    present = (metric.tp + metric.fn) > 0   # klassen die in de val-set voorkomen
    return per_class_recall[present].mean().item()

# %%
EPOCHS = 30
USE_SCHEDULER = False

# Label smoothing enkel in de trainingsloss; val/test-loss blijft gewone CE zodat die vergelijkbaar is met de andere runs
train_verb_loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
train_noun_loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
verb_loss_fn = nn.CrossEntropyLoss()
noun_loss_fn = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-2) # AdamW improves upon Adam by decoupling weight decay from the gradient update process, enhancing regularisation and model generalisation (https://blog.prodia.com/post/adam-w-vs-adam-key-differences-and-best-use-cases-for-developers)

scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))  # voorkomt dat kleine fp16-gradients 0 worden


scheduler = optim.lr_scheduler.ReduceLROnPlateau( # Used to lower the learning rate when a metric has stopped improving (in this case the validation verb_top1 and noun_top1 accuracy).
    optimizer,
    mode='max',
    factor=0.5,     # Halve the LR (lr = lr * 0.5)
    patience=2     # Wait 2 epochs before any improvement before lowering the LR
)

history = {"train_loss": [], "val_loss": [], "val_verb_top1": [], "val_noun_top1": [],
           "val_verb_top5": [], "val_noun_top5": [], "val_verb_mt5r": [], "val_noun_mt5r": [],
           "train_verb_loss": [], "train_noun_loss": [], "val_verb_loss": [], "val_noun_loss": []} # na elke epoch resultaten hierin zetten

def topk_correct(logits, target, k):
    predictions = logits.topk(k, dim=1).indices # voor elke sample worden de indices van de k hoogste logits opgehaald
    return (predictions == target.unsqueeze(1)).any(dim=1).sum().item() # returned het aantal correcte voorspellingen

BEST_MODEL_PATH = ROOT_PATH / "best_VideoMAE_Anti_ExtraAug_tempCont.pt"
best_score = -1.0 # gemiddelde MT5R (verb + noun) van het beste epoch tot nu toe
best_epoch = -1

train_time_start = timer() # Timer starten
for epoch in range(EPOCHS):
    # Training:
    model.train()
    train_loss = 0.0
    train_verb_loss = 0.0
    train_noun_loss = 0.0
    optimizer.zero_grad()
    pbar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{EPOCHS}", mininterval=30)  # mininterval: log-bestand niet laten ontploffen
    for step, batch in enumerate(pbar):
        x = batch["frames"].to(device)
        y_verb = batch["verb_label"].to(device)
        y_noun = batch["noun_label"].to(device)
        x, y_verb, y_noun = mix_batch(mixer, x, y_verb, y_noun)  # Mixup/CutMix (enkel training)

        with autocast(device):
            verb_logits, noun_logits = model(x)
        # Loss in float32 (zachte targets van mixup/cutmix + label smoothing)
        v_loss = train_verb_loss_fn(verb_logits.float(), y_verb)
        n_loss = train_noun_loss_fn(noun_logits.float(), y_noun)
        loss = v_loss + n_loss

        # Gradient accumulation: loss delen door ACCUM_STEPS zodat de opgetelde gradient een gemiddelde is
        scaler.scale(loss / ACCUM_STEPS).backward()
        if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_dataloader):
            scaler.unscale_(optimizer)  # eerst unscalen, anders clip je de geschaalde gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)      # slaat de stap over als er inf/NaN in de gradients zit
            scaler.update()
            optimizer.zero_grad()

        train_loss += loss.item() * x.size(0)
        train_verb_loss += v_loss.item() * x.size(0)
        train_noun_loss += n_loss.item() * x.size(0)
        pbar.set_postfix(loss=f"{loss.item():.3f}")
    train_loss /= len(train_dataset) # de gemiddelde loss per trainingssample (een sample is dus een geselecteerd stukje van een video dat geannoteerd is)
    train_verb_loss /= len(train_dataset)
    train_noun_loss /= len(train_dataset)

    # Validation:
    model.eval()
    val_loss = 0.0
    val_verb_loss = 0.0
    val_noun_loss = 0.0
    v1 = n1 = v5 = n5 = 0
    verb_recall5.reset()
    noun_recall5.reset()
    with torch.inference_mode():
        for batch in val_dataloader:
            x = batch["frames"].to(device)
            y_verb = batch["verb_label"].to(device)
            y_noun = batch["noun_label"].to(device)

            with autocast(device):
                verb_logits, noun_logits = model(x)
                v_loss = verb_loss_fn(verb_logits, y_verb)
                n_loss = noun_loss_fn(noun_logits, y_noun)
                loss = v_loss + n_loss

            val_loss += loss.item() * x.size(0)
            val_verb_loss += v_loss.item() * x.size(0)
            val_noun_loss += n_loss.item() * x.size(0)
            v1 += topk_correct(verb_logits, y_verb, 1)
            n1 += topk_correct(noun_logits, y_noun, 1)
            v5 += topk_correct(verb_logits, y_verb, 5)
            n5 += topk_correct(noun_logits, y_noun, 5)
            verb_recall5.update(verb_logits, y_verb)
            noun_recall5.update(noun_logits, y_noun)
    val_loss /= len(val_dataset)
    val_verb_loss /= len(val_dataset)
    val_noun_loss /= len(val_dataset)
    verb_top1, verb_top5, noun_top1, noun_top5 = v1/len(val_dataset), v5/len(val_dataset), n1/len(val_dataset), n5/len(val_dataset) # omgezet naar fracties tussen 0 en 1 (want topk_correct returned het aantal correcte voorspellingen)

    verb_mt5r = mean_over_present(verb_recall5.compute(), verb_recall5)
    noun_mt5r = mean_over_present(noun_recall5.compute(), noun_recall5)

    if USE_SCHEDULER:
        scheduler.step((verb_top1 + noun_top1) / 2)

    for k, v in zip(history, [train_loss, val_loss, verb_top1, noun_top1, verb_top5, noun_top5, verb_mt5r, noun_mt5r,
                         train_verb_loss, train_noun_loss, val_verb_loss, val_noun_loss]):
        history[k].append(v)

    # Beste model opslaan op basis van de gemiddelde MT5R (officiële metric voor anticipation)
    score = (verb_mt5r + noun_mt5r) / 2
    if score > best_score:
        best_score = score
        best_epoch = epoch
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"Nieuw beste model (epoch {epoch}, MT5R {score:.3f}) opgeslagen in {BEST_MODEL_PATH}")

    print(f"Epoch {epoch} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
          f"verb top1/top5 {verb_top1:.3f}/{verb_top5:.3f} | noun top1/top5 {noun_top1:.3f}/{noun_top5:.3f} | "
          f"MT5R verb/noun {verb_mt5r:.3f}/{noun_mt5r:.3f} | lr {optimizer.param_groups[0]['lr']:.6f}")
train_time_end = timer()
total_time = train_time_end - train_time_start
print(f"Train time on {str(device)}: {total_time:.3f} seconds")
print(f"Beste epoch: {best_epoch} met gemiddelde MT5R {best_score:.3f}")

# om op de slaan dat het nie verloren gaat
torch.save(history, ROOT_PATH / "history_VideoMAE_Anti_ExtraAug_tempCont.pt")

# %% [markdown]
# ## Plots van de training
# made with Claude AI

# %%
import matplotlib
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.plot(history["train_verb_loss"], label="Train verb")
plt.plot(history["val_verb_loss"], label="Val verb")
plt.plot(history["train_noun_loss"], label="Train noun")
plt.plot(history["val_noun_loss"], label="Val noun")
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Train vs Validation Loss per Epoch (VideoMAE_Anti_ExtraAug_tempCont)')
plt.legend()
plt.grid(True)
plt.savefig(ROOT_PATH / "loss_curve_VideoMAE_Anti_ExtraAug_tempCont.png", dpi=150)
plt.close()

plt.figure(figsize=(8,5))
plt.plot(history["val_verb_top1"], label="Verb Top 1")
plt.plot(history["val_noun_top1"], label="Noun Top 1")
plt.plot(history["val_verb_top5"], label="Verb Top 5")
plt.plot(history["val_noun_top5"], label="Noun Top 5")
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Validation Accuracy per Epoch (VideoMAE_Anti_ExtraAug_tempCont)')
plt.legend()
plt.grid(True)
plt.savefig(ROOT_PATH / "accuracy_curve_VideoMAE_Anti_ExtraAug_tempCont.png", dpi=150)
plt.close()

plt.figure(figsize=(8,5))
plt.plot(history["val_verb_mt5r"], label="Verb MT5R")
plt.plot(history["val_noun_mt5r"], label="Noun MT5R")
plt.axvline(best_epoch, color="grey", linestyle="--", label=f"Beste epoch ({best_epoch})")
plt.xlabel('Epoch')
plt.ylabel('Mean Top-5 Recall')
plt.title('Validation MT5R per Epoch (VideoMAE_Anti_ExtraAug_tempCont)')
plt.legend()
plt.grid(True)
plt.savefig(ROOT_PATH / "mt5r_curve_VideoMAE_Anti_ExtraAug_tempCont.png", dpi=150)
plt.close()

# %% [markdown]
# ## Test op de unseen participanten
# Het beste model (volgens val MT5R) wordt geëvalueerd op de test-split (5 participanten die nooit gezien zijn tijdens training of model selectie).

# %%
test_root = ROOT_PATH / "data_anticipation_long"
df_test = keep_existing(df_test, test_root)
test_dataset = EpicKitchensDataset(df_test, folder_path=test_root, transform=eval_transform) # geen augmentatie bij testen
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# Beste model laden (en niet het model van het laatste epoch)
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
model.eval()

test_loss = 0.0
v1 = v5 = n1 = n5 = 0
verb_recall5.reset()
noun_recall5.reset()

with torch.inference_mode():
    for batch in test_dataloader:
        x = batch["frames"].to(device)
        y_verb = batch["verb_label"].to(device)
        y_noun = batch["noun_label"].to(device)

        with autocast(device):
            verb_logits, noun_logits = model(x)
            # Multi-task loss berekening
            loss = verb_loss_fn(verb_logits, y_verb) + noun_loss_fn(noun_logits, y_noun)

        test_loss += loss.item() * x.size(0) # laatste batch kan kleiner zijn -> totale loss over alle test-samples

        # Top-k scores bijhouden
        v1 += topk_correct(verb_logits, y_verb, 1)
        v5 += topk_correct(verb_logits, y_verb, 5)
        n1 += topk_correct(noun_logits, y_noun, 1)
        n5 += topk_correct(noun_logits, y_noun, 5)
        verb_recall5.update(verb_logits, y_verb)
        noun_recall5.update(noun_logits, y_noun)

# Bereken definitieve gemiddeldes op basis van de test_dataset lengte
test_loss /= len(test_dataset)
test_results = {
    "test_loss": test_loss,
    "verb_top1": v1 / len(test_dataset),
    "verb_top5": v5 / len(test_dataset),
    "noun_top1": n1 / len(test_dataset),
    "noun_top5": n5 / len(test_dataset),
    "verb_mt5r": mean_over_present(verb_recall5.compute(), verb_recall5),
    "noun_mt5r": mean_over_present(noun_recall5.compute(), noun_recall5),
    "best_epoch": best_epoch,
}

print(f"Test loss: {test_results['test_loss']:.4f}")
print(f"Test verb top-1 accuracy: {test_results['verb_top1']:.2%}")
print(f"Test noun top-1 accuracy: {test_results['noun_top1']:.2%}")
print(f"Test verb top-5 accuracy: {test_results['verb_top5']:.2%}")
print(f"Test noun top-5 accuracy: {test_results['noun_top5']:.2%}")
print(f"Test verb MT5R: {test_results['verb_mt5r']:.2%}")
print(f"Test noun MT5R: {test_results['noun_mt5r']:.2%}")

torch.save(test_results, ROOT_PATH / "test_VideoMAE_Anti_ExtraAug_tempCont.pt")

# %%
# EPOCHS = 10
# USE_SCHEDULER = False

# verb_loss_fn = nn.CrossEntropyLoss()
# noun_loss_fn = nn.CrossEntropyLoss()
# VERB_W = 1.0 ## weight of the verb loss (same as TSM)
# NOUN_W = 2.0 ## weight of the noun loss (same as TSM)

# backbone_params = list(model.videomae.parameters()) + list(model.fc_norm.parameters())
# head_params = list(model.verb_classifier.parameters()) + list(model.noun_classifier.parameters())

# optimizer = optim.AdamW([
#     {"params": backbone_params, "lr": 1e-5},
#     {"params": head_params, "lr": 1e-3},
# ], weight_decay=1e-2) # AdamW improves upon Adam by decoupling weight decay from the gradient update process, enhancing regularisation and model generalisation (https://blog.prodia.com/post/adam-w-vs-adam-key-differences-and-best-use-cases-for-developers)


# scheduler = optim.lr_scheduler.ReduceLROnPlateau( # Used to lower the learning rate when a metric has stopped improving (in this case the validation verb_top1 and noun_top1 accuracy).
#     optimizer,
#     mode='max',
#     factor=0.5,     # Halve the LR (lr = lr * 0.5)
#     patience=2     # Wait 2 epochs before any improvement before lowering the LR
# )

# history = {"train_loss": [], "val_loss": [], "val_verb_top1": [], "val_noun_top1": [],
#            "val_verb_top5": [], "val_noun_top5": []} # na elke epoch resultaten hierin zetten

# def topk_correct(logits, target, k):
#     predictions = logits.topk(k, dim=1).indices # voor elke sample worden de indices van de k hoogste logits opgehaald
#     return (predictions == target.unsqueeze(1)).any(dim=1).sum().item() # returned het aantal correcte voorspellingen

# for epoch in tqdm(range(EPOCHS),desc="Epochs progress"):
#     ## Training:
#     model.train()
#     train_loss = 0.0
#     train_verb_loss = 0.0
#     train_noun_loss = 0.0
#     for batch in tqdm(final_train_dataloader,desc=f"Epoch {epoch+1}/{EPOCHS} —— Training",leave=False):

#         x = batch["frames"].to(device, non_blocking=True)
#         # Non_blocking: allowing the transfer to proceed asynchronously when possible
#         y_verb = batch["verb_label"].to(device)
#         y_noun = batch["noun_label"].to(device)

#         verb_logits, noun_logits = model(x)
#         v_loss = verb_loss_fn(verb_logits, y_verb)
#         n_loss = noun_loss_fn(noun_logits, y_noun)
#         loss = VERB_W * v_loss + NOUN_W * n_loss
#         optimizer.zero_grad()
#         loss.backward()
#         torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#         optimizer.step()

#         train_loss += loss.item() * x.size(0)
#         train_verb_loss += v_loss.item() * x.size(0)
#         train_noun_loss += n_loss.item() * x.size(0)
#     train_loss /= len(final_train_dataset)
#     train_verb_loss /= len(final_train_dataset)
#     train_noun_loss /= len(final_train_dataset)

#     print(f"Epoch: {epoch} | train loss: {train_loss:.4f} (verb {train_verb_loss:.4f}, noun {train_noun_loss:.4f})")

# %%
# model.eval()

# ar_predictions = []

# with torch.inference_mode():

#     for batch in tqdm(submission_dataloader):

#         x = batch["frames"].to(device)

#         verb_logits, noun_logits = model(x)

#         verb_logits = verb_logits.cpu()
#         noun_logits = noun_logits.cpu()

#         narration_ids = batch["narration_id"]

#         for i in range(len(narration_ids)):

#             ar_predictions.append(
#                 {
#                     "narration_id": narration_ids[i],

#                     "verb_output":
#                         verb_logits[i].numpy().astype(np.float32),

#                     "noun_output":
#                         noun_logits[i].numpy().astype(np.float32)
#                 }
#             )

# print(len(ar_predictions))

# print(ar_predictions[0]["narration_id"])
# print(ar_predictions[0]["verb_output"].shape)
# print(ar_predictions[0]["noun_output"].shape)
# torch.save(ar_predictions, ROOT_PATH / "submission_VideoMAE_Anti_ExtraAug_tempCont.pt")


