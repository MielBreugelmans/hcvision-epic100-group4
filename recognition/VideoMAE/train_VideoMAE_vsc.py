"""Train VideoMAE (SSv2) on EPIC-KITCHENS-100 action recognition (script version of VideoMAE_SSv2.ipynb
and VideoMAE_FULL_SSv2.ipynb, set up like train_TSM_vsc.py). Python argumentization made with the help of Claude Opus 5.5

Annotations and clips are read from --root, which defaults to the repository root; on a cluster, point it
to a copy on a scratch disk. Expected layout under the root:

    EPIC_100_train.csv, EPIC_100_test.csv
    data/<participant>/<video>/<narration_id>.mp4           training clips (16 frames each)
    data/codatest/<participant>/<video>/<narration_id>.mp4  hidden-test clips

The backbone is downloaded from Hugging Face (MCG-NJU/videomae-base-finetuned-ssv2) on the first
run. On the VSC, download it once on a login node or set HF_HOME to a folder on $VSC_DATA.

Two modes:
    --mode split   train on the train participants, validate every epoch, keep the best epoch
                   (by action top-1), then score that model on the held-out test participants.
    --mode full    train on all of EPIC_100_train.csv for a fixed number of epochs (no validation)
                   and write submission.pt for Codabench.

The whole backbone is fine-tuned, as in VideoMAE_FULL_SSv2.

Everything a run produces goes to <root>/runs/<run-name>/.

Examples (from the repository root)
    python recognition/VideoMAE/train_VideoMAE_vsc.py --mode split --run-name mae_aug --epochs 10
    python recognition/VideoMAE/train_VideoMAE_vsc.py --mode split --run-name mae_baseline --epochs 10 --no-augment
    python recognition/VideoMAE/train_VideoMAE_vsc.py --mode full  --run-name mae_final --epochs 8
    python recognition/VideoMAE/train_VideoMAE_vsc.py --mode split --run-name mae_aug_cosine --epochs 10 --cosine --warmup-epochs 1
    python recognition/VideoMAE/train_VideoMAE_vsc.py --mode split --run-name mae_aug_ls01 --epochs 10 --label-smoothing 0.1
    python recognition/VideoMAE/train_VideoMAE_vsc.py --mode split --run-name mae_aug_ld075 --epochs 10 --layer-decay 0.75
    python recognition/VideoMAE/train_VideoMAE_vsc.py --mode split --run-name mae_aug_cosine_ls01_mix --epochs 10 --cosine --label-smoothing 0.1 --mixup 0.8 --cutmix 1.0
"""

import argparse
import json
import time
from contextlib import nullcontext
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, tv_tensors
from torchvision.transforms import v2
from tqdm import tqdm
from transformers import VideoMAEForVideoClassification

# The repository root (two folders up) holds epic_dataset.py, the annotation csv's and data/.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from epic_dataset import EpicKitchensDataset

NUM_VERBS = 97
NUM_NOUNS = 300
MODEL_NAME = "MCG-NJU/videomae-base-finetuned-ssv2"  # expects 16 frames of 224x224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="folder with the annotation csv's, data/ and runs/; default: the repository root")
    parser.add_argument("--mode", choices=["split", "full"], default="split")
    parser.add_argument("--run-name", required=True, help="outputs go to <root>/runs/<run-name>/")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true",
                        help="train with the evaluation transform (baseline without augmentation)")
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--lr-heads", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--verb-weight", type=float, default=1.0)
    parser.add_argument("--noun-weight", type=float, default=2.0)
    parser.add_argument("--layer-decay", type=float, default=1.0,
                        help="layer-wise LR decay over the 12 encoder blocks (VideoMAE recipe: 0.75); 1.0 = off")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="label smoothing on the verb and noun training losses (VideoMAE recipe: 0.1); default: off")
    parser.add_argument("--cosine", action="store_true",
                        help="linear warmup + cosine LR decay per step (VideoMAE recipe); default: constant LR")
    parser.add_argument("--warmup-epochs", type=int, default=1, help="only used with --cosine")
    parser.add_argument("--min-lr-ratio", type=float, default=0.0,
                        help="only used with --cosine: final LR as a fraction of each group's LR")
    # Mixup / CutMix as in the VideoMAE fine-tuning recipe (Table 10: mixup 0.8, cutmix 1.0, one of the
    # two per batch, every batch). Both default to off so earlier commands give the same runs.
    parser.add_argument("--mixup", type=float, default=0.0,
                        help="mixup alpha (VideoMAE recipe: 0.8); 0 = off")
    parser.add_argument("--cutmix", type=float, default=0.0,
                        help="CutMix alpha (VideoMAE recipe: 1.0); 0 = off")
    parser.add_argument("--mixup-prob", type=float, default=1.0,
                        help="fraction of training batches that are mixed (VideoMAE recipe: 1.0)")
    parser.add_argument("--mixup-switch-prob", type=float, default=0.5,
                        help="with both on: chance of CutMix instead of mixup per batch (VideoMAE recipe: 0.5)")
    return parser.parse_args()


# --------------------------------------------------------------------------- data


def build_transforms(augment):
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    if not augment:
        return eval_transform, eval_transform
    # Applied to the whole [T, C, H, W] clip at once, so every frame gets the same crop/flip.
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size=224, scale=(0.3, 1.0), ratio=(0.75, 1.333), antialias=True),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    return train_transform, eval_transform


def split_by_participant(df, seed):
    """Same participant split as the notebooks: 22 train / 5 validation / 5 test participants."""
    participants = np.unique(df["participant_id"])
    np.random.seed(seed)
    order = np.random.permutation(len(participants))
    groups = {"train": participants[order[:22]], "val": participants[order[22:27]], "test": participants[order[27:32]]}
    return {name: df[df["participant_id"].isin(ids)].reset_index(drop=True) for name, ids in groups.items()}


def make_loader(df, folder, transform, args, shuffle, submission=False):
    dataset = EpicKitchensDataset(df, folder_path=folder, transform=transform, submission=submission)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )


# --------------------------------------------------------------------------- model


class VideoMAEForEpicKitchens(nn.Module):
    def __init__(self):
        super().__init__()
        full = VideoMAEForVideoClassification.from_pretrained(MODEL_NAME)
        self.videomae = full.videomae
        self.fc_norm = full.fc_norm  # the SSv2 checkpoint pools by mean + fc_norm
        hidden_size = self.videomae.config.hidden_size
        self.verb_classifier = nn.Linear(hidden_size, NUM_VERBS)
        self.noun_classifier = nn.Linear(hidden_size, NUM_NOUNS)

    def forward(self, pixel_values):
        # pixel_values: [B, T, C, H, W]
        tokens = self.videomae(pixel_values=pixel_values).last_hidden_state
        pooled = self.fc_norm(tokens.mean(dim=1))
        return self.verb_classifier(pooled), self.noun_classifier(pooled)

    def backbone_parameters(self):
        return list(self.videomae.parameters()) + list(self.fc_norm.parameters())

    def head_parameters(self):
        return list(self.verb_classifier.parameters()) + list(self.noun_classifier.parameters())


def build_model(device):
    model = VideoMAEForEpicKitchens()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,}", flush=True)
    return model.to(device)


def build_optimizer(model, args):
    """AdamW with one param group per backbone part, so layer-wise LR decay can be applied.

    With layer decay d and L encoder blocks: block i (0 = lowest) gets lr_backbone * d^(L-1-i), the patch
    embedding gets lr_backbone * d^L, and fc_norm (plus any other backbone parameter on top) gets
    lr_backbone. The heads keep lr_heads. With d = 1.0 every backbone group has lr_backbone, which is the
    same optimisation as the old two-group optimizer.
    """
    layers = model.videomae.encoder.layer
    num_layers = len(layers)
    groups = []

    def add(name, params, lr):
        params = [p for p in params if p.requires_grad]
        if params:
            groups.append({"name": name, "params": params, "lr": lr})

    add("embeddings", model.videomae.embeddings.parameters(), args.lr_backbone * args.layer_decay ** num_layers)
    for i, layer in enumerate(layers):
        add(f"block{i}", layer.parameters(), args.lr_backbone * args.layer_decay ** (num_layers - 1 - i))
    covered = {id(p) for g in groups for p in g["params"]}
    add("top", [p for p in model.backbone_parameters() if id(p) not in covered], args.lr_backbone)
    add("heads", model.head_parameters(), args.lr_heads)
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def group_lrs(optimizer):
    return {group["name"]: group["lr"] for group in optimizer.param_groups}


def cosine_scheduler(base_value, final_value, epochs, niter_per_ep, warmup_epochs=0, start_warmup_value=0.0):
    """One value per training step: linear warmup, then cosine decay from base_value to final_value.

    Adapted from utils.cosine_scheduler in the official VideoMAE repository (MCG-NJU/VideoMAE).
    Used here with base_value=1.0 as a multiplier on each param group's own LR.
    """
    warmup_iters = warmup_epochs * niter_per_ep
    warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters) if warmup_iters > 0 else np.array([])
    iters = np.arange(epochs * niter_per_ep - warmup_iters)
    schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))
    schedule = np.concatenate((warmup_schedule, schedule))
    assert len(schedule) == epochs * niter_per_ep
    return schedule


# --------------------------------------------------------------------------- train / evaluate


def autocast(device):
    """float16 mixed precision on CUDA (V100 tensor cores); plain float32 on MPS/CPU."""
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def topk_correct(logits, target, k):
    return (logits.topk(k, dim=1).indices == target.unsqueeze(1)).any(dim=1).sum().item()


def build_mixer(args):
    """torchvision MixUp/CutMix, or None when both are off.

    Verb and noun must be mixed with the same partner and lambda, but the transforms take one label
    tensor. So each (verb, noun) pair is encoded as a single class verb * NUM_NOUNS + noun; the soft
    label that comes back is split again in mix_batch.
    """
    num_classes = NUM_VERBS * NUM_NOUNS
    mixup = v2.MixUp(alpha=args.mixup, num_classes=num_classes) if args.mixup > 0 else None
    cutmix = v2.CutMix(alpha=args.cutmix, num_classes=num_classes) if args.cutmix > 0 else None
    if mixup and cutmix:
        return v2.RandomChoice([mixup, cutmix], p=[1 - args.mixup_switch_prob, args.mixup_switch_prob])
    return mixup or cutmix


def mix_batch(mixer, x, y_verb, y_noun, args):
    """Mix a training batch x [B, T, C, H, W]. Returns x and the verb/noun targets.

    Targets are class indices when the batch is not mixed and probabilities [B, classes] when it is;
    nn.CrossEntropyLoss accepts both (and still applies label smoothing to the probabilities).
    Partners: each clip is mixed with the previous clip in the batch, so the loader must shuffle.
    """
    if mixer is None or np.random.rand() >= args.mixup_prob:
        return x, y_verb, y_noun
    # As tv_tensors.Video the transforms accept 5 dims; the CutMix box is applied to the last two
    # (H, W), so it is the same box in every frame.
    x, y_soft = mixer(tv_tensors.Video(x), y_verb * NUM_NOUNS + y_noun)
    y_soft = y_soft.view(-1, NUM_VERBS, NUM_NOUNS)
    # Summing out the other task gives lam on the clip's own class and 1 - lam on the partner's.
    return x.as_subclass(torch.Tensor), y_soft.sum(2), y_soft.sum(1)


def train_one_epoch(model, loader, optimizer, scaler, losses, args, device, epoch, lr_schedule=None, desc="train",
                    mixer=None):
    verb_loss_fn, noun_loss_fn = losses
    model.train()
    totals = {"loss": 0.0, "verb_loss": 0.0, "noun_loss": 0.0}
    seen = 0
    for step, batch in enumerate(tqdm(loader, desc=desc)):
        if lr_schedule is not None:
            factor = lr_schedule[epoch * len(loader) + step]
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
        x = batch["frames"].to(device, non_blocking=True)
        y_verb = batch["verb_label"].to(device)
        y_noun = batch["noun_label"].to(device)
        x, y_verb, y_noun = mix_batch(mixer, x, y_verb, y_noun, args)

        with autocast(device):
            verb_logits, noun_logits = model(x)
        v_loss = verb_loss_fn(verb_logits.float(), y_verb)
        n_loss = noun_loss_fn(noun_logits.float(), y_noun)
        loss = args.verb_weight * v_loss + args.noun_weight * n_loss

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)  # so clipping sees the real gradient sizes
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        n = x.size(0)
        seen += n
        totals["loss"] += loss.item() * n
        totals["verb_loss"] += v_loss.item() * n
        totals["noun_loss"] += n_loss.item() * n
    return {f"train_{k}": v / seen for k, v in totals.items()}


@torch.inference_mode()
def evaluate(model, loader, losses, args, device, prefix):
    verb_loss_fn, noun_loss_fn = losses
    model.eval()
    sums = dict.fromkeys(["loss", "verb_loss", "noun_loss", "verb_top1", "verb_top5", "noun_top1", "noun_top5", "action_top1"], 0.0)
    seen = 0
    for batch in tqdm(loader, desc=prefix):
        x = batch["frames"].to(device, non_blocking=True)
        y_verb = batch["verb_label"].to(device)
        y_noun = batch["noun_label"].to(device)

        with autocast(device):
            verb_logits, noun_logits = model(x)
        verb_logits, noun_logits = verb_logits.float(), noun_logits.float()
        v_loss = verb_loss_fn(verb_logits, y_verb)
        n_loss = noun_loss_fn(noun_logits, y_noun)

        n = x.size(0)
        seen += n
        sums["loss"] += (args.verb_weight * v_loss + args.noun_weight * n_loss).item() * n
        sums["verb_loss"] += v_loss.item() * n
        sums["noun_loss"] += n_loss.item() * n
        sums["verb_top1"] += topk_correct(verb_logits, y_verb, 1)
        sums["verb_top5"] += topk_correct(verb_logits, y_verb, 5)
        sums["noun_top1"] += topk_correct(noun_logits, y_noun, 1)
        sums["noun_top5"] += topk_correct(noun_logits, y_noun, 5)
        # An action is correct only when verb and noun are both correct for the same clip.
        sums["action_top1"] += ((verb_logits.argmax(1) == y_verb) & (noun_logits.argmax(1) == y_noun)).sum().item()
    return {f"{prefix}_{k}": v / seen for k, v in sums.items()}


@torch.inference_mode()
def write_submission(model, loader, path, device):
    model.eval()
    predictions = []
    for batch in tqdm(loader, desc="submission"):
        with autocast(device):
            verb_logits, noun_logits = model(batch["frames"].to(device, non_blocking=True))
        verb_logits, noun_logits = verb_logits.float().cpu(), noun_logits.float().cpu()
        for i, narration_id in enumerate(batch["narration_id"]):
            predictions.append({
                "narration_id": narration_id,
                "verb_output": verb_logits[i].numpy().astype(np.float32),
                "noun_output": noun_logits[i].numpy().astype(np.float32),
            })
    torch.save(predictions, path)
    print(f"Wrote {len(predictions)} predictions to {path}", flush=True)


# --------------------------------------------------------------------------- main


def main():
    args = parse_args()
    root = args.root
    run_dir = root / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device} | AMP: {device == 'cuda'} | mode: {args.mode} | run dir: {run_dir}", flush=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    df_all = pd.read_csv(root / "EPIC_100_train.csv")
    train_transform, eval_transform = build_transforms(augment=not args.no_augment)
    data_dir = root / "data"

    if args.mode == "split":
        splits = split_by_participant(df_all, args.seed)
        for name, frame in splits.items():
            print(f"{name}: {len(frame)} clips, participants {sorted(frame['participant_id'].unique())}", flush=True)
        train_loader = make_loader(splits["train"], data_dir, train_transform, args, shuffle=True)
        val_loader = make_loader(splits["val"], data_dir, eval_transform, args, shuffle=False)
        test_loader = make_loader(splits["test"], data_dir, eval_transform, args, shuffle=False)
    else:
        print(f"train: all {len(df_all)} clips (no validation)", flush=True)
        train_loader = make_loader(df_all, data_dir, train_transform, args, shuffle=True)

    model = build_model(device)
    optimizer = build_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")  # keeps small fp16 gradients from becoming 0
    # Label smoothing only in the training loss; val/test loss stays plain cross-entropy so it is
    # comparable with runs that did not use smoothing.
    train_losses = (nn.CrossEntropyLoss(label_smoothing=args.label_smoothing),
                    nn.CrossEntropyLoss(label_smoothing=args.label_smoothing))
    losses = (nn.CrossEntropyLoss(), nn.CrossEntropyLoss())
    mixer = build_mixer(args)  # training only; val/test/submission always see the original clips
    print(f"mixup {args.mixup}, cutmix {args.cutmix}" + (" (off)" if mixer is None else ""), flush=True)

    lr_schedule = None
    if args.cosine:
        for group in optimizer.param_groups:
            group["base_lr"] = group["lr"]  # 1e-5 backbone, 1e-3 heads by default; the schedule scales both
        lr_schedule = cosine_scheduler(1.0, args.min_lr_ratio, args.epochs, len(train_loader),
                                       warmup_epochs=args.warmup_epochs)

    history = []
    best_action_top1 = -1.0
    best_path = run_dir / "checkpoint_best.pt"
    last_path = run_dir / "checkpoint_last.pt"
    start = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        row = {"epoch": epoch, **train_one_epoch(model, train_loader, optimizer, scaler, train_losses, args, device,
                                                 epoch, lr_schedule, desc=f"epoch {epoch + 1}/{args.epochs} train",
                                                 mixer=mixer)}
        lrs = group_lrs(optimizer)
        row["lr_embeddings_end"] = lrs["embeddings"]
        row["lr_backbone_end"] = lrs["top"]  # top of the backbone (last block and fc_norm)
        row["lr_heads_end"] = lrs["heads"]
        message = (f"Epoch {epoch} | lr emb/top/heads {row['lr_embeddings_end']:.2e}/{row['lr_backbone_end']:.2e}"
                   f"/{row['lr_heads_end']:.2e}"
                   f" | train loss {row['train_loss']:.4f} "
                   f"(verb {row['train_verb_loss']:.4f}, noun {row['train_noun_loss']:.4f})")

        if args.mode == "split":
            row.update(evaluate(model, val_loader, losses, args, device, prefix="val"))
            message += (f" | val loss {row['val_loss']:.4f} (verb {row['val_verb_loss']:.4f}, noun {row['val_noun_loss']:.4f})"
                        f" | verb top1/top5 {row['val_verb_top1']:.3f}/{row['val_verb_top5']:.3f}"
                        f" | noun top1/top5 {row['val_noun_top1']:.3f}/{row['val_noun_top5']:.3f}"
                        f" | action top1 {row['val_action_top1']:.3f}")
            if row["val_action_top1"] > best_action_top1:
                best_action_top1 = row["val_action_top1"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "action_top1": best_action_top1}, best_path)
                message += " | new best, saved"

        # Overwritten every epoch, so a job that hits the time limit still leaves a usable model.
        torch.save({"model": model.state_dict(), "epoch": epoch}, last_path)
        row["seconds"] = time.time() - epoch_start
        history.append(row)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"{message} | {row['seconds']:.0f}s", flush=True)

    print(f"Training time: {time.time() - start:.0f} seconds", flush=True)

    if args.mode == "split":
        best = torch.load(best_path, map_location=device)
        model.load_state_dict(best["model"])
        print(f"Best epoch: {best['epoch']} (val action top1 {best['action_top1']:.3f})", flush=True)
        test = evaluate(model, test_loader, losses, args, device, prefix="test")
        (run_dir / "test_metrics.json").write_text(json.dumps({"best_epoch": best["epoch"], **test}, indent=2))
        print(f"Held-out test participants | verb top1/top5 {test['test_verb_top1']:.3f}/{test['test_verb_top5']:.3f}"
              f" | noun top1/top5 {test['test_noun_top1']:.3f}/{test['test_noun_top5']:.3f}"
              f" | action top1 {test['test_action_top1']:.3f}", flush=True)
    else:
        df_submission = pd.read_csv(root / "EPIC_100_test.csv")
        submission_loader = make_loader(df_submission, data_dir / "codatest", eval_transform, args,
                                        shuffle=False, submission=True)
        write_submission(model, submission_loader, run_dir / "submission.pt", device)


if __name__ == "__main__":
    main()
