"""Train the TSM model on EPIC-KITCHENS-100 action recognition (script version of Train_TSM.ipynb. Python argumentization made with the help of Claude Opus 5.5).

Annotations and clips are read from --root, which defaults to the repository root; on a cluster, point it
to a copy on a scratch disk. Expected layout under the root:

    EPIC_100_train.csv, EPIC_100_test.csv
    data/<participant>/<video>/<narration_id>.mp4           training clips
    data/codatest/<participant>/<video>/<narration_id>.mp4  hidden-test clips

The pre-trained TSM checkpoint is read from TCM/ next to this script:
    recognition/TSM/TCM/TSM_somethingv2_RGB_resnet50_shift8_blockres_avg_segment16_e45.pth

Two modes:
    --mode split   train on the train participants, validate every epoch, keep the best epoch
                   (by action top-1), then score that model on the held-out test participants.
    --mode full    train on all of EPIC_100_train.csv for a fixed number of epochs (no validation)
                   and write submission.pt for Codabench.

Everything a run produces goes to <root>/runs/<run-name>/.

Examples (from the repository root)
    python recognition/TSM/train_TSM_vsc.py --mode split --run-name aug --epochs 10
    python recognition/TSM/train_TSM_vsc.py --mode split --run-name baseline --epochs 10 --no-augment
    python recognition/TSM/train_TSM_vsc.py --mode full  --run-name final --epochs 8
    python recognition/TSM/train_TSM_vsc.py --mode split --run-name smoke --epochs 1 --subset 24   # quick local check
"""

import argparse
import json
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# The repository root (two folders up) holds epic_dataset.py, the annotation csv's and data/.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from epic_dataset import EpicKitchensDataset
from TCM.ops.models import TSN

NUM_VERBS = 97
NUM_NOUNS = 300
NUM_FRAMES = 16  # the SSv2 TSM checkpoint expects 16 segments
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
PROGRESS_SECONDS = 30.0  # set from --progress-seconds; 0 turns the progress bar off


def progress(loader, desc):
    """tqdm bar that refreshes at most every PROGRESS_SECONDS, so a Slurm log stays readable."""
    if PROGRESS_SECONDS <= 0:
        return loader
    return tqdm(loader, desc=desc, mininterval=PROGRESS_SECONDS, maxinterval=PROGRESS_SECONDS,
                miniters=1, dynamic_ncols=False, ncols=100)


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
    parser.add_argument("--train-layer3", action="store_true", help="also fine-tune ResNet layer3 (layer4 always is)")
    parser.add_argument("--cosine", action="store_true", help="cosine schedule with one warmup epoch, stepped per batch")
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--lr-heads", type=float, default=1e-4)
    parser.add_argument("--verb-weight", type=float, default=1.0)
    parser.add_argument("--noun-weight", type=float, default=2.0)
    parser.add_argument("--progress-seconds", type=float, default=30.0,
                        help="refresh the tqdm progress bar every this many seconds; 0 disables it")
    parser.add_argument("--subset", type=int, default=None,
                        help="use only this many clips per dataset (quick tests; a submission made this way is incomplete)")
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
    # Applied to the whole [T, C, H, W] clip at once, so every frame gets the same crop/flip/colours.
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size=224, scale=(0.3, 1.0), ratio=(0.75, 1.333), antialias=True),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    return train_transform, eval_transform


def split_by_participant(df, seed):
    """Same participant split as Train_TSM.ipynb: 22 train / 5 validation / 5 test participants."""
    participants = np.unique(df["participant_id"])
    np.random.seed(seed)
    order = np.random.permutation(len(participants))
    groups = {"train": participants[order[:22]], "val": participants[order[22:27]], "test": participants[order[27:32]]}
    return {name: df[df["participant_id"].isin(ids)].reset_index(drop=True) for name, ids in groups.items()}


def make_loader(df, folder, transform, args, shuffle, submission=False):
    if args.subset is not None:
        df = df.sample(n=min(args.subset, len(df)), random_state=args.seed).reset_index(drop=True)
    dataset = EpicKitchensDataset(df, folder_path=folder, transform=transform, submission=submission)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
        pin_memory=torch.cuda.is_available(),
    )


# --------------------------------------------------------------------------- model


class EpicTSM(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.verb_head = nn.Linear(2048, NUM_VERBS)
        self.noun_head = nn.Linear(2048, NUM_NOUNS)

    def forward(self, x):
        features = self.backbone(x)
        return self.verb_head(features), self.noun_head(features)


def build_model(root, train_layer3, device):
    backbone = TSN(
        num_class=174,  # Something-Something V2
        num_segments=NUM_FRAMES,
        modality="RGB",
        base_model="resnet50",
        dropout=0.5,
        is_shift=True,
        causality=False,
    )
    checkpoint = torch.load(
        Path(__file__).resolve().parent / "TCM" / "TSM_somethingv2_RGB_resnet50_shift8_blockres_avg_segment16_e45.pth",
        map_location="cpu")
    # The checkpoint was saved from DataParallel, hence the "module." prefix.
    backbone.load_state_dict({k.replace("module.", ""): v for k, v in checkpoint["state_dict"].items()})
    backbone.new_fc = nn.Identity()
    model = EpicTSM(backbone)

    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.backbone.base_model.layer4.parameters():
        p.requires_grad = True
    if train_layer3:
        for p in model.backbone.base_model.layer3.parameters():
            p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,}", flush=True)
    return model.to(device)


def build_optimizer(model, args):
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    return torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 1e-4},
        {"params": model.noun_head.parameters(), "lr": args.lr_heads, "weight_decay": 1e-2},
        {"params": model.verb_head.parameters(), "lr": args.lr_heads, "weight_decay": 1e-2},
    ])


def build_scheduler(optimizer, args, steps_per_epoch):
    if not args.cosine:
        return None
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 10))
    return SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps),
            CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=1e-7),
        ],
        milestones=[warmup_steps],
    )


# --------------------------------------------------------------------------- train / evaluate


def topk_correct(logits, target, k):
    return (logits.topk(k, dim=1).indices == target.unsqueeze(1)).any(dim=1).sum().item()


def train_one_epoch(model, loader, optimizer, scheduler, losses, args, device, desc="train"):
    verb_loss_fn, noun_loss_fn = losses
    model.train()
    totals = {"loss": 0.0, "verb_loss": 0.0, "noun_loss": 0.0}
    seen = 0
    for batch in progress(loader, desc):
        x = batch["frames"].to(device, non_blocking=True)
        y_verb = batch["verb_label"].to(device)
        y_noun = batch["noun_label"].to(device)

        verb_logits, noun_logits = model(x)
        v_loss = verb_loss_fn(verb_logits, y_verb)
        n_loss = noun_loss_fn(noun_logits, y_noun)
        loss = args.verb_weight * v_loss + args.noun_weight * n_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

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
    for batch in progress(loader, prefix):
        x = batch["frames"].to(device, non_blocking=True)
        y_verb = batch["verb_label"].to(device)
        y_noun = batch["noun_label"].to(device)

        verb_logits, noun_logits = model(x)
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
    for batch in progress(loader, "submission"):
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
    global PROGRESS_SECONDS
    args = parse_args()
    PROGRESS_SECONDS = args.progress_seconds
    root = args.root
    run_dir = root / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device} | mode: {args.mode} | run dir: {run_dir}", flush=True)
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

    model = build_model(root, args.train_layer3, device)
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args, len(train_loader))
    losses = (nn.CrossEntropyLoss(label_smoothing=0.05), nn.CrossEntropyLoss(label_smoothing=0.1))

    history = []
    best_action_top1 = -1.0
    best_path = run_dir / "checkpoint_best.pt"
    last_path = run_dir / "checkpoint_last.pt"
    start = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        row = {"epoch": epoch, **train_one_epoch(model, train_loader, optimizer, scheduler, losses, args, device,
                                                 desc=f"epoch {epoch + 1}/{args.epochs} train")}
        message = (f"Epoch {epoch} | train loss {row['train_loss']:.4f} "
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
        if args.subset is not None:
            print("WARNING: --subset is set, so this submission does not cover every hidden-test event.", flush=True)
        write_submission(model, submission_loader, run_dir / "submission.pt", device)


if __name__ == "__main__":
    main()
