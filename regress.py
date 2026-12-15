"""
Baseline: the trajectory encoder with a linear head per question, no language model.

  (9) loss = sum_q CE(head_q(mean_t f(x)_t), y_q)

Same encoder as trajqa.py (copied, not imported). Comparing the two shows what going
through the LM costs. Comparing with oracle.py shows what the encoder misses.

usage:
  python regress.py --seed 1
  python regress.py --overfit 64 --steps 1500     # sanity check, loss should go to ~0
"""
import csv
import math
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro

QUESTIONS = ["crossings", "left", "temperature", "barrier"]


@dataclass
class Args:
    seed: int = 1
    data: str = "data.npz"
    variant: str = "main"
    """name for this run in results.csv and the log file"""
    n_test: int = 2000
    """the last n_test trajectories are the test split"""
    steps: int = 10000
    batch_size: int = 64
    lr: float = 3e-4
    warmup: int = 300
    weight_decay: float = 0.01
    width: int = 256
    layers: int = 3
    heads: int = 4
    n_tokens: int = 64
    """patches per trajectory. patch length = n_frames // n_tokens"""
    # ablations
    normalize_per_trajectory: bool = False
    """z-score each trajectory separately"""
    no_dx: bool = False
    """drop the increment channel"""
    holdout: bool = False
    """drop T in [0.7, 0.9], h in [1.8, 2.2] from training"""
    overfit: int = 0
    """if > 0, train and eval on this many trajectories only"""
    device: str = "auto"
    results: str = "results.csv"
    log_dir: str = "runs"


def featurize(x, dt_save, n_tokens, normalize_per_trajectory=False, no_dx=False):
    # (B, N) frames -> (B, n_tokens, patch_len * channels)
    dx = torch.diff(x, dim=1, prepend=x[:, :1])
    if normalize_per_trajectory:  # ablation
        x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True)
        dx = dx / dx.std(1, keepdim=True)
    else:
        # global scale only! <dx^2> = 2 T Dt is the temperature signal, per-trajectory
        # normalization would throw it away. x is O(1) already, dx gets divided by its
        # rms at T = 0.8
        dx = dx / math.sqrt(2 * 0.8 * dt_save)
    channels = [x] if no_dx else [x, dx]
    patch_len = x.shape[1] // n_tokens
    frames = torch.stack(channels, dim=-1)[:, : n_tokens * patch_len]
    return frames.reshape(x.shape[0], n_tokens, -1)


def augment(x, y):
    """Random x -> -x and time reversal.

    Both are symmetries of eq. (1): U is even, and equilibrium dynamics is reversible.
    Flipping turns the left fraction f into 1 - f, everything else keeps its label.
    Without this the encoder overfits 20k trajectories in a few epochs.
    """
    flip = torch.rand(len(x), device=x.device) < 0.5
    reverse = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None], -x, x)
    x = torch.where(reverse[:, None], x.flip(1), x)
    y = y.clone()
    y[:, 1] = torch.where(flip, 10 - y[:, 1], y[:, 1])
    return x, y


class Encoder(nn.Module):
    def __init__(self, patch_dim, n_tokens, width, layers, heads):
        super().__init__()
        self.embed = nn.Linear(patch_dim, width)
        self.pos = nn.Parameter(torch.randn(n_tokens, width) * 0.02)
        block = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, patches):
        return self.norm(self.blocks(self.embed(patches) + self.pos))


class Regressor(nn.Module):
    def __init__(self, patch_dim, n_classes, args):
        super().__init__()
        self.encoder = Encoder(patch_dim, args.n_tokens, args.width, args.layers, args.heads)
        self.heads = nn.ModuleList([nn.Linear(args.width, n) for n in n_classes])

    def forward(self, patches):
        pooled = self.encoder(patches).mean(dim=1)
        return [head(pooled) for head in self.heads]


def log_result(path, system, variant, seed, split, accuracy):
    # one row of per-question accuracy. same columns in every script
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["system", "variant", "seed", "split"] + QUESTIONS)
        writer.writerow([system, variant, seed, split] + [f"{a:.4f}" for a in accuracy])


if __name__ == "__main__":
    args = tyro.cli(Args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    run = f"regress_{args.variant}_s{args.seed}"
    print(f"{run}: seed {args.seed}, device {args.device}")

    d = np.load(args.data)
    x = torch.tensor(d["x"], device=args.device)
    labels = torch.tensor(d["labels"], device=args.device)
    dt_save = float(d["dt_save"])
    n_classes = [int(d["max_count"]) + 1, 11, len(d["t_edges"]) - 1, len(d["h_edges"]) - 1]
    in_block = torch.tensor((np.abs(d["T"] - 0.8) <= 0.1) & (np.abs(d["h"] - 2.0) <= 0.2), device=args.device)
    is_test = torch.arange(len(x), device=args.device) >= len(x) - args.n_test
    train_idx = torch.nonzero(~is_test & ~(in_block & args.holdout)).squeeze(1)
    test_idx = torch.nonzero(is_test).squeeze(1)
    if args.overfit:
        train_idx = test_idx = train_idx[: args.overfit]

    def patches_for(frames):
        return featurize(frames, dt_save, args.n_tokens, args.normalize_per_trajectory, args.no_dx)

    model = Regressor(patches_for(x[:1]).shape[-1], n_classes, args).to(args.device)
    print(f"  {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M trainable parameters, {len(train_idx)} training trajectories")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * s / args.steps))
    )

    @torch.no_grad()
    def evaluate(idx):
        # (len(idx), 4) of 0/1
        model.eval()
        correct = []
        for chunk in idx.split(500):
            logits = model(patches_for(x[chunk]))
            correct.append(torch.stack([l.argmax(1) for l in logits], dim=1) == labels[chunk])
        model.train()
        return torch.cat(correct).float()

    os.makedirs(args.log_dir, exist_ok=True)
    log_file = open(os.path.join(args.log_dir, run + ".csv"), "w", newline="", buffering=1)
    log = csv.writer(log_file)
    log.writerow(["step", "loss"] + [f"test_{q}" for q in QUESTIONS])
    start = time.time()
    for step in range(1, args.steps + 1):
        idx = train_idx[torch.randint(len(train_idx), (min(args.batch_size, len(train_idx)),), device=args.device)]
        frames, y = augment(x[idx], labels[idx])
        logits = model(patches_for(frames))
        loss = sum(F.cross_entropy(l, y[:, q]) for q, l in enumerate(logits))  # eq. (9)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % 50 == 0:
            acc = evaluate(test_idx).mean(0).tolist() if step % 500 == 0 or step == args.steps else [""] * 4
            log.writerow([step, f"{loss.item():.4f}"] + acc)
            if acc[0] != "":
                print(f"  step {step:5d}  loss {loss.item():.3f}  test " + "  ".join(f"{q} {a:.3f}" for q, a in zip(QUESTIONS, acc)) + f"  ({time.time() - start:.0f}s)", flush=True)

    correct = evaluate(test_idx)
    if not args.overfit:
        # inside / outside the block of (T, h) that --holdout drops from training
        for split, mask in [("all", torch.ones_like(in_block[test_idx])), ("inside", in_block[test_idx]), ("outside", ~in_block[test_idx])]:
            acc = correct[mask].mean(0).tolist()
            print(f"  final {split:8s}" + "".join(f"{q} {a:.3f}  " for q, a in zip(QUESTIONS, acc)))
            log_result(args.results, "regress", args.variant, args.seed, split, acc)
