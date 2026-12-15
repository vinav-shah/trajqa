"""
Trajectory QA with a frozen GPT-2. A small encoder turns the trajectory into 64 soft
tokens, one linear layer maps them into GPT-2's embedding space, and they get spliced
into the prompt:

  Trajectory: [64 soft tokens] Question: <q> Answer: <y><eos>

  (10) loss = -sum_{t in answer} log p_lm(y_t | soft tokens, q, y_<t)

Only the encoder and the projector train (~2.6M params). The LM never changes, so
whatever is known about the trajectory has to be in the soft tokens.

usage:
  python trajqa.py --seed 1
  python trajqa.py --overfit 64 --steps 600     # sanity check
  python trajqa.py --question-only --variant question_only --steps 500    # should be at chance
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
import tyro
from transformers import AutoModelForCausalLM, AutoTokenizer

QUESTIONS = ["crossings", "left", "temperature", "barrier"]
PREFIX = "Trajectory:"
QUESTION_TEXT = [
    " Question: How many times did it cross the barrier? Answer:",
    " Question: What fraction of time was spent in the left well? Answer:",
    " Question: What was the temperature? Answer:",
    " Question: What was the barrier height? Answer:",
]


@dataclass
class Args:
    seed: int = 1
    data: str = "data.npz"
    variant: str = "main"
    """name for this run in results.csv and the log file"""
    lm: str = "gpt2"
    """any causal LM on the HF hub"""
    n_test: int = 2000
    """the last n_test trajectories are the test split"""
    steps: int = 3000
    batch_size: int = 64
    """trajectories per step, each with one random question"""
    lr: float = 3e-4
    warmup: int = 300
    weight_decay: float = 0.01
    width: int = 256
    layers: int = 3
    heads: int = 4
    n_tokens: int = 64
    """soft tokens per trajectory. patch length = n_frames // n_tokens"""
    # ablations
    normalize_per_trajectory: bool = False
    """z-score each trajectory separately"""
    no_dx: bool = False
    """drop the increment channel"""
    holdout: bool = False
    """drop T in [0.7, 0.9], h in [1.8, 2.2] from training"""
    question_only: bool = False
    """feed zeros instead of the trajectory"""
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


class Adapter(nn.Module):
    # everything that trains: encoder + projector

    def __init__(self, patch_dim, lm_width, token_norm, args):
        super().__init__()
        self.encoder = Encoder(patch_dim, args.n_tokens, args.width, args.layers, args.heads)
        self.projector = nn.Linear(args.width, lm_width)
        # encoder output has norm ~sqrt(width) (it ends in a LayerNorm). rescale the
        # projector so soft tokens start out with the same norm as real token embeddings,
        # otherwise the LM sees inputs way outside anything it was trained on
        with torch.no_grad():
            probe = self.projector(torch.randn(1024, args.width))
            self.projector.weight.mul_(token_norm / probe.norm(dim=-1).mean())
            self.projector.bias.zero_()

    def forward(self, patches):
        return self.projector(self.encoder(patches))


def build_text_tables(tokenizer, answers, device):
    """ids / labels / mask for every (question, answer) pair, shape (4, n_answers, length).

    [q, c] is the text after the soft tokens when question q has answer c:
    question + answer + eos, right-padded.
    """
    eos = tokenizer.eos_token_id
    rows = [[(tokenizer(QUESTION_TEXT[q]).input_ids, tokenizer(a).input_ids + [eos]) for a in answers[q]] for q in range(4)]
    length = max(len(qi) + len(ai) for row in rows for qi, ai in row)
    n_max = max(len(a) for a in answers)
    ids = torch.full((4, n_max, length), eos, dtype=torch.long)
    labels = torch.full((4, n_max, length), -100, dtype=torch.long)
    mask = torch.zeros((4, n_max, length), dtype=torch.long)
    for q, row in enumerate(rows):
        for c, (qi, ai) in enumerate(row):
            n = len(qi) + len(ai)
            ids[q, c, :n] = torch.tensor(qi + ai)
            # -100 on the question and the padding, so the loss only sees the answer
            labels[q, c, len(qi) : n] = torch.tensor(ai)
            mask[q, c, :n] = 1
    question_len = [len(row[0][0]) for row in rows]
    return ids.to(device), labels.to(device), mask.to(device), question_len


def splice(lm, prefix_ids, soft, text_ids, text_labels, text_mask):
    """[prefix][soft tokens][question + answer] as one sequence of embeddings.

    Text goes through the LM's embedding table, the soft tokens go in as they are.
    Returns inputs_embeds, labels, attention mask. Labels are -100 on prefix and soft
    tokens (text_labels already has -100 on the question).
    """
    embed = lm.get_input_embeddings()
    batch = soft.shape[0]
    prefix = embed(prefix_ids).expand(batch, -1, -1)
    n_context = prefix.shape[1] + soft.shape[1]
    inputs = torch.cat([prefix, soft, embed(text_ids)], dim=1)
    labels = torch.cat([text_labels.new_full((batch, n_context), -100), text_labels], dim=1)
    mask = torch.cat([text_mask.new_ones((batch, n_context)), text_mask], dim=1)
    return inputs, labels, mask


def answer_logprob(lm, inputs, labels, mask):
    # log p(answer | everything before it), summed over answer tokens. one number per row
    hidden = lm.base_model(inputs_embeds=inputs, attention_mask=mask).last_hidden_state[:, :-1]
    targets = labels[:, 1:]  # position t predicts token t+1
    keep = targets != -100
    # only run the vocab head at answer positions. full logits are B x L x 50257 floats,
    # a few GB per batch, and this was most of the step time before I noticed
    logits = lm.get_output_embeddings()(hidden[keep])
    logp = torch.log_softmax(logits.float(), dim=-1).gather(-1, targets[keep].unsqueeze(-1)).squeeze(-1)
    return torch.zeros(len(inputs), device=logp.device).index_add(0, keep.nonzero()[:, 0], logp)


def rank_answers(lm, prefix_ids, soft, ids, labels, mask, n_answers):
    """Score every allowed answer to one question with eq. (10), return the argmax.

    ids / labels / mask are that question's slice of the text tables.
    """
    batch = soft.shape[0]
    length = int(mask[:n_answers].sum(-1).max())  # drop padding this question doesn't need
    tile = lambda table: table[:n_answers, :length].repeat(batch, 1)
    inputs, lab, attn = splice(lm, prefix_ids, soft.repeat_interleave(n_answers, dim=0), tile(ids), tile(labels), tile(mask))
    return answer_logprob(lm, inputs, lab, attn).view(batch, n_answers).argmax(dim=1)


def generation_matches(lm, prefix_ids, soft, target_ids, question_len, eos):
    """Greedy decode after "Answer:" and check exact match with the true answer.

    target_ids = question + true answer per trajectory. All prompts for a given question
    have the same length, so no padding is needed.
    """
    embed = lm.get_input_embeddings()
    question, target = target_ids[:, :question_len], target_ids[:, question_len:]
    seq = torch.cat([embed(prefix_ids).expand(len(soft), -1, -1), soft, embed(question)], dim=1)
    generated = []
    for _ in range(target.shape[1]):
        last = lm.base_model(inputs_embeds=seq).last_hidden_state[:, -1]
        generated.append(lm.get_output_embeddings()(last).argmax(dim=-1))
        seq = torch.cat([seq, embed(generated[-1]).unsqueeze(1)], dim=1)
    # has to match through the eos, whatever comes after doesn't matter
    after_eos = (target == eos).cumsum(1).cumsum(1) > 1
    return ((torch.stack(generated, dim=1) == target) | after_eos).all(dim=1)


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
    run = f"trajqa_{args.variant}_s{args.seed}"
    print(f"{run}: seed {args.seed}, device {args.device}, lm {args.lm}")

    d = np.load(args.data)
    x = torch.tensor(d["x"], device=args.device)
    labels = torch.tensor(d["labels"], device=args.device)
    dt_save = float(d["dt_save"])
    in_block = torch.tensor((np.abs(d["T"] - 0.8) <= 0.1) & (np.abs(d["h"] - 2.0) <= 0.2), device=args.device)
    is_test = torch.arange(len(x), device=args.device) >= len(x) - args.n_test
    train_idx = torch.nonzero(~is_test & ~(in_block & args.holdout)).squeeze(1)
    test_idx = torch.nonzero(is_test).squeeze(1)
    if args.overfit:
        train_idx = test_idx = train_idx[: args.overfit]

    # answer strings per question. T and h bins are called by their centers
    centers = lambda edges: [f" {c:.1f}" for c in (edges[1:] + edges[:-1]) / 2]
    max_count = int(d["max_count"])
    answers = [
        [f" {n}" for n in range(max_count)] + [f" {max_count} or more"],
        [f" {n / 10:.1f}" for n in range(11)],
        centers(d["t_edges"]),
        centers(d["h_edges"]),
    ]

    tokenizer = AutoTokenizer.from_pretrained(args.lm)
    lm = AutoModelForCausalLM.from_pretrained(args.lm).to(args.device)
    # frozen, and eval() so dropout is off. requires_grad_(False) only skips grads for
    # the LM weights, they still flow back through it to the soft tokens
    lm.eval().requires_grad_(False)
    embed = lm.get_input_embeddings()
    prefix_ids = torch.tensor([tokenizer(PREFIX).input_ids], device=args.device)
    text_ids, text_labels, text_mask, question_len = build_text_tables(tokenizer, answers, args.device)

    def patches_for(frames):
        patches = featurize(frames, dt_save, args.n_tokens, args.normalize_per_trajectory, args.no_dx)
        # question-only: encoder sees zeros, so the soft tokens are just a learned prompt.
        # it can pick up how common each answer is and nothing more
        return torch.zeros_like(patches) if args.question_only else patches

    model = Adapter(patches_for(x[:1]).shape[-1], embed.weight.shape[1], embed.weight.norm(dim=-1).mean().item(), args).to(args.device)
    print(f"  {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M trainable parameters, {len(train_idx)} training trajectories")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * s / args.steps))
    )

    @torch.no_grad()
    def evaluate(idx, greedy=False):
        # two (len(idx), 4) arrays of 0/1: ranked answers, and greedy exact match
        model.eval()
        ranked, exact = [], []
        for chunk in idx.split(16):
            soft = model(patches_for(x[chunk]))
            ranked.append(torch.stack([rank_answers(lm, prefix_ids, soft, text_ids[q], text_labels[q], text_mask[q], len(answers[q])) for q in range(4)], dim=1) == labels[chunk])
            if greedy:
                exact.append(torch.stack([generation_matches(lm, prefix_ids, soft, text_ids[q, labels[chunk, q]], question_len[q], tokenizer.eos_token_id) for q in range(4)], dim=1))
        model.train()
        return torch.cat(ranked).float(), torch.cat(exact if greedy else ranked).float()

    os.makedirs(args.log_dir, exist_ok=True)
    log_file = open(os.path.join(args.log_dir, run + ".csv"), "w", newline="", buffering=1)
    log = csv.writer(log_file)
    log.writerow(["step", "loss"] + [f"test_{q}" for q in QUESTIONS])
    start = time.time()
    for step in range(1, args.steps + 1):
        idx = train_idx[torch.randint(len(train_idx), (min(args.batch_size, len(train_idx)),), device=args.device)]
        # one random question per trajectory. the LM forward/backward is nearly all of
        # the step time, so this gets 4x more trajectories per second than asking all four
        q = torch.randint(4, (len(idx),), device=args.device)
        frames, y = augment(x[idx], labels[idx])
        y = y[torch.arange(len(idx)), q]
        soft = model(patches_for(frames))
        inputs, lab, mask = splice(lm, prefix_ids, soft, text_ids[q, y], text_labels[q, y], text_mask[q, y])
        loss = -answer_logprob(lm, inputs, lab, mask).sum() / (lab != -100).sum()  # eq. (10)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % 50 == 0:
            quick = step % 1000 == 0 and step < args.steps
            acc = evaluate(test_idx[:200])[0].mean(0).tolist() if quick else [""] * 4
            log.writerow([step, f"{loss.item():.4f}"] + acc)
            if quick or step % 250 == 0:
                print(f"  step {step:5d}  loss {loss.item():.3f}  " + ("test[:200] " + "  ".join(f"{n} {a:.3f}" for n, a in zip(QUESTIONS, acc)) if quick else "") + f"  ({time.time() - start:.0f}s)", flush=True)

    ranked, exact = evaluate(test_idx, greedy=True)
    torch.save(model.state_dict(), os.path.join(args.log_dir, run + ".pt"))
    splits = [("all", torch.ones_like(in_block[test_idx]))]
    if not args.overfit:  # inside / outside the (T, h) block that --holdout drops
        splits += [("inside", in_block[test_idx]), ("outside", ~in_block[test_idx])]
    for system, correct in [("trajqa", ranked), ("trajqa_greedy", exact)]:
        for split, keep in splits:
            acc = correct[keep].mean(0).tolist()
            print(f"  final {system:13s} {split:8s}" + "".join(f"{n} {a:.3f}  " for n, a in zip(QUESTIONS, acc)))
            if not args.overfit:
                log_result(args.results, system, args.variant, args.seed, split, acc)
