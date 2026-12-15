"""
Classical estimators for the four questions, plus the majority baseline. These are the
numbers the learned models get compared to.

Crossings and left fraction are functions of the saved frames, so they're just recomputed.
T and h are hidden and have to be estimated. With V(x) = (x^2 - 1)^2 and U = h V:

  (6) <U'^2> = T <U''>   =>   r = h/T = <V''> / <V'^2>
  (7) <dx^2> = 2 T Dt [1 - (r T Dt) <V''>/2 + (r T Dt)^2 <V''^2>/6]
  (8) h = r T

(6) is integration by parts against exp(-U/T). Positions only, so the histogram gives you
h/T and that's all. (7) is the stationary mean squared increment expanded in the frame
spacing Dt. The leading term is eq. (4). I need the next two because at Dt = 0.01 the
pull back toward the well bottom makes plain <dx^2>/(2 Dt) come out 3-8% low.
For Dt > 1/(8h) the series doesn't converge, so don't trust this on sparse frames.

usage:
  python oracle.py
  python oracle.py --data data_sparse.npz --variant sparse
"""
import csv
import os
from dataclasses import dataclass

import numpy as np
import tyro

QUESTIONS = ["crossings", "left", "temperature", "barrier"]


@dataclass
class Args:
    data: str = "data.npz"
    n_test: int = 2000
    """the last n_test trajectories are the test split"""
    variant: str = "main"
    """name for this row in results.csv"""
    results: str = "results.csv"


def count_crossings(x, core):
    # same rule as simulate.py
    tag = (x > core).astype(np.int8) - (x < -core).astype(np.int8)
    last_idx = np.maximum.accumulate(np.where(tag != 0, np.arange(x.shape[1]), 0), axis=1)
    last = np.take_along_axis(tag, last_idx, axis=1)
    return ((last[:, 1:] != last[:, :-1]) & (last[:, :-1] != 0)).sum(axis=1)


def estimate_T_h(x, dt_save):
    x = x.astype(np.float64)
    v2 = 12 * x**2 - 4  # V''
    mean_v2, mean_v2sq = v2.mean(axis=1), (v2**2).mean(axis=1)
    mean_v1sq = (16 * x**2 * (x**2 - 1) ** 2).mean(axis=1)  # <V'^2>
    r = mean_v2 / mean_v1sq  # eq. (6)
    msd = (np.diff(x, axis=1) ** 2).mean(axis=1)
    tau = msd / 2  # tau = T * Dt, start from eq. (4)
    for _ in range(50):  # fixed point of eq. (7)
        u = r * tau
        # clip is only hit on sparse frames, where the expansion is garbage anyway
        tau = msd / (2 * np.clip(1 - u * mean_v2 / 2 + u**2 * mean_v2sq / 6, 0.05, None))
    T = tau / dt_save
    return T, r * T


def to_bin(value, edges):
    return np.clip(np.searchsorted(edges, value, side="right") - 1, 0, len(edges) - 2)


def oracle_answers(x, dt_save, t_edges, h_edges, core, max_count):
    T, h = estimate_T_h(x, dt_save)
    return np.stack(
        [
            np.minimum(count_crossings(x, core), max_count),
            np.round((x < 0).mean(axis=1) * 10).astype(np.int64),
            to_bin(T, t_edges),
            to_bin(h, h_edges),
        ],
        axis=1,
    )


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
    d = np.load(args.data)
    labels, seed = d["labels"], int(d["seed"])
    train, test = labels[: -args.n_test], labels[-args.n_test :]

    # majority baseline: most common training label per question
    majority = np.array([np.bincount(col).argmax() for col in train.T])
    acc_majority = (test == majority).mean(axis=0)

    answers = oracle_answers(
        d["x"][-args.n_test :], float(d["dt_save"]), d["t_edges"], d["h_edges"], float(d["core"]), int(d["max_count"])
    )
    acc_oracle = (answers == test).mean(axis=0)

    T_hat, h_hat = estimate_T_h(d["x"][-args.n_test :], float(d["dt_save"]))
    T, h = d["T"][-args.n_test :], d["h"][-args.n_test :]
    print(f"{args.data}: {args.n_test} test trajectories, frame spacing {float(d['dt_save']):g}")
    print(f"  T_hat / T = {np.mean(T_hat / T):.3f} +- {np.std(T_hat / T):.3f}   (theory: +- sqrt(2/N) = {np.sqrt(2 / d['x'].shape[1]):.3f})")
    print(f"  h_hat / h = {np.mean(h_hat / h):.3f} +- {np.std(h_hat / h):.3f}")
    print(f"  {'':10s}" + "".join(f"{q:>13s}" for q in QUESTIONS))
    for name, acc in [("majority", acc_majority), ("oracle", acc_oracle)]:
        print(f"  {name:10s}" + "".join(f"{a:13.3f}" for a in acc))
        log_result(args.results, name, args.variant, seed, "all", acc)
