"""
Overdamped Langevin dynamics in a double well. Reduced units, friction = kB = 1.

  (1) dx = -U'(x) dt + sqrt(2T) dW,   U(x) = h (x^2 - 1)^2
  (2) x[n+1] = x[n] - U'(x[n]) dt + sqrt(2 T dt) xi[n]     (Euler-Maruyama)
  (3) p(x) ~ exp(-U(x)/T)
  (4) <dx^2> ~ 2 T Dt          for lag Dt << 1/(8h)
  (5) k = 2 sqrt(2) h / pi * exp(-h/T)                     (Kramers, h/T > 3 or so)

(3)-(5) are what test_physics.py checks.

usage:
  python simulate.py
  python simulate.py --stride 400 --n-frames 204 --out data_sparse.npz
  python simulate.py --plot figure.png
"""
import math
import time
from dataclasses import dataclass

import numpy as np
import tyro


@dataclass
class Args:
    seed: int = 0
    n_traj: int = 22000
    """number of trajectories (regress.py / trajqa.py hold out the last 2000 for test)"""
    n_frames: int = 4096
    """saved frames per trajectory"""
    dt: float = 0.0005
    """integration step. 0.002 is stable too, but EM runs slightly hot (variance up by
    ~4*h*dt) and I could see that as a 1-2% bias in the oracle's T"""
    stride: int = 20
    """save every `stride` steps -> frame spacing Dt = 0.01"""
    burn_in: int = 4000
    """steps thrown away before the first saved frame"""
    t_min: float = 0.4
    t_max: float = 1.2
    h_min: float = 1.0
    h_max: float = 3.0
    n_t_bins: int = 4
    """answer bins for T. with 8 the oracle only gets 87%"""
    n_h_bins: int = 5
    """answer bins for h"""
    core: float = 0.5
    """core sets are x < -core and x > core"""
    max_count: int = 10
    """crossing counts are capped here ("10 or more")"""
    out: str = "data.npz"
    plot: str = ""
    """if set, also save the physics figure to this path"""


def force(x, h):
    return -4.0 * h * x * (x * x - 1.0)  # -U'(x)


def simulate(T, h, n_frames, dt, stride, burn_in, rng):
    """Eq. (2) for len(T) trajectories at once. Returns float32 (n_traj, n_frames)."""
    T, h = np.asarray(T, np.float64), np.asarray(h, np.float64)
    # U'' = h (12 x^2 - 4): 8h at the bottom of a well, ~23h at |x| = 1.5 which is about
    # as far out as the particle gets. keep dt * U'' under 0.2
    assert dt * 23.0 * h.max() < 0.2, "dt too large for the stiffest well"
    x = rng.choice([-1.0, 1.0], size=T.shape)  # start in a random well
    amp = np.sqrt(2.0 * T * dt)
    frames = np.empty((len(T), n_frames), np.float32)
    # vectorized over trajectories, plain loop over time
    for step in range(-burn_in, n_frames * stride):
        x = x + force(x, h) * dt + amp * rng.standard_normal(T.shape)
        if step >= 0 and step % stride == 0:
            frames[:, step // stride] = x
    return frames


def count_crossings(x, core=0.5):
    """Number of transitions between the core sets x < -core and x > core.

    Sign changes of x overcount badly, since the particle recrosses 0 many times on its
    way over the barrier. So: tag each frame -1 / +1 / 0 (0 = in neither core set),
    forward-fill the zeros with the last core set visited, and count changes of the tag.
    """
    tag = (x > core).astype(np.int8) - (x < -core).astype(np.int8)
    last_idx = np.where(tag != 0, np.arange(x.shape[1]), 0)
    last_idx = np.maximum.accumulate(last_idx, axis=1)  # index of most recent tagged frame
    last = np.take_along_axis(tag, last_idx, axis=1)  # stays 0 until the first core visit
    return ((last[:, 1:] != last[:, :-1]) & (last[:, :-1] != 0)).sum(axis=1)


def left_tenths(x):
    # fraction of frames with x < 0, in tenths (0..10)
    return np.round((x < 0).mean(axis=1) * 10).astype(np.int64)


def to_bin(value, lo, hi, n_bins):
    return np.clip(((value - lo) / (hi - lo) * n_bins).astype(np.int64), 0, n_bins - 1)


def make_labels(x, T, h, args):
    # class index per question, columns: crossings, left, temperature, barrier
    return np.stack(
        [
            np.minimum(count_crossings(x, args.core), args.max_count),
            left_tenths(x),
            to_bin(T, args.t_min, args.t_max, args.n_t_bins),
            to_bin(h, args.h_min, args.h_max, args.n_h_bins),
        ],
        axis=1,
    )


def kramers_rate(h, T):
    # eq. (5), using U''(1) = 8h and U''(0) = -4h
    return 2.0 * math.sqrt(2.0) * h / math.pi * np.exp(-h / T)


def boltzmann(grid, h, T):
    # eq. (3), normalized on a uniform grid
    p = np.exp(-h * (grid**2 - 1.0) ** 2 / T)
    return p / (p.sum() * (grid[1] - grid[0]))


def plot_physics(path, args, rng):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    h, T = 2.0, 1.0
    x = simulate(np.full(512, T), np.full(512, h), args.n_frames, args.dt, args.stride, args.burn_in, rng)
    t = np.arange(args.n_frames) * args.dt * args.stride
    ax[0].plot(t, x[0], lw=0.5, color="#33658a")
    for c in (-args.core, args.core):
        ax[0].axhline(c, color="gray", lw=0.8, ls="--")
    ax[0].set(xlabel="time", ylabel="x", title=f"h = {h:g}, T = {T:g}: {count_crossings(x[:1], args.core)[0]} crossings")
    grid = np.linspace(-2, 2, 401)
    ax[1].hist(x.ravel(), bins=80, range=(-2, 2), density=True, color="#86bbd8", label="simulated")
    ax[1].plot(grid, boltzmann(grid, h, T), color="#f26419", label=r"$e^{-U(x)/T}/Z$")
    ax[1].set(xlabel="x", ylabel="density", title="Stationary distribution")
    ax[1].legend(frameon=False)
    ratios = np.array([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    rates = []
    for r in ratios:  # T = 0.5 and h = r/2, long runs so the slow rates still get events
        xl = simulate(np.full(256, 0.5), np.full(256, r / 2), 40000, args.dt, args.stride, args.burn_in, rng)
        rates.append(count_crossings(xl, args.core).sum() / (256 * 40000 * args.dt * args.stride))
    ax[2].semilogy(ratios, kramers_rate(ratios / 2, 0.5), color="#f26419", label="Kramers")
    ax[2].semilogy(ratios, rates, "o", color="#33658a", label="simulated")
    ax[2].set(xlabel="h / T", ylabel="crossing rate (T = 0.5)", title="Barrier crossing rate")
    ax[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    args = tyro.cli(Args)
    rng = np.random.default_rng(args.seed)
    # uniform T and h, so the T and h answer bins are balanced and the question text
    # can't give the answer away
    T = rng.uniform(args.t_min, args.t_max, args.n_traj)
    h = rng.uniform(args.h_min, args.h_max, args.n_traj)
    start = time.time()
    x = simulate(T, h, args.n_frames, args.dt, args.stride, args.burn_in, rng)
    labels = make_labels(x, T, h, args)
    np.savez(
        args.out,
        x=x,
        T=T.astype(np.float32),
        h=h.astype(np.float32),
        labels=labels,
        dt_save=args.dt * args.stride,
        t_edges=np.linspace(args.t_min, args.t_max, args.n_t_bins + 1),
        h_edges=np.linspace(args.h_min, args.h_max, args.n_h_bins + 1),
        core=args.core,
        max_count=args.max_count,
        seed=args.seed,
    )
    print(f"seed {args.seed}: wrote {args.n_traj} trajectories x {args.n_frames} frames to {args.out} in {time.time() - start:.0f}s")
    for name, col in zip(["crossings", "left", "temperature", "barrier"], labels.T):
        print(f"  {name:12s} class counts {np.bincount(col).tolist()}")
    if args.plot:
        plot_physics(args.plot, args, rng)
