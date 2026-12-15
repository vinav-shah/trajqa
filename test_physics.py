"""
Simulator vs theory, and the label rules on hand-built trajectories.

  (3) p(x) ~ exp(-U/T)                    test_boltzmann
  (4) <dx^2> ~ 2 T Dt                     test_short_time_diffusion
  (5) k = 2 sqrt(2) h / pi * exp(-h/T)    test_kramers_rate

pytest -q test_physics.py    (~15 s)
"""
import numpy as np
import pytest

from simulate import boltzmann, count_crossings, kramers_rate, left_tenths, simulate

DT, STRIDE, BURN = 0.0005, 20, 4000  # simulate.py defaults


def test_boltzmann():
    rng = np.random.default_rng(0)
    h, T = 2.0, 1.0
    x = simulate(np.full(2000, T), np.full(2000, h), 4096, DT, STRIDE, BURN, rng)
    edges = np.linspace(-2, 2, 81)
    hist, _ = np.histogram(x, bins=edges, density=True)
    centers = 0.5 * (edges[1:] + edges[:-1])
    theory = boltzmann(np.linspace(-2.5, 2.5, 5001), h, T)
    theory = np.interp(centers, np.linspace(-2.5, 2.5, 5001), theory)
    # peak density is ~0.7, so this is about 3% at the peaks
    assert np.abs(hist - theory).max() < 0.02
    # and the two wells should be equally populated
    assert abs((x < 0).mean() - 0.5) < 0.02


def test_short_time_diffusion():
    rng = np.random.default_rng(1)
    h, T = 2.0, 1.0
    # stride 1: lag = one integration step, 8 h Dt = 0.008
    x = simulate(np.full(500, T), np.full(500, h), 4096 * 4, DT, 1, BURN, rng).astype(np.float64)
    msd = (np.diff(x, axis=1) ** 2).mean()
    assert msd == pytest.approx(2 * T * DT, rel=0.03)
    # at the saved spacing (Dt = 0.01, 8 h Dt = 0.16) the drift is not negligible any more.
    # plain 2 T Dt overshoots, and the second-order form 2 T Dt - T Dt^2 <U''> should hold.
    # this is the correction oracle.py uses.
    lag = STRIDE
    msd5 = ((x[:, lag:] - x[:, :-lag]) ** 2).mean()
    curvature = (h * (12 * x**2 - 4)).mean()
    assert msd5 < 0.97 * 2 * T * DT * lag
    assert msd5 == pytest.approx(2 * T * DT * lag - T * (DT * lag) ** 2 * curvature, rel=0.03)


@pytest.mark.parametrize("ratio", [3.0, 4.0, 5.0])
def test_kramers_rate(ratio):
    rng = np.random.default_rng(2)
    T = 0.5  # so h <= 2.5 and simulate()'s stability assert passes
    h, n, frames = ratio * T, 256, 40000
    x = simulate(np.full(n, T), np.full(n, h), frames, DT, STRIDE, BURN, rng)
    rate = count_crossings(x).sum() / (n * frames * DT * STRIDE)
    # measured rate comes out 7-8% under Kramers at these barriers
    assert rate == pytest.approx(kramers_rate(h, T), rel=0.2)


def test_crossing_count_on_hand_built_trajectories():
    left, right, top = [-1.0] * 5, [1.0] * 5, [0.2, -0.3, 0.1, -0.1, 0.4]
    # left -> messing around at the top -> right -> left -> right = 3
    three = np.array([left + top + right + left + top + top + right])
    assert count_crossings(three).tolist() == [3]
    # leaves the left well, wanders over x = 0, comes back = 0
    back = np.array([left + top + left + [0.45, -0.45] * 3 + left])
    assert count_crossings(back).tolist() == [0]
    jitter = np.array([[0.1, -0.1] * 20])
    assert count_crossings(jitter).tolist() == [0]
    # starting between the core sets: first entry into one doesn't count
    start_mid = np.array([[0.0, 0.2] + right + left])
    assert count_crossings(start_mid).tolist() == [1]


def test_left_fraction():
    x = np.array([[-1.0] * 3 + [1.0] * 7, [-1.0] * 10, [1.0] * 10])
    assert left_tenths(x).tolist() == [3, 10, 0]
