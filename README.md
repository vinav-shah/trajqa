# trajqa

Can a frozen GPT-2 answer physics questions about a trajectory if you train a small encoder in front of it? I simulate a particle hopping between two wells, ask four questions about each trajectory, and compare three things: classical estimators, the encoder with plain classification heads, and the encoder feeding soft tokens into GPT-2.

Single-file scripts in the style of [CleanRL](https://github.com/vwxyzjn/cleanrl). Nothing imports from anything else (except the tests), so the encoder is copy-pasted between `regress.py` and `trajqa.py`.

## Results

Test accuracy (%), mean ± std over 3 seeds. 20k training trajectories, 2k test.

| | crossings | left fraction | temperature | barrier |
|---|---|---|---|---|
| majority answer | 26.0 | 17.5 | 24.4 | 19.7 |
| question only (no trajectory) | 26.0 ± 0.0 | 17.5 ± 0.0 | 25.5 ± 0.6 | 19.6 ± 0.1 |
| `oracle.py` | 100 | 100 | 94.2 | 78.8 |
| `regress.py` | 67.9 ± 1.2 | 96.2 ± 0.4 | 92.8 ± 0.1 | 70.2 ± 1.1 |
| `trajqa.py` | 65.5 ± 1.0 | 93.5 ± 0.2 | 89.8 ± 0.8 | 55.7 ± 0.3 |

![trajectory, stationary distribution, crossing rate](figure.png)

The question-only row is the leak check: with the trajectory zeroed out the model lands on the majority rate, so the question wording isn't giving answers away.

Temperature is close to as good as it can be. The oracle's 94% is set by the sampling error of the estimator (see below), and the encoder is within 1.5 points of that.

Going through GPT-2 costs 2-3 points on three of the questions and 15 on barrier height. I trained `trajqa.py` for 3k steps and `regress.py` for 10k, so some of that is probably just training time. I haven't separated the two.

Crossing count is the one I can't explain. The label is an exact function of the input and both models are ~32 points short. I tried 4x more training data and it didn't move.

The `trajqa.py` numbers are from ranking the allowed answers by log-likelihood. Exact match under greedy decoding is within 0.2 points everywhere.

## Running it

```
pip install -r requirements.txt
pytest -q test_physics.py
sh run_all.sh python main
```

`run_all.sh` just calls the scripts in order (simulate, oracle, 3 seeds of each model, the ablations) and skips anything that already finished. `main` stops before the GPT-2 ablations, `all` runs those too. Each script also runs on its own, e.g. `python trajqa.py --seed 1`. `make_table.py` prints the tables from `results.csv`.

A `trajqa.py` run is about 50 min on an M4 Pro and about 20 on an A10G. `regress.py` is 6 min on the M4.

## Physics

Overdamped Langevin dynamics in a double well, reduced units (friction and $k_B$ are 1). $T$ is temperature, $h$ is the barrier height.

```math
dx = -U'(x)\,dt + \sqrt{2T}\,dW, \qquad U(x) = h\,(x^2-1)^2 \qquad (1)
```

integrated with Euler-Maruyama,

```math
x_{n+1} = x_n - U'(x_n)\,\delta t + \sqrt{2T\,\delta t}\;\xi_n \qquad (2)
```

Three textbook results that the simulator has to reproduce, each one a test in `test_physics.py`:

```math
p(x) \propto e^{-U(x)/T} \qquad (3)
```

```math
\langle \Delta x^2 \rangle \approx 2T\,\Delta t \quad \text{for } \Delta t \ll 1/(8h) \qquad (4)
```

```math
k = \frac{\sqrt{U''(1)\,|U''(0)|}}{2\pi}\,e^{-h/T} = \frac{2\sqrt2\,h}{\pi}\,e^{-h/T} \qquad (5)
```

The histogram test passes to 0.02 in density (the peaks are at 0.71). The diffusion test passes to 3% at a lag of one integration step. The measured crossing rate is 7-8% below Kramers at $h/T$ = 3, 4, 5, which is fine for a formula that assumes a high barrier.

The reason this setup is interesting: (3) only depends on $h/T$, and (4) only depends on $T$. So the histogram of positions can never tell you $h$ on its own. You need the increments too, and they only measure $T$ if the frames are closer together than the relaxation time $1/(8h)$.

## The four questions

| question | label | answers |
|---|---|---|
| How many times did it cross the barrier? | transitions between $x \lt -0.5$ and $x \gt 0.5$ | 0 ... 9, "10 or more" |
| What fraction of time was spent in the left well? | mean of $(x \lt 0)$, nearest tenth | 0.0 ... 1.0 |
| What was the temperature? | $T$ in 4 bins over [0.4, 1.2] | 0.5, 0.7, 0.9, 1.1 |
| What was the barrier height? | $h$ in 5 bins over [1, 3] | 1.2, 1.6, 2.0, 2.4, 2.8 |

The first two are computable from the frames, so any error is the model's fault. The last two are hidden parameters and even a perfect estimator gets some wrong, which is why there is an oracle.

For crossings, counting sign changes of $x$ doesn't work because the particle recrosses zero many times on its way over. `count_crossings` only counts moves from one core set to the other.

## Oracle

Write $V(x) = (x^2-1)^2$ so $U = hV$. Integrating by parts against (3) gives $\langle U'^2\rangle = T\langle U''\rangle$, so

```math
r = \frac{h}{T} = \frac{\langle V''\rangle}{\langle V'^2\rangle} \qquad (6)
```

from positions alone. For $T$, the naive $\langle\Delta x^2\rangle / 2\Delta t$ is 3-8% low at $\Delta t = 0.01$ because the particle gets pulled back toward the well bottom during the lag. Expanding the stationary mean squared increment to third order in $\Delta t$:

```math
\langle\Delta x^2\rangle = 2T\Delta t\left[1 - \tfrac12 (rT\Delta t)\langle V''\rangle + \tfrac16 (rT\Delta t)^2\langle V''^2\rangle\right] \qquad (7)
```

which I solve for $T$ by fixed-point iteration, and then $h = rT$ (8).

$\hat T$ from $N$ increments should have relative error $\sqrt{2/N}$ = 2.2% at $N$ = 4096. I measure $\hat T/T = 1.005 \pm 0.023$. For the barrier, $\hat h/h = 1.005 \pm 0.068$. It's noisier because $r$ comes from positions, and those only decorrelate once per relaxation time.

## Model

Input is two channels per frame, $x$ and $\Delta x$, scaled by fixed constants. 64 patches of 64 frames, linear patch embedding, 3-layer transformer of width 256, then a linear projector to GPT-2's 768 dimensions. The loss is cross-entropy on the answer tokens only.

GPT-2 is frozen, so everything it knows about a trajectory has to come through the 64 soft tokens. It isn't adding accuracy here. What it gives you is one text interface for all four question types, and `regress.py` is there to measure what that costs.

Things that mattered more than I expected:

- No per-trajectory normalization. The scale of $\Delta x$ *is* the temperature.
- The projector is rescaled at init so soft tokens have the same norm as real token embeddings.
- Augmentation with $x \to -x$ and time reversal, both exact symmetries of (1). Without it the encoder memorized the training set and test accuracy stalled.
- Integration step 0.0005. At 0.002 the integrator's own error showed up as a 1-2% bias in the oracle's $T$.

## Ablations

I wrote each prediction down before running it. Numbers are crossings / left / temperature / barrier, 3 seeds, stds are all under 3 points (they're in `results.csv`).

| change | prediction | `regress.py` | `trajqa.py` | |
|---|---|---|---|---|
| none | | 67.9 / 96.2 / 92.8 / 70.2 | 65.5 / 93.5 / 89.8 / 55.7 | |
| normalize each trajectory | temperature drops to chance, crossings unaffected | 67.1 / 96.1 / 85.7 / 68.8 | 63.9 / 93.7 / 82.1 / 58.0 | half right |
| frames 20x sparser ($\Delta t$ = 0.2) | temperature and barrier drop toward chance | 67.5 / 88.2 / 63.6 / 50.6 | 59.7 / 83.6 / 60.8 / 42.3 | partly |
| no $\Delta x$ channel | temperature gets harder | 69.2 / 97.4 / 85.6 / 70.2 | 65.4 / 95.1 / 59.6 / 47.0 | right |
| 16 soft tokens | crossings degrade first | 68.3 / 91.8 / 87.5 / 54.8 | 63.2 / 92.4 / 86.3 / 46.6 | wrong |
| 4 soft tokens | same | 71.6 / 87.9 / 79.0 / 37.4 | 58.6 / 91.8 / 48.7 / 31.4 | wrong |

Where I was wrong, and my guess at why (I haven't tested these explanations):

Normalizing only cost 7 points of temperature. I think the time it takes $x$ to decorrelate inside a well still gives $h$ after rescaling, and the histogram shape gives $h/T$, so $T$ is still there, just less precisely.

With sparse frames the models stay far above chance while the oracle drops to 26% / 20%. At $\Delta t = 0.2$ the spacing is 1.6 to 4.8 relaxation times, so at low $h$ there's still some correlation between frames and the encoder finds it. The series (7) doesn't converge there, so on this ablation my oracle isn't an upper bound on anything.

With fewer tokens it's temperature and barrier that fall apart, and crossings barely move. Both need a precise average over all 4096 frames, and a linear embedding of a 256- or 1024-frame patch loses most of that.

### Held-out block

Train without $T \in [0.7, 0.9]$, $h \in [1.8, 2.2]$, then test inside and outside that block. Every answer still appears in training, just not that combination.

| | | crossings | left | temperature | barrier |
|---|---|---|---|---|---|
| `regress.py` | inside | 47.7 ± 2.9 | 93.0 ± 0.7 | 93.9 ± 0.7 | 6.4 ± 1.1 |
| `regress.py` | outside | 68.5 ± 0.7 | 96.2 ± 0.0 | 92.4 ± 0.1 | 72.2 ± 2.0 |
| `trajqa.py` | inside | 41.5 ± 0.8 | 93.6 ± 2.3 | 88.0 ± 0.4 | 7.6 ± 2.2 |
| `trajqa.py` | outside | 65.8 ± 0.6 | 93.9 ± 0.3 | 89.2 ± 0.5 | 58.5 ± 0.6 |

Temperature transfers fine. Barrier height inside the block goes from 68% (when the block is in training) to 6%, which is worse than guessing. So the model hasn't learned anything like $h = (h/T)\cdot T$. It has learned which answer goes with which kind of trajectory, and for this block it never saw the right one.

Crossings being low inside the block isn't a transfer problem, it's 49% there even with the block in training. Mid-range parameters give mid-range counts, and those are the hardest to get exactly.

## Limitations

- 1D, Markovian, known functional form. Real MD is seen through projections that are neither.
- Templated questions with a closed answer set. This tests reading a trajectory, not language.
- The LM is small and frozen.
- The crossing-count gap is unexplained.
- `trajqa.py` and `regress.py` got different training budgets.
- The oracle is a moment estimator, not maximum likelihood, and it breaks on sparse frames.
