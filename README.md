<h1 align="center">🌀 SpiralNet</h1>

<p align="center">
  A neural network built from scratch in <b>pure NumPy</b>: forward pass, backpropagation and gradient descent written by hand,<br>
  verified with a numerical gradient check, and trained to separate two interleaved spirals.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="python">
  <img src="https://img.shields.io/badge/NumPy-only-013243?logo=numpy" alt="numpy">
  <img src="https://img.shields.io/badge/no-PyTorch%20%7C%20TensorFlow%20%7C%20Keras-red" alt="no frameworks">
  <img src="https://img.shields.io/badge/test%20accuracy-99.5%25-brightgreen" alt="accuracy">
  <img src="https://img.shields.io/badge/gradient%20check-passing-brightgreen" alt="gradcheck">
</p>

<p align="center">
  <img src="boundaries.png" alt="Decision boundary at step 0, 1000 and 5000" width="95%">
</p>

> **Project 1 of 5** in a 30-day series of ML projects built from scratch to prepare for ML Engineer roles.

---

## Table of contents

- [Highlights](#highlights)
- [The problem](#the-problem)
- [Results](#results)
- [How it works](#how-it-works)
- [The math](#the-math)
- [Verifying the backprop](#verifying-the-backprop)
- [Experiments](#experiments)
- [Regression mode](#regression-mode)
- [Debugging log](#debugging-log)
- [Design decisions](#design-decisions)
- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [About the author](#about-the-author)

---

## Highlights

| | |
|---|---|
| **Pure NumPy** | No ML framework. Forward pass, backprop and the optimizer are all hand-written. |
| **Verified backprop** | Numerical gradient check on every parameter: relative error about 1e-10 for classification and 1e-11 for regression. |
| **99.5% test accuracy** | On 600 unseen points, versus 52.7% for a single neuron (logistic regression). |
| **One engine, two tasks** | A task switch turns the same network into a regressor (sigmoid + BCE, or identity + MSE). |
| **Honest experiments** | Learning-rate, width and initialization sweeps, with the failures explained and the limits stated. |

## The problem

Two spiral arms wind around each other, with a little Gaussian noise. No straight line can separate them, so a linear model is stuck near chance. The network has to learn a curved, winding decision boundary.

- 600 training points and 600 test points, 300 per class
- Test points use a different random seed **and** random positions along the arms, so the test set is genuinely unseen
- Noise `sigma = 0.03`. At `0.1` the arms overlap into a blob and no model could reach 99%

## Results

### Classification

| Model | Train accuracy | Test accuracy |
|---|---|---|
| Logistic regression (single neuron) | 51.2% | 52.7% |
| **SpiralNet** (2 → 32 → 32 → 1) | **100%** | **99.5%** |

Across 5 independently generated test sets (seeds 1 to 5), SpiralNet scored **99.5, 99.3, 100, 99.2 and 99.8%**. That measures variation in the test data only. The network was trained once.

| Loss curve | Regression fit |
|---|---|
| <img src="loss.png" alt="loss curve" width="100%"> | <img src="regression.png" alt="regression fit" width="100%"> |

**Reading the loss curve:** a long plateau near 0.55 to 0.6, a wobble from about step 1,200, one spike to about 2.26 near step 1,790, then a smooth fall to about 0.003. Full-batch gradient descent has no sampling noise, so a spike points at the step size. It is most likely a single overshoot at `lr = 0.5`, and the network recovers on its own.

**Reading the boundaries:** step 0 is an arbitrary split, step 1000 starts to reach into the arms (loss about 0.56), and step 5000 follows both arms. The straight edges far from the data are expected, since a ReLU network is piecewise linear and the data gives no guidance there.

## How it works

```mermaid
flowchart LR
    X["X<br/>(N, 2)"] --> L1["Dense 2→32<br/>+ ReLU"]
    L1 --> L2["Dense 32→32<br/>+ ReLU"]
    L2 --> L3["Dense 32→1"]
    L3 --> S{"task"}
    S -->|classification| P["sigmoid → p"]
    S -->|regression| R["identity → ŷ"]
    P --> LOSS1["BCE loss"]
    R --> LOSS2["0.5 · MSE loss"]
```

| Layer | Weights | Bias | Output shape |
|---|---|---|---|
| 1 | `W1 (2, 32)` | `b1 (1, 32)` | `(N, 32)` |
| 2 | `W2 (32, 32)` | `b2 (1, 32)` | `(N, 32)` |
| 3 | `W3 (32, 1)` | `b3 (1, 1)` | `(N, 1)` |

Total: **1,185 parameters** (64 + 32 + 1,024 + 32 + 32 + 1).

- **Initialization:** He, `W ~ N(0, 2 / fan_in)`, with zero biases
- **Optimizer:** plain full-batch gradient descent, `W -= lr * dW`, `lr = 0.5`, 5,000 steps
- **Training step:** `forward → loss → backward → step`, each its own method, so `forward` can be reused for prediction, plotting and gradient checking without side effects

## The math

<details>
<summary><b>Sigmoid + binary cross-entropy gives <code>(p − y) / N</code></b></summary>

For one point, with `p = σ(z)` and `L = −[y ln p + (1−y) ln(1−p)]`:

```
∂L/∂p = −y/p + (1−y)/(1−p) = (p − y) / (p(1−p))
∂p/∂z = σ'(z) = p(1−p)

∂L/∂z = (p − y)/(p(1−p)) · p(1−p) = p − y
```

The `p(1−p)` factors cancel. Averaging over `N` points puts a `1/N` in front, so `dZ3 = (p − y) / N`.
</details>

<details>
<summary><b>Identity + MSE gives <code>(ŷ − y) / N</code></b></summary>

With `L = 0.5 · mean((ŷ − y)²)` and `ŷ = z`:

```
∂L/∂ŷ = (ŷ − y) / N      (the 0.5 cancels the 2 from the square)
∂ŷ/∂z = 1                (identity)

∂L/∂z = (ŷ − y) / N
```

Without the `0.5`, the gradient carries a stray factor of 2. In both cases the output nonlinearity and the loss are a matched pair, and the result is simply *prediction minus target*.
</details>

<details>
<summary><b>Backprop through the hidden layers</b></summary>

Each layer repeats the same four moves, starting from `dZ3`:

```
dW  = (input to this layer)ᵀ @ dZ
db  = sum of dZ over the rows
dA  = dZ @ Wᵀ                     # send the error down
dZ_prev = dA * (Z_prev > 0)       # ReLU derivative: 1 where Z > 0, else 0
```

The `1/N` enters once, in `dZ3`, and reaches every layer through the chain rule. Dividing again at a lower layer would be a bug.
</details>

## Verifying the backprop

`gradcheck.py` compares each analytic gradient with a centered finite difference, `(L(w+ε) − L(w−ε)) / 2ε` with `ε = 1e-5`, and prints the relative error.

| Parameter | Classification | Regression |
|---|---|---|
| W1 | 2.1e-10 | 5.6e-12 |
| W2 | 1.2e-10 | 1.1e-11 |
| W3 | 3.3e-11 | 4.3e-12 |
| b1 | 6.0e-11 | 2.0e-11 |
| b2 | 5.4e-07 | 9.2e-12 |
| b3 | 2.4e-11 | 2.6e-12 |

Below 1e-7 is excellent and above 1e-3 means a bug. The classification `b2` is about 1000x larger than the rest but still tiny, which is consistent with a ReLU kink (a pre-activation within `ε` of zero makes the finite difference straddle two slopes).

**The check catches real bugs.** Using the pre-activation `Z3` instead of the probability `A3` at the output made all six parameters fail, with errors between 0.18 and 1.0.

## Experiments

One change at a time, 5,000 steps, defaults `lr = 0.5`, `hidden = 32`, He init, single seed.

| Change | Setting | Final loss | Test acc | Observation |
|---|---|---|---|---|
| lr | 0.05 | 0.566 | 52.7% | Still on the plateau, so under-trained, not broken |
| lr | **0.5** | 0.0028 | **99.5%** | Converges, with one spike near step 1,790 |
| lr | 2.0 | 0.613 | 61.0% | Too high: no NaN, but the loss bounces (max 3.36) and never settles |
| hidden | 4 | 0.526 | 68.2% | Did not converge in 5,000 steps at this lr and seed |
| hidden | 8 | 0.585 | 60.0% | Did not converge in 5,000 steps at this lr and seed |
| hidden | **32** | 0.0028 | **99.5%** | Converges |
| init | zeros | 0.6931 | 50.0% | Stuck at exactly `ln 2`, never learns |
| init | N(0,1) | 0.0023 | 99.5% | Works, with a rougher start (max loss 5.70 vs 2.26) |
| init | **He** | 0.0028 | **99.5%** | Works |

**Takeaways**

- **Zero init fails completely.** With all weights at zero, `A2 = 0` so `dW3 = 0`, and `W3 = 0` blocks any gradient reaching the lower layers. Only `b3` moves.
- **N(0,1) did not fail**, against the usual warning. With only two hidden layers the signal cannot grow far. He init is more stable (smaller max loss), but it matters most for deeper networks.
- **The narrow networks are not proven too small.** They did not converge at this lr, step count and seed. Separating capacity from optimization needs longer runs and several seeds, which I have not done.

## Regression mode

The same engine, with a linear output and `0.5 · MSE`. Data is `y = sin(x) + N(0, 0.2²)`, `x ∈ [−π, π]`, 300 train and 300 test points.

| Model | Train MSE | Test MSE |
|---|---|---|
| Mean predictor | 0.489 | 0.572 |
| Linear regression (least squares) | 0.232 | 0.246 |
| **SpiralNet** | **0.039** | **0.042** |
| Noise floor (`σ²`) | 0.040 | 0.040 |

The noise floor is the lowest test MSE any model can reach on this data. SpiralNet sits within about 5% of it, and train and test are nearly equal, so it fits the curve and not the noise. The linear fit cuts straight through the hump and the trough, while the network's output follows the sine as a chain of straight segments (the ReLU signature).

## Debugging log

The bugs that cost the most time, and what each one taught me.

| Symptom | Cause | Lesson |
|---|---|---|
| Data plotted as a diagonal line | `np.cos` used for both `x` and `y` | Ask "what simple structure makes *this* picture?" A diagonal band means two coordinates are nearly identical |
| `y.mean()` was 0.5 with wrong labels | Labels were shape `(2, 300)`, not `(600, 1)` | `mean()` ignores shape. Print or assert shapes |
| Silent `(N, N)` broadcast risk | `p` of shape `(N, 1)` minus `y` of shape `(N,)` | Keep labels as `(N, 1)` and add a shape assert in the loss |
| Arms merged into a blob | Noise 0.1 against an arm gap of about 0.12 | Noise level sets the accuracy ceiling. Pick it from the geometry |
| Gradient check failed everywhere | Used `Z3` instead of `A3` for the output | A wrong top-level signal poisons every parameter. The *pattern* of failures locates the bug |
| Regression loss became NaN | `0.5` in the loss **and** a leftover `2 *` in backward | An "off by 2" gradient diverges with an unbounded output, since there is no sigmoid cushion |
| Boundary snapshots all identical | Plot calls placed after the training loop | Draw inside the loop at the moment you want to capture |

## Design decisions

- **Random positions along the arms, not only random noise.** A `linspace` test set would share the exact arm positions with the training set, differing only by noise, so the network could partly memorize locations.
- **`forward` takes only `X`.** Labels enter in `loss` and `backward`. That keeps `forward` reusable for test prediction, grid plotting and the gradient check.
- **`0.5 · MSE` for regression.** It makes the output gradient `(ŷ − y)/N` for both tasks, so `backward` does not need to know which task it is running.
- **Gradient check before training.** It separates "my math is wrong" from "my learning rate is too high", since both can produce NaN.
- **Sigmoid computed in a numerically stable form** and probabilities clipped inside the log to avoid `log(0)`.

## Quick start

```bash
git clone <this-repo>
cd spiralnet
pip install -r requirements.txt

python gradcheck.py     # 1. verify backprop (both tasks)
python train.py         # 2. train on spirals, saves boundaries.png and loss.png
python experiments.py   # 3. learning-rate / width / init sweeps
python regression.py    # 4. noisy-sine regression, saves regression.png
```

Expected output of `train.py`: baseline about 51% / 53% (train / test), SpiralNet about 100% / 99.5%.

## Project structure

```
spiralnet/
├── data.py          # make_spirals, make_sine
├── model.py         # SpiralNet: init, forward, loss, backward, step
├── baseline.py      # logistic regression from scratch
├── gradcheck.py     # numerical gradient check (both tasks)
├── train.py         # spirals: training, baseline, plots
├── plots.py         # decision-boundary and loss-curve helpers
├── experiments.py   # lr / width / init sweeps
├── regression.py    # sine regression + baselines
├── requirements.txt # numpy, matplotlib
└── README.md
```

## Limitations

- All results come from one training run (seed 0). Test-set variation was measured, training-seed variation was not.
- Full-batch gradient descent only: no mini-batches, momentum or learning-rate schedule.
- The width experiments are inconclusive about capacity, as noted above.
- Test accuracy is on the same noise level and distribution as training. Robustness to other noise levels was not tested.

## About the author

<table>
<tr>
<td>

**Tushar Joshi**
B.Tech, Electrical Engineering, with a minor specialization in AI/ML (batch of 2028)
Punjab Engineering College (Deemed to be University), Chandigarh

📧 [Tush2602@gmail.com](mailto:Tush2602@gmail.com)
🐦 [X: @Tush2602Joshi](https://x.com/Tush2602Joshi)
💼 [LinkedIn](https://www.linkedin.com/in/tushar-joshi-47a5a9311)
🌐 [tushar-joshi.online](https://www.tushar-joshi.online)

</td>
</tr>
</table>

Feel free to DM me. If you like this project, give it a ⭐ and some love!
