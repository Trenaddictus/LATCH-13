# Learned terminal costs for short-horizon MPC in autonomous racing

**SSY226 design project, group 13.** We use reinforcement learning to learn the **terminal cost** of a
short-horizon nonlinear model predictive controller (NMPC), so that it drives a race track nearly as fast as
a long-horizon NMPC at a fraction of the computation time.

- **Short horizon:** N = 10 steps × 0.08 s = 0.8 s look-ahead.
- **Long-horizon benchmark:** N = 38 steps = 3.04 s look-ahead.
- **Track:** F1TENTH Silverstone, scaled ×10 (4462 m lap), speed limit 25 m/s.
- **Vehicle:** TUM-CONTROL's dynamic single-track model with Pacejka tyres, written in Frenet coordinates.
- **Learning:** SAC with the MPC inside the policy (Leap-C / mpc-sac). Only the terminal cost is learned.

---

## Main result

One full lap from s = 0 m at 10 m/s. The learned cases have four training seeds each.

| Controller | Laps finished | Lap time, mean of finished [s] | Best lap [s] | Gap closed, mean / best | Solve time per step, median / mean [ms] |
|---|---|---|---|---|---|
| N = 38, default terminal cost | – | 194.40 | – | – | 7.2 / 8.3 |
| N = 10, default terminal cost | – | 224.16 | – | – | 2.1 / 2.4 |
| N = 10, learned: constant, diagonal | 3 of 4 | 202.43 | 200.80 | 73 % / 78 % | 2.2 / 3.9 |
| N = 10, learned: constant, full matrix | 4 of 4 | 202.42 | 201.12 | 73 % / 77 % | 2.3 / 3.2 |
| N = 10, learned: road-dependent, diagonal | 3 of 4 | 207.20 | 202.64 | 57 % / 72 % | 2.3 / 3.5 |
| N = 10, learned: road-dependent, full matrix | 4 of 4 | 204.36 | 202.48 | 67 % / 73 % | 2.5 / 3.5 |

Gap closed = (T_N10,default − T) / (T_N10,default − T_N38). Solve time is wall-clock time on one laptop
(Intel i7-11800H, WSL2), pooled over all steps of all seeds.

**In short:**
- **A learned terminal cost closes about three quarters of the lap-time gap** to the long horizon, at
  about a third of its typical solve time.
- **A constant learned cost is enough.** Choosing the cost from the road ahead at every step was not
  better.
- **The full matrix makes training more reliable** (all 8 policies finish), but not faster.
- **Limitation:** the learned controllers have rare MPC steps slower than the 80 ms control period, in
  braking zones before corners.

These results come from one start per policy. Training details and every intermediate result are in
[ROADMAP.md](ROADMAP.md); the problem definition is in [docs/PROBLEM_SPEC.md](docs/PROBLEM_SPEC.md).

---

## Method

**Stage cost.** Every step of the horizon rewards progress along the raceline and penalises tracking error
and effort. There is no reference speed:

$$
\ell(x, u) = -w_p\,\dot{s} + w_{e_y} e_y^2 + w_{e_\psi} e_\psi^2 + w_{v_y} v_y^2 + w_r r^2 + w_a a^2 + w_j j^2 + w_{\dot\delta} \dot\delta^2
$$

The stage weights were tuned with **Optuna**, separately for N = 10 and N = 38, and then kept fixed
(`TUNED_STAGE_WEIGHTS` in [src/latch13/controllers/ocp.py](src/latch13/controllers/ocp.py)).

**Terminal cost.** A quadratic cost on the last predicted state
$\tilde{x}_N = [e_y, e_\psi, v_x, v_y, r, \delta, a]$:

$$
V_f = \tilde{x}_N^\top P\, \tilde{x}_N
$$

- **Default (both benchmarks):** $P_0 = \mathrm{diag}(40, 20, 0.01, 10, 10, 10, 0.01)$, chosen by hand.
- **Learned, diagonal:** $P = \mathrm{diag}(e^{\theta})$ with 7 log-weights $\theta$.
- **Learned, full matrix:** $P = D R D$, with the 7 weights in $D$ and a correlation matrix $R$ built from
  21 couplings (28 numbers in total).
- **Constant or road-dependent:** one θ for the whole track, or θ chosen by a neural network from the road
  ahead at every step.

Learning starts from $P_0$, so the untrained policy is exactly "N = 10, default terminal cost". The
differentiable MPC is built with **Leap-C** on **acados**, and trained with SAC (zero-order variant, from
`mpc-sac`).

---

## Repository layout

```
src/latch13/                 our package
  models/                    Frenet version of TUM-CONTROL's vehicle model
  tracks/                    F1TENTH raceline, track edges, exit check
  controllers/               the MPC (acados), its Leap-C version with learnable terminal cost, RL planner
  simulation/                TUM-CONTROL plant, closed loop, the RL environment (gymnasium)
  learning/                  loading trained policies
  evaluation/, visualization/
scripts/                     command-line tools (see below)
policies/                    the 16 trained policies used in the results (best checkpoint of each run)
docs/                        problem specification
external/                    git submodules: TUM-CONTROL, leap-c, leap-c-lab, mpc-sac, f1tenth_racetracks
results/                     everything generated (git-ignored)
```

---

## Installation

Tested on Ubuntu 22.04 (WSL2) with Python 3.11. These steps reproduce our development setup; they have not
been tested from a clean clone yet.

```bash
git clone --recursive <this repository>
cd <repository folder>

# acados: build the copy inside Leap-C, following Leap-C's installation guide
#   https://leap-c.github.io/leap-c/installation.html
#   (acados lives in external/leap-c/external/acados)

uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e external/leap-c/external/acados/interfaces/acados_template
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e external/leap-c -e external/leap-c-lab -e external/mpc-sac -e .
uv pip install optuna

# make acados findable every time the venv is activated
cat >> .venv/bin/activate <<EOF
export ACADOS_SOURCE_DIR="$PWD/external/leap-c/external/acados"
export LD_LIBRARY_PATH="$PWD/external/leap-c/external/acados/lib:\$LD_LIBRARY_PATH"
EOF
```

Versions we use: torch 2.15 (CPU), gymnasium 1.1.1, tensordict 0.15.6, casadi 3.8.2, optuna 5.1.0.
The first run of each controller compiles its solver (a few minutes); compiled code is cached in
`results/generated/`.

---

## Usage

Always `source .venv/bin/activate` first.

**Compare controllers** (N = 38, N = 10 default and any number of learned policies, from the same start):

```bash
# full lap, the best policy of each of the four cases, with live view
python scripts/compare.py --start lap --live --learned policies/step12b_constant_seed3 \
    policies/step12c_constant_full_seed0 policies/step13b_road_seed0 policies/step13c_road_full_seed2

python scripts/compare.py --start hairpin --learned policies/step12b_constant_seed3   # hairpin only
python scripts/compare.py --learned policies/step1*                                   # held-out test section, all 16
python scripts/compare.py --replot results/compare/<folder>                           # redraw saved plots
```

Each comparison writes `results/compare/<time>/`: a combined plot, one plot per panel (speed, lateral
deviation, time, distance to the edge, solve time), a summary table and one CSV per controller.

**Other scripts:**

| Script | Purpose |
|---|---|
| `scripts/run_baseline.py` | one MPC in closed loop, optionally with a learned constant terminal cost (`--learned`) |
| `scripts/train_rl.py` | train a terminal cost (`--constant-theta`, `--theta diagonal\|full`, `--seed`) |
| `scripts/tune_stage_weights.py` | Optuna study of the stage weights for one horizon |
| `scripts/make_figures.py` | figures for the report and presentations, from saved comparisons |
| `scripts/check_*.py` | acceptance checks: track, gradients, RL environment, planner |

The trained policies are described in [policies/README.md](policies/README.md).

---

## Credits

This project builds on the work of others:

- **[TUM-CONTROL](https://github.com/bzarr/TUM-CONTROL)** by Baha Zarrouki and the TUM CONTROL team of the
  Autonomous Vehicle Systems Lab, Technical University of Munich. We use its vehicle model, parameters
  (EDGAR) and vehicle simulator unchanged, as a submodule, and its live visualisation. This repository
  started as a fork of TUM-CONTROL. Related publications include:
  - B. Zarrouki, C. Wang and J. Betz, "A stochastic nonlinear model predictive control with an uncertainty
    propagation horizon for autonomous vehicle motion control," *ACC 2024*.
  - B. Zarrouki, M. Spanakakis and J. Betz, "A safe reinforcement learning driven weights-varying model
    predictive control for autonomous vehicle motion control," *IEEE IV 2024*.
- **[Leap-C](https://github.com/leap-c/leap-c)** (L. Fichtner, D. Reinhardt, J. Hoffmann, F. Airaldi,
  J. Frey, J. Kir Hromatko, K. Baumgaertner, M. Amria, R. Reiter, S. Sawant): the differentiable MPC layer
  between acados and PyTorch, together with
  **[leap-c-lab](https://github.com/leap-c/leap-c-lab)** (planner abstractions) and
  **[mpc-sac](https://github.com/leap-c/mpc-sac)** (the SAC trainer and MPC actor we train with).
  ```bibtex
  @misc{fichtner_leapc_2025,
    title = {Leap-c/Leap-c: V0.1.0-Alpha},
    author = {Fichtner, Leonard and Reinhardt, Dirk and Hoffmann, Jasper and Airaldi, Filippo and Frey, Jonathan and Kir Hromatko, Josip and Baumgaertner, Katrin and Amria, Mazen and Reiter, Rudolf and Sawant, Shambhuraj},
    year = 2025, month = oct, howpublished = {Zenodo}
  }
  ```
- **[Optuna](https://optuna.org)**, used to tune the stage weights of both MPCs:
  T. Akiba, S. Sano, T. Yanase, T. Ohta and M. Koyama, "Optuna: A next-generation hyperparameter
  optimization framework," *KDD 2019*.
- **[acados](https://docs.acados.org)** and **[CasADi](https://web.casadi.org)**, the solver and modelling
  tools underneath the MPC.
- **[F1TENTH racetracks](https://github.com/f1tenth/f1tenth_racetracks)** for the Silverstone raceline and
  track edges.

## License

This repository is released under the GNU Lesser General Public License v3.0 (see [LICENSE](LICENSE)),
inherited from TUM-CONTROL. The submodules in `external/` keep their own licenses.
