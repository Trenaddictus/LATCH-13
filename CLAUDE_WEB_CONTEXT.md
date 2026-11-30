# Full project context for Claude (web): learned terminal cost for short-horizon MPC

**Written 2026-11-25 by Claude Code** for David (SSY226, group 13), to upload to Claude on the web so that
conversation has the same knowledge as the Claude Code session in the repository.

- **Sources:** the repository (`~/Refactor`), its `ROADMAP.md` (the detailed working plan and log, about
  1200 lines), `docs/PROBLEM_SPEC.md` (the RL problem definition) and the results on David's machine.
- **Exact numbers:** where this file and the repository disagree, the repository is right. The numbers
  here are copied from the code and from measured results.
- **Draft paper due:** 14 Dec 2026.

---

## 0. How David and the assistants work

- **Claude Code** writes and runs the code in `~/Refactor` (WSL2 Ubuntu) and keeps `ROADMAP.md` up to date.
- **Claude on the web** is used to discuss and plan. David relays documents and answers between the two.
- **David decides,** sometimes after group or supervisor discussion. Fixed project decisions are D1–D7 (§2).
- **Git:** David does **all** git himself, in a separate terminal outside VS Code (his SSH key is there).
  Claude Code only prepares files and gives the commands.
- **David's preferences:**
  - he usually asks "what does X mean / why" before approving;
  - he sometimes runs simulations himself, often with the live view;
  - he wants the program kept "clean and structured";
  - one-off results go in `results/` (git-ignored); code stays in the `latch13` package or `scripts/`.

---

## 1. The project in one paragraph

**Goal:** learn the **terminal cost** of a **short-horizon nonlinear MPC** (N = 10 steps × 0.08 s = 0.8 s)
with **reinforcement learning** through **Leap-C**, so that it approaches a **long-horizon MPC**
(N = 38, 3.04 s) on a race track while keeping a much lower solve time.

**Setup:**
- **Vehicle:** TUM-CONTROL's EDGAR car (dynamic single-track model with Pacejka tyres), written in
  Frenet coordinates.
- **Track:** F1TENTH Silverstone scaled ×10, a 4462 m lap.
- **Teacher's objective:** drive fast, keep the tracking error low, and never leave the track.

---

## 2. Fixed decisions (D1–D7; change only with the group)

| # | Decision |
|---|---|
| D1 | No imitation learning; N = 38 is only a benchmark. The old `~/LATCH` imitation pipeline is reference material only. |
| D2 | No reference speed (`v_ref` removed); speed comes from a progress reward. Accepted 2026-11-24: a terminal `vx²` weight is fine under D2, although it acts like a cruise-speed setting. |
| D3 | Stay inside the track: soft track-edge constraint in the MPC, and episode termination in RL. |
| D4 | RL with Leap-C: SAC-ZOP first, then SAC-FOP. |
| D5 | Only the terminal cost is learned; stage weights are fixed during RL. |
| D6 | Stage weights are tuned with Optuna. Originally the teammates' job; done in this repository on 2026-11-24, **per horizon**, and **frozen**. |
| D7 | Build on the `latch13` package; don't copy model, track or plant code into scripts. |

---

## 3. Environment and repository

**Machine:** WSL2 Ubuntu 22.04, about 7 GB of RAM, 16 cores.
- **Python:** 3.11 in a **uv venv**, `~/Refactor/.venv`. It has no pip: install with `uv pip install`.
- **acados:** from Leap-C's build, `external/leap-c/external/acados`. `ACADOS_SOURCE_DIR` and the library
  path are set in `.venv/bin/activate`, so **always `source .venv/bin/activate` first**.
- **Packages:** torch 2.15.0+cpu, gymnasium 1.1.1, tensordict 0.15.6, tensorboard 2.19.0, optuna 5.1.0.
  scipy 1.17.1 and PyYAML 6.0.3 deliberately differ from the pins.

**Repository:** `git@github.com:Trenaddictus/LATCH-13.git`, branch `feature/optuna-preparations`.
- **Commits:** the newest is `3c26cf5` (everything up to 2026-11-24). It was **not yet pushed** on
  2026-11-25. The `ROADMAP.md` update of 2026-11-25 and this file are not committed yet.
- **Submodules** under `external/`:

| Submodule | Commit / note |
|---|---|
| `leap-c` | `217e1c8`; it also holds untracked files that must **never** be cleaned (`LEAPC_SUMMARY.md`, old results) |
| `leap-c-lab` | `1e69692` |
| `mpc-sac` | `d38726d` |
| `TUM-CONTROL` | `f59dd02` |
| `f1tenth_racetracks` | `b95c4ef` |

- **`results/` is git-ignored:** runs, compiled solvers in `results/generated/`, Optuna studies and RL
  runs. The trained policies that matter are copied into the tracked folder `policies/`.

### Layout

```
src/latch13/
  models/frenet_model.py      Frenet version of TUM's model; x = [s, ey, epsi, vx, vy, r, delta, a], u = [jerk, steering_rate]
  tracks/f1tenth.py           Raceline: curvature, edges(s) (raceline-relative), pose, project, body_margin (exit check)
  controllers/ocp.py          the MPC (acados): StageCostWeights, TUNED_STAGE_WEIGHTS, QuadraticTerminalCost,
                              ConstraintOptions, SolverOptions, build_ocp, build_mpc, load_stage_weights, weights_tag
  controllers/leapc_ocp.py    the same MPC for Leap-C with learnable terminal cost (theta); DiagonalTerminalTheta, build_diff_mpc
  controllers/leapc_fixed.py  Leap-C MPC at a fixed theta behind the acados-solver interface (for the runner); phase1_theta
  controllers/planner.py      RacingPlanner: the Leap-C MPC driven only from RL observations (for mpc-sac)
  simulation/plant.py         TUM plant (CasADi RK4, 4 x 0.005 s per 0.02 s step), ClosedLoopPlant (step, projection, body margin)
  simulation/closed_loop.py   warm start, stage-parameter lookup, solve with one cold retry (shared by runner and tests)
  simulation/env.py           RacingEnv (gymnasium): observation, reward, endings, track split, logging
  learning/policy.py          actor settings of training, loading checkpoints, theta(observation), constant theta
  evaluation/lap.py           drive_lap: laps with the acados MPC (for Optuna); shifted or unshifted warm start
  visualization/live.py       TUM-CONTROL Mode 1/2 live view;  offline.py  plots after a run
scripts/
  run_baseline.py        closed-loop run (one controller), live view, replay, --learned
  compare.py             several controllers one after another from the same start, live view, plot + table
  train_rl.py            SAC-ZOP training (constant or road-dependent theta)
  tune_stage_weights.py  Optuna study per horizon
  check_track.py, check_sensitivities.py, check_env.py, check_planner.py   acceptance checks
policies/                best checkpoint of each Step 12b / 13b run + README (tracked in git)
ROADMAP.md, docs/PROBLEM_SPEC.md, STEP3_SOLVER_ISSUES.md (its "residual floor" explanation is known to be wrong)
```

---

## 4. Vehicle, track and simulation

**State** `x = [s, ey, epsi, vx, vy, r, delta, a]`:
- s is progress along the raceline;
- ey is the lateral offset from the raceline, positive to the left;
- epsi is the heading error;
- vx and vy are the speeds, r the yaw rate, delta the steering angle, a the acceleration.

**Input** `u = [jerk, steering_rate]`. Stage parameters `p = [κ, ey_min, ey_max]`: curvature and the
raceline-relative distances to the edges.

**Track:** Silverstone ×10, lap 4462.0 m, corridor about 22 m wide.
- **Edges:** from the centreline CSV, converted to distances from the **raceline**, the MPC's reference
  line.
- **Fixes of 2026-11-22:**
  - small self-intersecting loops in the edge polylines (offset artefacts in tight corners) are removed;
  - the interpolated edges are narrowed where they cut a corner of the real edge (they were up to 0.62 m
    too wide at the hairpin, now at most 4 mm).
- **Other tracks:** all 20 F1TENTH tracks load at ×10 and ×1. YasMarina's raceline crosses an edge,
  Hockenheim and Austin come too close to one, so none of the three suits a second track.

| Corner (braking zones) | s [m] | Notes |
|---|---|---|
| 3+4 ("the hairpin") | 631–943 | tightest; radii 31 and 24 m; where almost all RL failures happen |
| 5+6 | 1435–1755 | the **test section** (held out) |
| 10 | 3010–3101 | |
| 11 | 3772–3916 | |
| 12+13 | 4140–4391 | part of validation |

**Plant:** TUM's `PassengerVehicleSimulator`, CasADi RK4 with 4 finite elements per 0.02 s, valid down to
about 0.5 m/s.
- **Step:** one MPC step (0.08 s) = 4 plant steps. Jerk is integrated to acceleration at the substep
  midpoint.
- **Exit check** (`Raceline.body_margin`): the car body is a 4.973 × 1.941 m rectangle. Its corners are
  tested against the real edge polylines, and the edge vertices against the rectangle; exact. "Left the
  track" means margin < 0.

---

## 5. The MPC

**Built with acados** (`controllers/ocp.py`).

**Stage cost:**
```
−progress·ṡ + ey·ey² + epsi·epsi² + vy·vy² + yaw_rate·r² + acceleration·a² + jerk·jerk² + steering_rate·steering_rate²
```
There's no reference speed; ṡ is the exact model expression.

**Terminal cost** (`QuadraticTerminalCost`, the default, equal to the initial RL P since 2026-11-23):
`40·ey² + 20·epsi² + 0.01·vx² + 10·vy² + 10·r² + 10·delta² + 0.01·a²`.
- The vy, r and δ terms are needed for SQP convergence (Step 3).
- The vx and a terms were added 2026-11-23. This changed N = 10 from "fails at the hairpin" to "drives
  safely at about 20 m/s".

**Constraints:**
- **Soft:** track edges (body half-width + 0.3 m margin; L1 1e4, L2 10), lateral acceleration 5.886 m/s²
  (L1 1e3, L2 10).
- **Hard:** speed 2–25 m/s, steering angle, acceleration [−3.5, 2.5], jerk [−8, 6], steering rate ±0.322.
- **Note:** the edge constraint ignores heading and body length; the exit check does not.

**Solver** (`SolverOptions`):
- SQP with exact Hessian and MIRROR regularisation;
- funnel line search; partial-condensing HPIPM;
- ERK with 4 substeps of 0.02 s;
- `nlp_solver_tol_stat = 1e-3`, `nlp_solver_max_iter = 1000`;
- QP tolerances 1e-8, `qp_solver_iter_max = 200`, Levenberg–Marquardt 1e-2.

**Why the speed floor is 2 m/s:** the MPC's integrator (h = 0.02 s) is numerically unstable below about
1.86 m/s. The plant itself is fine. Near the floor, a jerk-limited braking state can become infeasible,
which causes solver failures.

**Stage weights:**

| | progress | ey | epsi | vy | yaw_rate | acceleration | jerk | steering_rate |
|---|---|---|---|---|---|---|---|---|
| Hand-picked (Phase 1) | 1 | 20 | 10 | 0.1 | 0.1 | 0.05 | 0.01 | 0.05 |
| **Tuned N = 38 (default)** | 1 | 16.12 | 24.27 | 0.145 | 0.232 | 0.0790 | 0.00520 | 0.337 |
| **Tuned N = 10 (default)** | 1 | 150.07 | 89.58 | 0.00204 | 0.517 | 0.0230 | 0.00484 | 0.377 |

`default_stage_weights(N)` gives the tuned set for N = 10 and 38, and the hand-picked set for other N.
`--stage-weights hand-picked` or `--stage-weights FILE` override it. The tuned weights are **frozen**
(2026-11-24, commit `3c26cf5`).

**Leap-C version** (`leapc_ocp.py`): the same OCP, rebuilt in SX.
- **Dynamics:** discrete RK4, because sensitivities need discrete dynamics.
- **θ:** a global differentiable parameter, `log_weights` (7).
- **Stage parameters:** `track`, non-differentiable.
- **`SENSITIVITY_SOLVER_OPTIONS`:** tight tolerances, needed only for SAC-FOP (gradients); about 2.2× the
  solve time.

---

## 6. θ: the learned terminal cost (the supervisor's form)

```
V_f = x̃ᵀ · diag(exp θ) · x̃,     x̃ = [ey, epsi, vx, vy, r, δ, a]  (terminal state without s)
θ = 7 log-weights, all learnable and global
initial P = diag(40, 20, 0.01, 10, 10, 10, 0.01)  = the default terminal cost
bounds: vx weight [0.001, 0.05]; the other six [1e-4, 1000]
```

- **Lower bound 1e-4, not the supervisor's 0.01:** a default on a bound gets no gradient through the
  actor's tanh squashing.
- **The vx bound** (2026-11-24) comes from a measured sweep:
  - the vx weight works as a **cruise-speed setting**, the same in every situation: ≤ 0.003 → 25 m/s,
    0.01 → about 21 m/s, 0.02 → about 11 m/s, ≥ 0.1 → the car stops;
  - 0.01 is the lowest weight that survives all tested corners at fixed θ.
- **The other six weights matter little:** ×3 or ÷3 barely changes the driving.
- **`phase1_theta()`** reproduces the default terminal cost exactly. Leap-C at that θ matches the acados
  MPC to about 5e-11 in u0.
- **Gradient check** (`check_sensitivities.py`, 6 seeds × 720 checks): passes except a few accepted edge
  cases.
  - **Accepted:** controls pinned at a limit (true gradient 0), a steering limit just active (the
    derivative jumps), and a few tight-tolerance solves that don't converge.
  - **Gradients are often zero** (control at a limit), which matters only for FOP.
- **Stage B (later, not started):** a full matrix `P = L·Lᵀ` (Cholesky, 28 parameters), starting from
  the diagonal.

---

## 7. Running the MPC: `scripts/run_baseline.py`

```bash
source .venv/bin/activate
python scripts/run_baseline.py --N 38 --steps 10000            # benchmark, tuned N=38 weights
python scripts/run_baseline.py --N 10 --steps 3000 --live      # standard N=10 (tuned weights), live view
python scripts/run_baseline.py --N 10 --steps 3000 --controller leapc-unshifted \
    --learned policies/step12b_constant_seed3 --live           # learned constant theta
```

**Main options:**
- `--N`, `--steps`, `--v-init` (start speed, default 10);
- `--live [1|2]` (TUM Mode 1 or Mode 2), `--live-rate`, `--live-every`;
- `--stage-weights FILE|hand-picked`;
- `--controller acados|leapc|leapc-unshifted`;
- `--learned RUN [--learned-step K]`: constant θ only, needs a Leap-C controller, refuses a mismatched N
  or stage weights;
- `--terminal-cost zero`, `--allow-off-track`, `--max-error`, `--output`, `--replay DIR`, `--no-plot`.

**Output:** `results/Silverstone/N<N>/<time>/` with `trajectory.csv`, `predictions.npy`,
`diagnostics.jsonl`, `summary.json` and `config.json`.

**The three controllers:**
- **`acados`** is the original solver, with a shifted warm start.
- **`leapc`** is Leap-C with the same warm start.
- **`leapc-unshifted`** keeps the previous plan unshifted, with the measured state at node 0. This is the
  warm start **RL training** uses, so learned policies should be run with it.

**Endings:** `left_track` (body margin < 0), `solver_status_<n>` (after one cold retry), `step_limit`.
The runner has **no 3 m/s stop**; the RL environment has one.

---

## 8. Benchmark numbers (current defaults: tuned stage weights, default terminal cost)

| Controller | Laps (10 000 steps, from 10 m/s at s = 0) | RMS ey | Notes |
|---|---|---|---|
| N = 38, acados | 194.32 / 192.32 / 192.24 / 192.32 s | 0.066 m | 0 failures; closest to an edge 0.82 m |
| N = 10, acados | 225.92 / 225.36 / 224.16 s | 0.045 m | 0 failures; cruises at about 22 m/s |
| N = 10, Leap-C unshifted | 223.92 / 222.24 / 221.92 s | 0.051 m | 0 failures |
| N = 10, hand-picked weights | 238.8 / 236.1 / 236.0 s | | for reference |

**`compare.py` references** (one full lap, and the test section from s = 1300 m at 20 m/s):

| | Lap | Test section |
|---|---|---|
| N = 38 | 194.40 s | 27.04 s |
| N = 10 default | 224.16 s | 31.12 s |

**Solve time:** median about 7–10 ms for N = 38 and 2–4 ms for N = 10. acados' own timer has spurious
2–3 s entries, so loop times and medians are quoted.

**History:** before the terminal `vx` term (until 2026-11-22), N = 10 always failed at the hairpin
(s ≈ 745–775 m), by leaving the track or a solver failure at the 2 m/s floor.

---

## 9. The RL environment (`simulation/env.py`, `RacingEnv`)

**One step** = one MPC interval, 0.08 s. **Action** = `[jerk, steering_rate]` from the MPC.

**Observation** (s = 0 at the car):
- **state (7):** ey, epsi, vx, vy, r, delta, a;
- **road inside the horizon:** the next 20 raceline vertices as `[distance, κ, ey_min, ey_max]`, exact,
  covering at least 30 m;
- **preview:** `[κ, ey_min, ey_max]` at 40, 50, …, 200 m.
- **Bounds:** finite, used by the "scaling" extractor. A state outside the bounds ends the episode.

**Reward per step** (decided 2026-11-24; tracking weight raised 0.1 → 1.0 the same day):
```
r = progress / (25 m/s · 0.08 s)                   (1.0 at full speed)
  − 1.0 · (ey² + 100·epsi²) · 0.08                  (tracking)
  − 1.0 · lateral-acceleration excess above 5.886 m/s²
failure: −100 and the episode ends
```

**Endings:**
- **Terminated (failure):** `left_track`, `spun` (|epsi| > π/2), `low_speed` (< 3 m/s; env only, because
  the MPC fails near its 2 m/s floor), `state_out_of_bounds`, `non_finite_state`, `mpc_failure` (the
  planner sends a NaN action).
- **Truncated (no penalty):** `time_limit` (30 s = 375 steps), `section_end`.

**Track split** (spec §7, decided):
- **Train:** 1850–3930 m, and 4430 → 1095 m over the lap start (includes the hairpin). It ends early
  enough that the 200 m preview never reaches a held-out corner.
- **Validation:** corners 12+13 (3930–4430 m) **and** the hairpin (450–1000 m), added 2026-11-24. The
  hairpin part overlaps training on purpose.
- **Test:** corners 5+6 (1300–1850 m), held out from everything.

**Starts:**
- s uniform in a window at the start of each section;
- ey within ±0.5 m, epsi within ±0.05 rad;
- vx uniform 10–25 m/s, capped by a corner-speed estimate;
- steady-cornering yaw rate and steering.

**Validation and test score:** the summed reward plus a **time bonus** for finishing a section early
(steps left × full-speed progress). The training reward has no such bonus.

**mpc-sac's validation** uses fixed episodes (random generator 1042): 10 episodes, of which 7 start at the
hairpin and 3 at corners 12+13. It keeps the planner context between episodes; the planner detects new
episodes.

**Logging:**
- `info["task"]`: violation, success, and one `end_<reason>` flag per ending, averaged in the CSV logs;
- `episodes_train.csv` / `episodes_val.csv`: one row per episode (start and end position and speed,
  ending, distance, return).

**Speed:** about 1.25 ms per env step (the exit check is the largest part); a training step is about
12 ms with the MPC.

---

## 10. The planner and training

**`RacingPlanner`** (`controllers/planner.py`) is the Leap-C MPC (N = 10) driven only from the
observation:
- **x0** = [0, observation state];
- **stage parameters** at the previous plan's progress shifted one stage, as in Phase 1;
- **warm start:** the previous plan, moved back by its predicted one-step progress;
- **new episode** (the state jumps more than 0.5 from the plan): it starts cold;
- **failed solve:** a NaN action, which the env ends as `mpc_failure` (works for ZOP only);
- **horizon check:** it refuses horizons longer than the observed 30 m of road, so N = 38 can't be used
  through the env.

**`scripts/train_rl.py`** runs SAC-ZOP from mpc-sac:
```bash
python scripts/train_rl.py --steps 200000 --seed 0                    # road-dependent theta (Step 13)
python scripts/train_rl.py --steps 200000 --seed 0 --constant-theta   # one theta for the whole track (Step 12)
```

**Actor** (`learning/policy.py: actor_config`):
- parameter noise, squashed-Gaussian distribution, "scaling" extractor;
- **residual:** starts at the initial θ;
- MLP 256-256-256 for road-dependent θ; none (a single learned vector) for constant θ.

**Trainer:**
- critic 256-256-256, batch 64, buffer 1 000 000, γ = 0.99, τ = 0.005;
- learning rates 1e-3 (critic, actor, temperature); initial α 0.02; update every 4 steps; float64.
- **Validation:** every `--val-freq` steps (10 000) on 10 episodes.
- **Checkpoints:** `ckpt_modus = "all"`, i.e. every validation (`ckpts/<step>_*.ckpt`). Pick the best
  with `val_log.csv`.
- **Resuming:** an existing `--output` folder is continued (two workarounds for mpc-sac's resume, in the
  code).

**Run record:** `run_config.json` holds the arguments, trainer, env and planner settings, and the commit
of every repository, read from files (no git command is run).

**Cost:**
- 100 000 steps take about 20–25 minutes alone, or about 1 hour with 3–4 runs in parallel;
- about 0.5 GB of RAM per run;
- about 15 MB per checkpoint, plus a replay buffer of about 1.9 KB per step;
- run folders are 0.5–0.6 GB.

---

## 11. Optuna stage-weight tuning (`scripts/tune_stage_weights.py`)

**What is tuned:** 7 stage weights; the progress weight is fixed at 1 (scaling all weights together
barely changes the plan).
- **Search:** log-uniform, from about 1/100 to 10× the hand-picked value.
- **Terminal cost:** fixed at the default.
- **Trials:** each compiles its own solver (3.5 s); trial 0 is always the hand-picked set; several
  processes share a JournalStorage.

**Objectives:**
- **`lap1`** (the first studies): lap 1 from 10 m/s, shifted warm start.
- **`robust`** (the default now): 2 laps shifted from 10 m/s plus 2 laps unshifted from 15 m/s. The
  unshifted warm start is copied with acados, verified to match Leap-C exactly.
- **Score:** the mean of (lap time + 50 s per metre of RMS ey). An unfinished lap scores 1000 + the metres
  missing.

**Results:**

| | Result |
|---|---|
| N = 38 | best trial 99: score 197.20 vs 197.82 hand-picked. Essentially no gain, but robust, so it became the default. |
| N = 10, first study | best trial 57 was 19 s faster but **failed** later (lap 3) and with RL's warm start (lap 1): **rejected**. |
| N = 10, robust study | best trial 31 (225.47) was again **overfitted**: it failed in 9 of 9 checks outside its tuning laps. |
| N = 10, chosen | **trial 84** of the first study (trial 2 of the robust study, 226.54): 0 failures in all 9 checks (3 controllers × 10 000 steps, 6 other starts), laps 222–228 s vs 235–239 s hand-picked, the same accuracy |

**Lesson:** always check a candidate outside the laps it was tuned on; the best score was overfitted twice.

**Studies:** `results/optuna/stage_weights_N10`, `_N10_robust` and `_N38`. Note that the robust study's
`best_stage_weights.json` is the rejected trial 31. The defaults in `ocp.py` are what counts.

---

## 12. RL results, in order

**All evaluations below use one start each.** Lap and test-section times use `compare.py`.

**Speed limit:** every result in this file uses the MPC's hard limit of **25 m/s** (`speed_max`).
- **N = 38 and the learned N = 10 controllers drive at it on every straight,** so their differences come
  from the corners. Much of the learned controllers' gain over N = 10 default (about 22 m/s) is driving
  at the limit on straights.
- **A higher limit was not tested.** It would favour the long horizon, which can see far enough to brake
  in time.
- **Raising it would need:**
  - a longer observed road for the planner (N = 10 at 40 m/s reaches 32 m against the observed 30 m);
  - a higher env speed bound (now 30 m/s);
  - re-checking the Optuna weights, the vx bound and all policies.

**Pilots** (20 000 steps, road-dependent θ):
- **Failure penalty 10:** validation peaked at +5 % over the initial θ, then fell back. Training success
  dropped to 78 %, because the agent traded crashes for speed.
- **Penalty 100:** validation +8 %, still rising. Training failures are still about 20 %, mostly
  `low_speed` at the hairpin.

**Step 12** (constant θ, tracking weight 0.1, 3 seeds × 100 000 steps):
- **Unstable:** validation alternates between good (315–323) and collapsed (30–80).
- **Learned "full speed everywhere":** the vx weight at its lower bound; the other weights drift
  wildly.
- **Fails at the hairpin;** in the runner (no 3 m/s stop) it survives (207.84 s lap) but runs up to 6.3 m
  wide.

**Step 13, first round** (road-dependent θ, same settings as Step 12, 3 seeds × 100 000):
- **No seed laps.** Two of three leave the track on the held-out test section: no generalisation to
  unseen corners.
- **Validation** (corners 12+13 only then) could not see either problem.

**Changes for the second round** (David, 2026-11-24): tracking weight 0.1 → 1.0, validation includes the
hairpin, 200 000 steps, 4 seeds. The 3 m/s stop was kept.

**Step 13b** (road-dependent θ) and **Step 12b** (constant θ, the same new settings, for a fair
comparison):

| Seed | 12b lap | 12b test | 13b lap | 13b test |
|---|---|---|---|---|
| 0 | 203.36 s | 29.92 s | 202.64 s | 28.88 s |
| 1 | 203.12 s | 29.20 s | 208.40 s | 28.64 s |
| 2 | fails at 700 m (MPC failure) | 28.96 s | 210.56 s | 32.56 s |
| 3 | **200.80 s** | 28.96 s | fails at 1679 m | fails |
| Finished | 3 of 4 laps | 4 of 4 | 3 of 4 laps | 3 of 4 |
| Mean of finished | **202.4 s** | **29.3 s** | 207.2 s | 30.0 s |

For reference: N = 10 default 224.16 / 31.12 s, N = 38 194.40 / 27.04 s.

**Key findings:**
1. **The second round works.** The best learned N = 10 (12b seed 3) laps in 200.80 s.
   - That closes **79 %** of the lap-time gap between N = 10 and N = 38, at about 2–2.5× less solve time
     than N = 38.
   - RMS ey 0.146 m and max |ey| 0.90 m, against 0.04 / 0.42 m for N = 10 default.
2. **With identical settings, road-dependent θ is not better than constant θ** (yet). Most of the
   improvement came from the reward and validation changes.
3. **How each wins:**
   - **Constant θ (12b):** all seeds set the vx weight to its lower bound (full speed) and a **very high ey
     weight** (720–960; initially 40). Every plan must then end on the raceline, so the MPC brakes for
     corners by itself.
   - **Road-dependent θ (13b seed 0):** a **brake signal**. The vx weight is at 0.001 on 97 % of the lap
     and jumps to 0.05 (the maximum) only from s = 611 to 778 m before and into the hairpin, slowing
     from 24.9 to 6.4 m/s. Its weights often sit at their bounds.
4. **Lap comparison** (`results/compare/20261124-230901`): 12b seed 3 beats 13b seed 0 mainly at the
   hairpin (20.4 vs 22.2 s) and is more accurate (max |ey| 0.90 vs 1.78 m). Both match N = 38 on
   straights. N = 38 is still faster in the corners (about 1.5–2.3 s per corner group).
5. **The validation score is misleading.** Step 12b never scored above the initial θ in validation
   (241–248 vs 259.6), yet its controllers lap 21–23 s faster than the default. Short episodes that are
   mostly at the hairpin, plus the large penalties, mean the score doesn't rank by lap time, so the
   "best checkpoint" may be the wrong one.
6. **Almost all training failures** are `low_speed` at the hairpin (s = 630–950 m). Without the 3 m/s
   stop the car usually recovers.
7. **Seeds vary a lot,** so results need mean ± spread over seeds, and several starts.

**Where it is:**
- **Run folders:** `results/rl/step12b_constant_seed{0..3}`, `step13b_road_seed{0..3}`, and the older
  `step12_*`, `step13_*` and pilots.
- **Best checkpoints:** in `policies/` (tracked).
- **Comparisons:** `results/compare/`.

---

## 13. The comparison tool (`scripts/compare.py`)

LATCH's old `compare` command, rebuilt. N = 38, N = 10 default and **any number of learned policies**
drive one after another from the same start, through the RL env (same plant, endings and exit check).
Optionally with the live view.

```bash
python scripts/compare.py --start lap --live \
    --learned policies/step12b_constant_seed3 policies/step13b_road_seed0
python scripts/compare.py --live 2 --learned policies/step12b_constant_seed3     # test section, Mode 2
python scripts/compare.py --start lap --learned policies/step1*                    # all eight, table + plot
```

**Options:**
- `--start test` (default): s = 1300 m at 20 m/s, ends at 1850 m. `--start lap`: s = 0 m at 10 m/s.
- `RUN:STEP` picks a checkpoint; the default is the best by validation.

**Controllers:** N = 38 uses Leap-C with the unshifted warm start; both N = 10 controllers use the RL
planner.

**Output:** `results/compare/<time>/` with `comparison.png` (speed, ey, time and edge margin over s),
`summary.csv` and one CSV per controller.

**`policies/`** holds the best checkpoint of each 12b and 13b run: `run_config.json`, `val_log.csv` and
`ckpts/<step>_pi.ckpt`, 5.5 MB in total. Its README lists each policy's lap and test results.

---

## 14. Checks and how far to trust them

| Script | What it checks | Status |
|---|---|---|
| `check_track.py` | edges never beyond the real polylines (tolerance 3 mm per unit of scale) | passes |
| `check_sensitivities.py --seed K` | Leap-C gradients against finite differences | passes except the accepted edge cases |
| `check_env.py` | 28 checks: env = runner exactly, exit check vs brute force, splits, preview leak, time bonus, every ending, mpc-sac interface | all pass |
| `check_planner.py` | 11 checks: planner controls = runner along its trajectory, closed loop like runner, validation context, failure, batch, N = 38 refused | all pass |

**Honest note on `check_planner.py`:** its limits were changed **three times after seeing results**, each
documented.
- **Why:** closed-loop runs amplify tiny warm-start differences; the problem has several local optima
  (an isolated one-step jump at the hairpin apex); and the run-to-run spread is about 8 % in RMS ey.
- **Current limits:** 99.9 % of steps within 1e-4 of the control range, at most 0.1 % of steps above
  1e-3, and closed-loop RMS ey within 10 %.

---

## 15. Known issues and lessons

- **Validation score ≠ lap performance** (§12, finding 5). It needs fixing before trusting "best checkpoints".
- **The 3 m/s stop** ends episodes at the hairpin that the car would survive. David chose to keep it for
  now; it is the main cause of training failures.
- **Run-to-run spread:** starts differing by 0.002 m/s change RMS ey by about 8 % and laps by a few tenths
  of a second. One run is not a benchmark.
- **Several local optima** in the MPC: warm starts can pick different solutions.
- **Old wrong claims (corrected):**
  - `STEP3_SOLVER_ISSUES.md`'s "stationarity floor": the failures were mostly the 100-iteration limit;
  - "the TUM plant is invalid below 1.86 m/s": only the MPC integrator is.
- **Practicalities:**
  - acados' timer has spurious seconds-long entries;
  - parallel jobs share 7 GB of RAM (6+ Leap-C builds at once ran out of memory);
  - the Claude Code scratch folder is cleaned overnight;
  - `pkill -f` can kill the shell it runs in.
- **Leap-C build time:** about 72 s for a new N = 10 solver, cached in `results/generated/`. The first
  `compare.py` run compiles for a few minutes.

---

## 16. Roadmap status (Steps 1–16)

| Step | Content | Status |
|---|---|---|
| 1–5 | track edges, edge constraint, no `v_ref`, N = 38 benchmark, N = 10 baseline | done; rerun with corrected edges, new terminal cost and tuned weights |
| 6 | install the RL stack | done |
| 7 | problem spec (`docs/PROBLEM_SPEC.md`) | most decisions made 2026-11-24; open: observation details, start distribution, evaluation protocol |
| 8 | Leap-C OCP with learnable θ, gradient check | done (7-weight θ) |
| 9 | Leap-C reproduces Phase 1 | done |
| 10 | RL env | done |
| 11 | planner + training script | done |
| Tuning (D6) | Optuna stage weights per horizon | done, frozen |
| 12 | SAC-ZOP, constant θ | done for now (12b: 3 of 4 seeds lap, best 200.80 s) |
| 13 | SAC-ZOP, road-dependent θ (the planned main result) | in progress: a working controller (202.64 s), not reliable across seeds, no advantage over constant θ yet |
| 14 | SAC-FOP (gradients through the MPC) | not started; needs `SENSITIVITY_SOLVER_OPTIONS` and handling of NaN actions (FOP stores actions) |
| 15 | comparison and evaluation | tool ready; proper evaluation not done |
| 16 | report | not started; draft due 14 Dec 2026 |

---

## 17. Open questions and suggested next steps

1. **Fix checkpoint selection:** validate on long stretches scored mostly by time, e.g. 1850 → 1300 m
   around the lap (about 3900 m, everything except the held-out test section). The saved checkpoints can
   be **re-scored without retraining.**
2. **Step 15 evaluation:** every seed's chosen checkpoint, several starts on laps and on the test section;
   mean ± spread, success rate, accuracy, solve time.
3. **Decide the story for the report:** "a learned constant terminal cost closes about 75–80 % of the
   gap at a fraction of the computing cost", or keep pursuing road-dependent θ (more seeds, a different
   validation, possibly dropping the 3 m/s stop).
4. **Optional:**
   - Step 14 (SAC-FOP);
   - the full-matrix P (stage B);
   - a lower initial exploration noise (`log_std_max ≈ −1`);
   - revisiting the 3 m/s stop;
   - perturbed plant tyre parameters (model = plant is optimistic).
5. **Group items:** the evaluation protocol (seeds, starts), and whether the reward changes and the
   Optuna measure (lap time + 50 s/m RMS ey, different from the RL reward) are accepted.

---

## 18. Quick glossary

| Term | Meaning |
|---|---|
| Frenet | coordinates along the raceline: s (progress), ey (lateral), epsi (heading error) |
| Raceline | the reference line the MPC follows; the edges are measured from it |
| Terminal cost / P | cost on the last predicted state; the learned part (θ = log of the diagonal of P) |
| Stage weights | the MPC's per-step cost weights; tuned by Optuna, frozen |
| Warm start, shifted / unshifted | the solver's starting guess: the previous plan moved one step forward / kept, with node 0 replaced by the measured state (Leap-C, RL) |
| SAC-ZOP / FOP | Soft Actor-Critic without / with gradients through the MPC |
| Seed | the random-number start of a training run (network init, exploration, starts, sampling) |
| Validation / test | checkpoint selection (corners 12+13 + hairpin) / held-out evaluation (corners 5+6) |
| Best checkpoint | the saved policy with the highest validation score (currently a questionable measure) |
| Gap closed | (N10 default − learned) / (N10 default − N38) lap time |
