# Trained terminal-cost policies (ROADMAP Steps 12, 13 and stage B)

The best checkpoint (by validation score) of each training run, with just the
files the scripts need: `run_config.json`, `val_log.csv` and `ckpts/<step>_pi.ckpt`.
The full runs (replay buffers, all checkpoints, logs) stay in `results/rl/`,
which is not in git.

**Four cases:** θ is diagonal (7 weights) or a full matrix (7 weights + 21 couplings), and either
constant for the whole track or chosen from the road ahead at every step.

| Folder | θ | Seed | Checkpoint | Full lap | Test section (corners 5+6) | Hairpin |
|---|---|---|---|---|---|---|
| `step12b_constant_seed0` | diagonal, constant | 0 | 60 000 | 203.36 s | 29.92 s | 31.20 s |
| `step12b_constant_seed1` | diagonal, constant | 1 | 170 000 | 203.12 s | 29.20 s | 31.68 s |
| `step12b_constant_seed2` | diagonal, constant | 2 | 160 000 | fails at the hairpin (700 m) | 28.96 s | 29.60 s |
| `step12b_constant_seed3` | diagonal, constant | 3 | 60 000 | **200.80 s** | 28.96 s | 30.40 s |
| `step12c_constant_full_seed0` | full, constant | 0 | 80 000 | 201.12 s | 29.52 s | 31.20 s |
| `step12c_constant_full_seed1` | full, constant | 1 | 60 000 | 203.92 s | 30.64 s | 30.24 s |
| `step12c_constant_full_seed2` | full, constant | 2 | 20 000 | 203.36 s | 31.04 s | 30.32 s |
| `step12c_constant_full_seed3` | full, constant | 3 | 170 000 | 201.28 s | 29.44 s | 29.52 s |
| `step13b_road_seed0` | diagonal, from road | 0 | 150 000 | 202.64 s | 28.88 s | 31.68 s |
| `step13b_road_seed1` | diagonal, from road | 1 | 30 000 | 208.40 s | 28.64 s | time limit |
| `step13b_road_seed2` | diagonal, from road | 2 | 160 000 | 210.56 s | 32.56 s | 32.56 s |
| `step13b_road_seed3` | diagonal, from road | 3 | 70 000 | fails at 1679 m | fails | 32.88 s |
| `step13c_road_full_seed0` | full, from road | 0 | 90 000 | 205.04 s | 29.84 s | 30.48 s |
| `step13c_road_full_seed1` | full, from road | 1 | 60 000 | 203.28 s | 29.52 s | 31.28 s |
| `step13c_road_full_seed2` | full, from road | 2 | 140 000 | 202.48 s | 29.12 s | 30.96 s |
| `step13c_road_full_seed3` | full, from road | 3 | 180 000 | 206.64 s | 30.96 s | 33.12 s |
| *N = 38 default* | | | | *194.40 s* | *27.04 s* | *27.44 s* |
| *N = 10 default* | | | | *224.16 s* | *31.12 s* | *32.32 s* |

**Measurements:** one start each, 2026-11-24 to 2026-11-29, with `scripts/compare.py`.
- **Full lap:** starts at s = 0 m and 10 m/s.
- **Test section:** starts at s = 1300 m and 20 m/s.
- **Hairpin:** starts at s = 450 m and 25 m/s and ends at 1000 m.

**12c and 13c seed 3:** taken from runs repeated after the first ones ran out of memory. Their checkpoint
is from later in training.

**Training settings:** all runs used 200 000 steps, tracking weight 1.0, failure penalty 100, and
validation on corners 12+13 and the hairpin. The stage weights were the frozen Optuna ones. Details and
discussion: `ROADMAP.md`, Steps 12 and 13 and "Stage B".

**Plot:** `comparison.png` has five panels: speed, deviation from the raceline, time, distance from the car
body to the edge, and controller time per step (log scale, red line at 80 ms = one MPC step).

## Compare them

```bash
source .venv/bin/activate

# Full lap, live: N = 38, N = 10 default, then the best seed of each of the four cases
python scripts/compare.py --start lap --live --learned policies/step12b_constant_seed3 \
    policies/step12c_constant_full_seed0 policies/step13b_road_seed0 policies/step13c_road_full_seed2

# Full lap, live: just one diagonal constant and one diagonal road-dependent policy
python scripts/compare.py --start lap --live \
    --learned policies/step12b_constant_seed3 policies/step13b_road_seed0

# Held-out test section, with TUM's Mode 2 panels
python scripts/compare.py --live 2 \
    --learned policies/step12b_constant_seed3 policies/step13b_road_seed0

# Only the hairpin (corners 3+4): from s = 450 m at 25 m/s to 1000 m
python scripts/compare.py --start hairpin --live \
    --learned policies/step12b_constant_seed3 policies/step13b_road_seed0

# All sixteen, without the live view (table and plot only)
python scripts/compare.py --start lap --learned policies/step1*

# Redraw the plot of a saved comparison (no driving)
python scripts/compare.py --replot results/compare/<folder>
```

Results (plot, table, one CSV per controller) go to `results/compare/<time>/`.

**First run:** this compiles the solvers, which takes a few minutes.

**Constant-θ policies** (`step12b_*`, `step12c_*`) also run in the normal runner:

```bash
python scripts/run_baseline.py --N 10 --steps 3000 --controller leapc-unshifted \
    --learned policies/step12b_constant_seed3 --live
```
