"""Leap-C differentiable MPC with a learnable diagonal terminal cost (ROADMAP step 8).

Dynamics, stage cost, constraints and solver settings come from ``ocp.build_ocp``;
this module changes only what Leap-C needs:

* dynamics become an explicit RK4 map (``DISCRETE``), because acados provides
  parameter sensitivities only for discrete dynamics. Substeps match the ERK
  integrator of the Phase 1 controller.
* expressions are rebuilt in SX around the parameter manager's symbols.
* the terminal cost reads theta (``p_global``, differentiable). Curvature and
  track edges stay non-differentiable stage parameters ("track").

Terminal cost, docs/PROBLEM_SPEC.md section 3 (the supervisor's form), with
xi = [ey, epsi, vx, vy, r, delta, a] (the terminal state without s):

* stage A, ``DiagonalTerminalTheta``: V_f = sum_i exp(log_weights_i) * xi_i^2.
* stage B, ``FullMatrixTheta``: V_f = (D xi)' R (D xi), D = diag(exp(log_weights / 2)),
  R a correlation matrix (unit diagonal) built from 21 couplings. The diagonal
  weights keep their meaning and bounds; the couplings only add cross terms,
  and all-zero couplings give exactly stage A.

As with ``ocp.py``, external/TUM-CONTROL must be on sys.path.
"""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass

import casadi as ca
import gymnasium as gym
import numpy as np
from acados_template import AcadosModel
from leap_c.diff_mpc.initializer import AcadosDiffMpcInitializer
from leap_c.parameters import AcadosParameterManager
from leap_c.torch import AcadosDiffMpcTorch

from latch13.controllers.ocp import (
    QuadraticTerminalCost, SolverOptions, build_ocp, zero_terminal_cost,
)

# Use whenever gradients through the MPC matter (SAC-FOP). At the Phase 1
# stationarity tolerance (1e-3) the forward solve is fine for driving, but
# about 36 % of the nonzero du0/dtheta miss the 1e-3 accuracy target and about
# 4 % are off by more than 10 % (active set not resolved). Costs about 2.2x the
# solve time. SAC-ZOP does not need it.
SENSITIVITY_SOLVER_OPTIONS = SolverOptions(
    nlp_solver_tol_stat=1e-8,
    nlp_solver_tol_eq=1e-10,
    nlp_solver_tol_ineq=1e-10,
    nlp_solver_tol_comp=1e-9,
    qp_solver_tol_stat=1e-11,
    qp_solver_tol_eq=1e-11,
    qp_solver_tol_ineq=1e-11,
    qp_solver_tol_comp=1e-11,
    nlp_solver_max_iter=2000,
)


@dataclass(frozen=True)
class DiagonalTerminalTheta:
    """Initial values and RL bounds of theta.

    Keep defaults strictly inside the bounds: the SAC actor squashes with tanh,
    so a default on a bound has almost no gradient and no exploration. The
    supervisor's lower bound of 0.01 is therefore 1e-4, below the 0.01 start
    values of vx and a.

    The vx weight has its own, narrow bounds (2026-11-24, docs/PROBLEM_SPEC.md
    section 3): it acts as a cruise-speed setting. Below about 0.003 it has no
    effect; from about 0.1 the car stops, which can only end an episode.
    """

    # ey, epsi, vx, vy, r, delta, a: the default terminal cost of ocp.py
    weights: tuple = tuple(getattr(QuadraticTerminalCost(), name) for name in (
        "ey", "epsi", "vx", "vy", "yaw_rate", "steering_angle", "acceleration"))
    weights_min: tuple = (1e-4, 1e-4, 1e-3, 1e-4, 1e-4, 1e-4, 1e-4)
    weights_max: tuple = (1000.0, 1000.0, 0.05, 1000.0, 1000.0, 1000.0, 1000.0)

    def defaults(self):
        return OrderedDict(log_weights=np.log(np.asarray(self.weights, dtype=float)))

    form = "diagonal"

    def terminal_cost(self, x, symbols):
        return _weighted_square(x, symbols["log_weights"])

    def space(self):
        if not len(self.weights) == len(self.weights_min) == len(self.weights_max):
            raise ValueError("weights, weights_min and weights_max must have the same length")
        low = OrderedDict(log_weights=np.log(np.asarray(self.weights_min, dtype=float)))
        high = OrderedDict(log_weights=np.log(np.asarray(self.weights_max, dtype=float)))
        for name, value in DiagonalTerminalTheta.defaults(self).items():
            if not np.all((low[name] < value) & (value < high[name])):
                raise ValueError(f"Default {name} must lie strictly inside its bounds")
        return gym.spaces.Dict(OrderedDict(
            (name, gym.spaces.Box(low[name], high[name], dtype=np.float64)) for name in low
        ))


def _rk4(rhs, x, u, p, dt, substeps):
    """Explicit RK4 map over one shooting interval with constant controls."""
    h = dt / substeps
    for _ in range(substeps):
        k1 = rhs(x, u, p)
        k2 = rhs(x + h / 2 * k1, u, p)
        k3 = rhs(x + h / 2 * k2, u, p)
        k4 = rhs(x + h * k3, u, p)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def _scaled_state(x, log_weights):
    """D xi with D = diag(exp(log_weights / 2)) and xi the terminal state without s."""
    return ca.exp(log_weights / 2) * x[1:]


def _weighted_square(x, log_weights):
    # The vy, r and delta weights must stay well above zero for SQP convergence
    # (STEP3_SOLVER_ISSUES.md); they start at 10 as in Phase 1.
    return ca.sumsqr(_scaled_state(x, log_weights))


def correlation_factor(couplings, size):
    """Lower-triangular C with unit-length rows, so that R = C C' is a correlation matrix.

    Row i holds [couplings of row i, 1] divided by its length; the couplings
    fill the strict lower triangle row by row: (1,0), (2,0), (2,1), (3,0), ...
    Works for CasADi symbols and for numpy arrays.
    """
    rows, k = [], 0
    for i in range(size):
        entries = [couplings[k + j] for j in range(i)] + [1.0]
        k += i
        length = ca.sqrt(sum(entry**2 for entry in entries))
        rows.append([entry / length for entry in entries] + [0.0] * (size - i - 1))
    return ca.vertcat(*[ca.horzcat(*row) for row in rows])


@dataclass(frozen=True)
class FullMatrixTheta(DiagonalTerminalTheta):
    """Stage B: the diagonal weights of stage A plus 21 couplings (spec section 3).

    P = D R D with the same weights, bounds and initial values as stage A, and
    R = C C' a correlation matrix. A coupling z sets the off-diagonal entries of
    its row of C; with all couplings 0, R = I and P equals stage A exactly.
    ``coupling_max`` bounds each coupling (3 allows correlations up to about 0.95).
    """

    coupling_max: float = 3.0
    form = "full"

    @property
    def size(self):
        return len(self.weights)

    def defaults(self):
        values = super().defaults()
        values["couplings"] = np.zeros(self.size * (self.size - 1) // 2)
        return values

    def space(self):
        base = super().space()
        count = self.size * (self.size - 1) // 2
        boxes = OrderedDict(base.spaces)
        if not self.coupling_max > 0:
            raise ValueError("coupling_max must be positive, so that the zero default lies inside")
        boxes["couplings"] = gym.spaces.Box(np.full(count, -self.coupling_max), np.full(count, self.coupling_max),
                                            dtype=np.float64)
        return gym.spaces.Dict(boxes)

    def terminal_cost(self, x, symbols):
        factor = correlation_factor(symbols["couplings"], self.size)
        return ca.sumsqr(factor.T @ _scaled_state(x, symbols["log_weights"]))


THETA_FORMS = {"diagonal": DiagonalTerminalTheta, "full": FullMatrixTheta}


def theta_spec(form="diagonal"):
    """The theta definition of a form name ("diagonal" or "full")."""
    if form not in THETA_FORMS:
        raise ValueError(f"Unknown theta form {form!r}, expected one of {sorted(THETA_FORMS)}")
    return THETA_FORMS[form]()


def build_leapc_ocp(
    config_dir, N=10, dt=0.08, *,
    theta=None, stage_weights=None, constraints=None, solver_options=None,
):
    """Return (ocp, manager, param_space, defaults) without generating code."""
    theta = theta if theta is not None else DiagonalTerminalTheta()
    param_space, defaults = theta.space(), theta.defaults()

    # x0 is a placeholder; the differentiable MPC sets it at every solve.
    x0 = np.array([0, 0, 0, 10.0, 0, 0, 0, 0])
    ocp = build_ocp(
        config_dir, x0, N, dt, stage_weights=stage_weights, terminal_cost=zero_terminal_cost,
        constraints=constraints, solver_options=solver_options,
    )
    options, phase1 = ocp.solver_options, ocp.model
    substeps = int(np.ravel(options.sim_method_num_steps)[0])
    if options.integrator_type != "ERK" or int(np.ravel(options.sim_method_num_stages)[0]) != 4:
        raise ValueError("Expected the Phase 1 four-stage ERK integrator to reproduce with RK4")
    expressions = ca.Function(
        "phase1_expressions", [phase1.x, phase1.u, phase1.p],
        [phase1.f_expl_expr, phase1.cost_expr_ext_cost, phase1.con_h_expr],
    )

    manager = AcadosParameterManager(N_horizon=N, casadi_type="SX")
    track = manager.register_parameter("track", np.array(ocp.parameter_values, dtype=float))
    symbols = {name: manager.register_parameter(name, value, differentiable=True)
               for name, value in defaults.items()}

    x, u = ca.SX.sym("x", phase1.x.numel()), ca.SX.sym("u", phase1.u.numel())
    _, stage_cost, h = expressions(x, u, track)

    model = AcadosModel()
    model.name = f"latch13_leapc_N{N}"
    model.x, model.u = x, u
    model.p = track
    model.disc_dyn_expr = _rk4(lambda *args: expressions(*args)[0], x, u, track, dt, substeps)
    model.cost_expr_ext_cost = stage_cost
    model.cost_expr_ext_cost_e = theta.terminal_cost(x, symbols)
    model.con_h_expr = h
    model.con_h_expr_e = h
    ocp.model = model
    options.integrator_type = "DISCRETE"
    return ocp, manager, param_space, defaults


class RacelineInitializer(AcadosDiffMpcInitializer):
    """Cold start from the measured state, blending back to the raceline.

    Same guess as the Phase 1 runner; Leap-C's default zero iterate would put
    the vehicle model at vx = 0, where the slip angles are undefined.
    """

    def __init__(self, ocp, dt, blend_time=1.0):
        self.ocp, self.dt, self.blend_time = ocp, float(dt), float(blend_time)
        self._template = None  # dimensions exist only after solver generation

    def single_iterate(self, solver_input):
        if self._template is None:
            self._template = self.ocp.create_default_initial_iterate().flatten()
        iterate = deepcopy(self._template)
        x0 = np.asarray(solver_input.x0, dtype=float).reshape(-1)
        time = self.dt * np.arange(self.ocp.solver_options.N_horizon + 1)
        speed = max(float(x0[3]), 1.0)
        guess = x0 * np.exp(-time / self.blend_time)[:, None]
        guess[:, 0], guess[:, 3] = x0[0] + time * speed, speed
        guess[0] = x0
        iterate.x = guess.ravel()
        iterate.u = np.zeros_like(iterate.u)
        return iterate


def build_diff_mpc(
    config_dir, export_directory, N=10, dt=0.08, *,
    theta=None, stage_weights=None, constraints=None, solver_options=None,
    n_batch_init=64, num_threads=8, dtype=None, verbose=False,
):
    """Compile the batched differentiable MPC; return (mpc, param_space, defaults).

    Call it with ``params`` holding "log_weights" (B, 7), for the full-matrix
    form also "couplings" (B, 21), and "track" (B, N+1, 3) = [curvature, ey_min,
    ey_max]. Use float64
    states: progress s reaches kilometres. Give each configuration its own
    export directory, so compiled code can be reused.

    The default solver options are those of Phase 1. Pass
    ``solver_options=SENSITIVITY_SOLVER_OPTIONS`` when using the gradients.
    """
    ocp, manager, param_space, defaults = build_leapc_ocp(
        config_dir, N, dt, theta=theta, stage_weights=stage_weights,
        constraints=constraints, solver_options=solver_options,
    )
    mpc = AcadosDiffMpcTorch(
        ocp, manager, initializer=RacelineInitializer(ocp, dt),
        export_directory=export_directory, n_batch_init=n_batch_init,
        num_threads_batch_solver=num_threads, dtype=dtype, verbose=verbose,
    )
    return mpc, param_space, defaults
