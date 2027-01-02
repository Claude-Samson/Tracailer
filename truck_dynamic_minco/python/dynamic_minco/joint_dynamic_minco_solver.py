"""WP2.3 & WP2.4: Joint Dynamic MINCO offline sparse NLP solver (CasADi + IPOPT).

Jointly optimizes:
  - C^2-continuous 4-DOF piecewise quintic MINCO states (q_k, qdot_k, qddot_k),
  - C^1-continuous cubic Hermite steering actuator states (delta_k, ddelta_k),
  - Control trajectories (delta_cmd, Fx) and optional segment durations T_i,
subject to:
  - 4-point Gauss-Lobatto 4-DOF Lagrangian + smooth Fiala + load-transfer dynamics equalities,
  - Hermite-Simpson first-order steering actuator equalities,
  - Hard combined tire friction circle, normal load non-negativity, LTR screening,
    articulation angle/rate, steering angle/rate, speed/yaw/lateral-accel bounds,
  - Road corridor boundaries and full-body tractor + trailer obstacle avoidance.

IMPORTANT (ADR-006 / G2): IPOPT Solve_Succeeded NEVER substitutes for independent C++
fine-grid RK4 & swept collision verification (see independent_verifier.py).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import casadi as ca
import numpy as np

from dynamic_minco.minco_symbolic import (
    LOBATTO4_INTERIOR_NODES,
    VariableScaling,
    cubic_hermite_eval,
    eval_quintic_hermite,
    quintic_hermite_coeffs,
    quintic_physical_descending_coeffs,
    quintic_segment_jerk_energy,
)
from dynamic_minco.truck_dynamics_casadi import CasadiTruckDynamics, TruckCasadiParams


@dataclass(frozen=True)
class ObjectiveWeights:
    """Dimensionless weights matching 02_DYNAMIC_MINCO_OPTIMIZATION.md §4.4."""

    w_position_jerk: float = 1.0
    w_yaw_smooth: float = 2.0
    w_articulation_smooth: float = 3.0
    w_steering_rate: float = 2.0
    w_control_effort: float = 0.5
    w_reference_tracking: float = 4.0
    w_duration: float = 0.15
    w_segment_uniformity: float = 1.0


@dataclass(frozen=True)
class DynamicMincoConstraints:
    max_tire_friction_utilization: float = 0.88
    min_normal_load_n: float = 5000.0
    max_abs_ltr: float = 0.80
    max_abs_articulation_rad: float = 1.05
    max_abs_articulation_rate_radps: float = 0.70
    max_abs_lateral_accel_mps2: float = 3.0
    max_abs_yaw_rate_radps: float = 0.55
    min_speed_mps: float = 2.0
    max_speed_mps: float = 23.0
    obstacle_safety_margin_m: float = 0.15
    road_safety_margin_m: float = 0.10


@dataclass(frozen=True)
class DynamicMincoProblem:
    q0: np.ndarray  # [X1, Y1, psi1, psi2]
    v0: np.ndarray  # [X1d, Y1d, psi1d, psi2d]
    delta0_rad: float
    fx0_n: float

    # Reference trajectory arrays (from Stage A warm start or smooth reference path)
    ref_time_sec: np.ndarray
    ref_x1_m: np.ndarray
    ref_y1_m: np.ndarray
    ref_psi1_rad: np.ndarray
    ref_psi2_rad: np.ndarray
    ref_vx1_mps: np.ndarray
    ref_vy1_mps: np.ndarray
    ref_r1_radps: np.ndarray
    ref_r2_radps: np.ndarray
    ref_delta_rad: np.ndarray
    ref_dcmd_rad: np.ndarray
    ref_fx_n: np.ndarray

    # Terminal target constraints (soft/box tolerances around final reference state)
    terminal_y_tol_m: float = 0.25
    terminal_psi1_tol_rad: float = 0.04
    terminal_psi2_tol_rad: float = 0.06
    terminal_x_min_m: float | None = None

    # Road & obstacle geometry
    road_y_min_m: float | None = None
    road_y_max_m: float | None = None
    circle_obstacles: tuple[tuple[float, float, float], ...] = ()
    road_mu: float = 0.80

    # Solver & discretization config
    num_segments: int = 10
    free_duration: bool = True
    max_cpu_time_s: float = 30.0
    max_iter: int = 300
    ipopt_tol: float = 1e-5
    weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    constraints: DynamicMincoConstraints = field(default_factory=DynamicMincoConstraints)


@dataclass(frozen=True)
class NlpSolveResult:
    solver_succeeded: bool
    timed_out: bool
    error_code: str
    ipopt_return_status: str
    solve_time_sec: float
    iterations: int
    objective_value: float
    total_duration_sec: float
    max_dynamics_accel_residual: float
    max_steering_residual_rad: float
    # Segment polynomial data (convertible to C++ PolyTrajectory<4, 5>)
    segment_durations_s: np.ndarray
    quintic_desc_coeffs: np.ndarray  # shape (N, 4, 6)
    # Dense evaluated trajectory & controls (for independent C++ verification)
    time_sec: np.ndarray
    q: np.ndarray  # shape (M, 4)
    qdot: np.ndarray  # shape (M, 4)
    qddot: np.ndarray  # shape (M, 4)
    qjerk: np.ndarray  # shape (M, 4)
    delta_actual_rad: np.ndarray
    delta_rate_radps: np.ndarray
    delta_cmd_rad: np.ndarray
    fx_cmd_n: np.ndarray
    # NLP-side metrics
    position_jerk_energy: float
    max_nlp_friction_util: float
    max_nlp_abs_ltr: float
    max_nlp_abs_ay_mps2: float
    max_nlp_abs_steer_rate_radps: float


def _build_covering_disks(
    poly_vertices: np.ndarray, num_disks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build a mathematically conservative multi-disk cover of a rectangular body polygon.

    Returns (centers_body [K, 2], radii [K]) such that the union of disks strictly contains
    the bounding rectangle of poly_vertices with zero gaps along the vehicle flanks.
    """
    x_min = float(np.min(poly_vertices[:, 0]))
    x_max = float(np.max(poly_vertices[:, 0]))
    y_min = float(np.min(poly_vertices[:, 1]))
    y_max = float(np.max(poly_vertices[:, 1]))
    y_mid = 0.5 * (y_min + y_max)
    half_w = 0.5 * (y_max - y_min)
    dx = (x_max - x_min) / float(num_disks)
    radius = math.hypot(half_w, 0.5 * dx)
    xs = x_min + (np.arange(num_disks, dtype=np.float64) + 0.5) * dx
    centers = np.column_stack([xs, np.full(num_disks, y_mid, dtype=np.float64)])
    radii = np.full(num_disks, radius, dtype=np.float64)
    return centers, radii


class JointDynamicMincoSolver:
    """Offline CasADi + IPOPT sparse NLP solver for 4-DOF Joint Dynamic MINCO."""

    def __init__(
        self,
        params: TruckCasadiParams,
        *,
        tire_mode: str = "fiala",
        scaling: VariableScaling = VariableScaling(),
    ) -> None:
        self.params = params
        self.scaling = scaling
        self.dyn = CasadiTruckDynamics(params, tire_mode=tire_mode)
        # Conservative full-body disk covering: 4 tractor disks + 8 trailer disks = 12 disks total
        tr_centers, tr_radii = _build_covering_disks(params.tractor_polygon, 4)
        tl_centers, tl_radii = _build_covering_disks(params.trailer_polygon, 8)
        self._disk_radii = np.concatenate([tr_radii, tl_radii])

        # Build symbolic function for all 12 body-covering disk centers in world frame
        q_sym = ca.SX.sym("q_obs", 4)
        p1 = q_sym[0:2]
        c1, s1 = ca.cos(q_sym[2]), ca.sin(q_sym[2])
        c2, s2 = ca.cos(q_sym[3]), ca.sin(q_sym[3])
        R1 = ca.vertcat(ca.horzcat(c1, -s1), ca.horzcat(s1, c1))
        R2 = ca.vertcat(ca.horzcat(c2, -s2), ca.horzcat(s2, c2))
        p2 = p1 - params.l_h * ca.vertcat(c1, s1) - params.l_t * ca.vertcat(c2, s2)
        all_centers = [p1 + R1 @ ca.DM(v) for v in tr_centers] + [
            p2 + R2 @ ca.DM(v) for v in tl_centers
        ]
        self._obs_disks_fn = ca.Function("obs_disks_fn", [q_sym], [ca.horzcat(*all_centers)])

    def _compute_exact_qddot(
        self, q: np.ndarray, qdot: np.ndarray, delta: float, fx: float, mu: float
    ) -> np.ndarray:
        M = np.array(self.dyn.mass_matrix_fn(q))
        h = np.array(self.dyn.coriolis_fn(q, qdot)).reshape(4)
        a = np.zeros(4, dtype=np.float64)
        for _ in range(5):
            Q = np.array(
                self.dyn.generalized_force_fn(q, qdot, a, delta, fx, mu)
            ).reshape(4)
            a = np.linalg.solve(M, Q - h)
        return a

    def solve(self, problem: DynamicMincoProblem) -> NlpSolveResult:
        t_wall_start = time.perf_counter()
        p = self.params
        N = int(problem.num_segments)
        sc = self.scaling
        lim = problem.constraints
        wt = problem.weights

        # Prepare uniform-time samples from reference trajectory for warm start & reference tracking.
        T_ref_total = float(problem.ref_time_sec[-1] - problem.ref_time_sec[0])
        t_nodes = np.linspace(
            float(problem.ref_time_sec[0]), float(problem.ref_time_sec[-1]), N + 1
        )
        T_seg_init = T_ref_total / float(N)

        def interp_ref(arr: np.ndarray, tq: np.ndarray) -> np.ndarray:
            return np.interp(tq, problem.ref_time_sec, arr)

        ref_x = interp_ref(problem.ref_x1_m, t_nodes)
        ref_y = interp_ref(problem.ref_y1_m, t_nodes)
        ref_psi1 = interp_ref(np.unwrap(problem.ref_psi1_rad), t_nodes)
        ref_psi2 = interp_ref(np.unwrap(problem.ref_psi2_rad), t_nodes)
        ref_vx = interp_ref(problem.ref_vx1_mps, t_nodes)
        ref_vy = interp_ref(problem.ref_vy1_mps, t_nodes)
        ref_r1 = interp_ref(problem.ref_r1_radps, t_nodes)
        ref_r2 = interp_ref(problem.ref_r2_radps, t_nodes)
        ref_delta = interp_ref(problem.ref_delta_rad, t_nodes)
        ref_dcmd = interp_ref(problem.ref_dcmd_rad, t_nodes)
        ref_fx = interp_ref(problem.ref_fx_n, t_nodes)

        # Build world-frame warm start q_ws, v_ws, a_ws
        q_ws = np.column_stack([ref_x, ref_y, ref_psi1, ref_psi2])
        q_ws[0] = problem.q0
        v_ws = np.column_stack([
            np.cos(ref_psi1) * ref_vx - np.sin(ref_psi1) * ref_vy,
            np.sin(ref_psi1) * ref_vx + np.cos(ref_psi1) * ref_vy,
            ref_r1,
            ref_r2,
        ])
        v_ws[0] = problem.v0
        ref_delta[0] = problem.delta0_rad
        ref_fx[0] = problem.fx0_n

        a_ws = np.zeros_like(q_ws)
        ddelta_ws = np.zeros(N + 1, dtype=np.float64)
        for k in range(N + 1):
            a_ws[k] = self._compute_exact_qddot(
                q_ws[k], v_ws[k], float(ref_delta[k]), float(ref_fx[k]), problem.road_mu
            )
            ddelta_ws[k] = (ref_dcmd[k] - ref_delta[k]) / p.tau_delta

        t_mids = 0.5 * (t_nodes[:-1] + t_nodes[1:])
        ref_dcmd_mid = interp_ref(problem.ref_dcmd_rad, t_mids)

        # Reference tracking targets at interior Lobatto nodes
        ref_xy_lobatto = []
        for i in range(N):
            seg_pts = []
            for u in LOBATTO4_INTERIOR_NODES:
                tu = t_nodes[i] + u * T_seg_init
                seg_pts.append((
                    float(np.interp(tu, problem.ref_time_sec, problem.ref_x1_m)),
                    float(np.interp(tu, problem.ref_time_sec, problem.ref_y1_m)),
                    float(np.interp(tu, problem.ref_time_sec, np.unwrap(problem.ref_psi1_rad))),
                ))
            ref_xy_lobatto.append(seg_pts)

        # --- Build CasADi Opti / raw MX NLP ---
        w_vars: list[ca.MX] = []
        w0: list[float] = []
        lbw: list[float] = []
        ubw: list[float] = []

        def add_var(
            name: str, dim: int, init_val: np.ndarray | float, lb: np.ndarray | float, ub: np.ndarray | float, scale: np.ndarray | float
        ) -> ca.MX:
            v_norm = ca.MX.sym(name, dim)
            s_arr = np.broadcast_to(np.asarray(scale, dtype=np.float64), (dim,))
            init_arr = np.broadcast_to(np.asarray(init_val, dtype=np.float64), (dim,))
            lb_arr = np.broadcast_to(np.asarray(lb, dtype=np.float64), (dim,))
            ub_arr = np.broadcast_to(np.asarray(ub, dtype=np.float64), (dim,))
            w_vars.append(v_norm)
            w0.extend((init_arr / s_arr).tolist())
            lbw.extend((lb_arr / s_arr).tolist())
            ubw.extend((ub_arr / s_arr).tolist())
            return v_norm * ca.DM(s_arr)

        q_list: list[ca.MX] = []
        v_list: list[ca.MX] = []
        a_list: list[ca.MX] = []
        delta_list: list[ca.MX] = []
        ddelta_list: list[ca.MX] = []
        dcmd_list: list[ca.MX] = []
        fx_list: list[ca.MX] = []
        dcmd_mid_list: list[ca.MX] = []
        T_list: list[ca.MX] = []

        inf = 1e6
        for k in range(N + 1):
            if k == 0:
                qk = add_var(f"q_{k}", 4, problem.q0, problem.q0, problem.q0, sc.q_scale)
                vk = add_var(f"v_{k}", 4, problem.v0, problem.v0, problem.v0, sc.qdot_scale)
                dk = add_var(f"d_{k}", 1, problem.delta0_rad, problem.delta0_rad, problem.delta0_rad, sc.delta_scale)
            else:
                q_lb = np.array([-inf, -inf, -2.0 * math.pi, -2.0 * math.pi])
                q_ub = np.array([inf, inf, 2.0 * math.pi, 2.0 * math.pi])
                if k == N:
                    if problem.terminal_x_min_m is not None:
                        q_lb[0] = problem.terminal_x_min_m
                    q_lb[1] = ref_y[-1] - problem.terminal_y_tol_m
                    q_ub[1] = ref_y[-1] + problem.terminal_y_tol_m
                    q_lb[2] = ref_psi1[-1] - problem.terminal_psi1_tol_rad
                    q_ub[2] = ref_psi1[-1] + problem.terminal_psi1_tol_rad
                    q_lb[3] = ref_psi2[-1] - problem.terminal_psi2_tol_rad
                    q_ub[3] = ref_psi2[-1] + problem.terminal_psi2_tol_rad

                qk = add_var(f"q_{k}", 4, q_ws[k], q_lb, q_ub, sc.q_scale)
                v_lb = np.array([-lim.max_speed_mps, -lim.max_speed_mps, -lim.max_abs_yaw_rate_radps, -lim.max_abs_yaw_rate_radps])
                v_ub = np.array([lim.max_speed_mps, lim.max_speed_mps, lim.max_abs_yaw_rate_radps, lim.max_abs_yaw_rate_radps])
                vk = add_var(f"v_{k}", 4, v_ws[k], v_lb, v_ub, sc.qdot_scale)
                dk = add_var(f"d_{k}", 1, ref_delta[k], -p.max_steer_rad, p.max_steer_rad, sc.delta_scale)

            a_lim = np.array([10.0, 10.0, 5.0, 5.0])
            ak = add_var(f"a_{k}", 4, a_ws[k], -a_lim, a_lim, sc.qddot_scale)
            ddk = add_var(
                f"dd_{k}", 1, ddelta_ws[k], -p.max_steer_rate_radps, p.max_steer_rate_radps, sc.delta_dot_scale
            )
            dcmdk = add_var(
                f"dcmd_{k}", 1, ref_dcmd[k], -p.max_steer_rad, p.max_steer_rad, sc.delta_cmd_scale
            )
            fxk = add_var(
                f"fx_{k}", 1, ref_fx[k], -p.max_total_brake_n, p.max_total_drive_n, sc.fx_scale
            )

            q_list.append(qk)
            v_list.append(vk)
            a_list.append(ak)
            delta_list.append(dk)
            ddelta_list.append(ddk)
            dcmd_list.append(dcmdk)
            fx_list.append(fxk)

        for i in range(N):
            dcmd_mid_list.append(
                add_var(
                    f"dcmd_mid_{i}", 1, ref_dcmd_mid[i], -p.max_steer_rad, p.max_steer_rad, sc.delta_cmd_scale
                )
            )
            if problem.free_duration:
                T_lo = max(0.15, 0.70 * T_seg_init)
                T_hi = max(T_lo + 0.1, 1.35 * T_seg_init)
            else:
                T_lo = T_seg_init
                T_hi = T_seg_init
            T_list.append(add_var(f"T_{i}", 1, T_seg_init, T_lo, T_hi, sc.duration_scale))

        # --- Constraints and Dimensionless Objective ---
        g_list: list[ca.MX] = []
        lbg: list[float] = []
        ubg: list[float] = []

        def add_eq(expr: ca.MX, scale: np.ndarray | float = 1.0) -> None:
            dim = expr.size1()
            s_arr = np.broadcast_to(np.asarray(scale, dtype=np.float64), (dim,))
            g_list.append(expr / ca.DM(s_arr))
            lbg.extend([0.0] * dim)
            ubg.extend([0.0] * dim)

        def add_ineq(expr: ca.MX, lb: np.ndarray | float, ub: np.ndarray | float) -> None:
            dim = expr.size1()
            lb_arr = np.broadcast_to(np.asarray(lb, dtype=np.float64), (dim,))
            ub_arr = np.broadcast_to(np.asarray(ub, dtype=np.float64), (dim,))
            g_list.append(expr)
            lbg.extend(lb_arr.tolist())
            ubg.extend(ub_arr.tolist())

        # Characteristic force/torque scale for dimensionless O(1) dynamics residuals
        m_tot = p.m1 + p.m2
        dyn_scale = np.array([
            m_tot * 5.0,
            m_tot * 5.0,
            (p.I1 + p.m2 * p.l_h * p.l_h) * 1.0,
            (p.I2 + p.m2 * p.l_t * p.l_t) * 1.0,
        ])
        steer_eq_scale = 0.10

        # Initial junction dynamics & steering actuator equalities (u = 0 on segment 0)
        res0 = self.dyn.dynamics_residual_fn(
            q_list[0], v_list[0], a_list[0], delta_list[0], fx_list[0], problem.road_mu
        )
        add_eq(res0, dyn_scale)
        add_eq(p.tau_delta * ddelta_list[0] - (dcmd_list[0] - delta_list[0]), steer_eq_scale)

        def add_node_hard_constraints(
            qu: ca.MX, vu: ca.MX, au: ca.MX, du: ca.MX, ddu: ca.MX, fxu: ca.MX
        ) -> tuple[ca.MX, ca.MX, ca.MX]:
            util_sq, fz, ltr, accel_body, _ = self.dyn.observables_fn(
                qu, vu, au, du, fxu, problem.road_mu
            )
            # 1. Combined tire friction circle on all 3 axle groups
            add_ineq(util_sq, -inf, lim.max_tire_friction_utilization**2)
            # 2. Normal load non-negativity (scaled to 100 kN units)
            add_ineq(fz / 1e5, lim.min_normal_load_n / 1e5, inf)
            # 3. Quasi-static LTR screening bound
            add_ineq(ltr, -lim.max_abs_ltr, lim.max_abs_ltr)
            # 4. Articulation angle & rate
            add_ineq(qu[2] - qu[3], -lim.max_abs_articulation_rad, lim.max_abs_articulation_rad)
            add_ineq(vu[2] - vu[3], -lim.max_abs_articulation_rate_radps, lim.max_abs_articulation_rate_radps)
            # 5. Tractor longitudinal speed & lateral accelerations
            vx1 = ca.cos(qu[2]) * vu[0] + ca.sin(qu[2]) * vu[1]
            add_ineq(vx1, lim.min_speed_mps, lim.max_speed_mps)
            add_ineq(accel_body[1], -lim.max_abs_lateral_accel_mps2, lim.max_abs_lateral_accel_mps2)
            add_ineq(accel_body[3], -lim.max_abs_lateral_accel_mps2, lim.max_abs_lateral_accel_mps2)
            # 6. Steering angle & rate bounds at interior nodes
            add_ineq(du, -p.max_steer_rad, p.max_steer_rad)
            add_ineq(ddu, -p.max_steer_rate_radps, p.max_steer_rate_radps)

            # 7. Full-body road corridor bounds on all 8 tractor + trailer polygon corners
            if problem.road_y_min_m is not None and problem.road_y_max_m is not None:
                tr_c, tl_c = self.dyn.body_corners_fn(qu)
                all_y = ca.vertcat(tr_c[1, :].T, tl_c[1, :].T)
                add_ineq(
                    all_y,
                    problem.road_y_min_m + lim.road_safety_margin_m,
                    problem.road_y_max_m - lim.road_safety_margin_m,
                )

            # 8. Full-body circular obstacle avoidance via conservative 12-disk covering
            #    using unit-gradient smooth Euclidean signed clearance.
            if problem.circle_obstacles:
                centers = self._obs_disks_fn(qu)  # 2 x K
                req_radii = ca.DM(self._disk_radii + lim.obstacle_safety_margin_m)
                for cx, cy, rad in problem.circle_obstacles:
                    dx = centers[0, :] - cx
                    dy = centers[1, :] - cy
                    dist = ca.sqrt(dx * dx + dy * dy + 1e-4).T  # K x 1
                    add_ineq(dist - (req_radii + rad), 0.0, inf)

            return util_sq, ltr, accel_body

        # Objective accumulators (all dimensionless)
        J_pos_jerk = ca.MX(0.0)
        J_yaw_smooth = ca.MX(0.0)
        J_beta_smooth = ca.MX(0.0)
        J_steer_rate = ca.MX(0.0)
        J_ctrl_effort = ca.MX(0.0)
        J_ref_track = ca.MX(0.0)
        J_uniform = ca.MX(0.0)

        pos_jerk_weights = np.array([1.0, 1.0, 0.0, 0.0]) / (3.0**2)
        yaw_jerk_weights = np.array([0.0, 0.0, 1.0, 1.0]) / (0.8**2)

        for i in range(N):
            Ti = T_list[i]
            dyn_res, steer_res = self.dyn.segment_collocation_residuals(
                q_list[i], v_list[i], a_list[i],
                q_list[i + 1], v_list[i + 1], a_list[i + 1],
                delta_list[i], ddelta_list[i],
                delta_list[i + 1], ddelta_list[i + 1],
                dcmd_list[i], dcmd_mid_list[i], dcmd_list[i + 1],
                fx_list[i], fx_list[i + 1],
                Ti, problem.road_mu,
            )
            for r_dyn in dyn_res:
                add_eq(r_dyn, dyn_scale)
            for r_st in steer_res:
                add_eq(r_st, steer_eq_scale)

            # Longitudinal force rate limit across segment
            add_ineq(
                (fx_list[i + 1] - fx_list[i]) / (Ti * p.max_force_rate_nps),
                -1.0,
                1.0,
            )

            coeffs = quintic_hermite_coeffs(
                q_list[i], v_list[i], a_list[i],
                q_list[i + 1], v_list[i + 1], a_list[i + 1],
                Ti,
            )
            J_pos_jerk += quintic_segment_jerk_energy(coeffs, Ti, pos_jerk_weights)
            J_yaw_smooth += quintic_segment_jerk_energy(coeffs, Ti, yaw_jerk_weights)

            # Enforce hard constraints & accumulate smooth costs at interior Lobatto nodes
            for idx_u, u in enumerate(LOBATTO4_INTERIOR_NODES):
                qu, vu, au, _ = eval_quintic_hermite(coeffs, Ti, u)
                du, ddu = cubic_hermite_eval(
                    delta_list[i], ddelta_list[i], delta_list[i + 1], ddelta_list[i + 1], Ti, u
                )
                fxu = (1.0 - u) * fx_list[i] + u * fx_list[i + 1]
                add_node_hard_constraints(qu, vu, au, du, ddu, fxu)

                beta_dot = vu[2] - vu[3]
                J_beta_smooth += 0.5 * Ti * ((beta_dot / 0.30) ** 2)
                J_steer_rate += 0.5 * Ti * ((ddu / p.max_steer_rate_radps) ** 2)
                J_ctrl_effort += 0.5 * Ti * ((fxu / 50000.0) ** 2)

                rx, ry, rpsi = ref_xy_lobatto[i][idx_u]
                J_ref_track += 0.5 * Ti * (
                    ((qu[1] - ry) / 1.5) ** 2
                    + 0.25 * ((qu[0] - rx) / 5.0) ** 2
                    + ((qu[2] - rpsi) / 0.20) ** 2
                )

            # Also enforce hard constraints at segment end junction k = i + 1
            add_node_hard_constraints(
                q_list[i + 1], v_list[i + 1], a_list[i + 1],
                delta_list[i + 1], ddelta_list[i + 1], fx_list[i + 1],
            )
            J_ref_track += 0.25 * Ti * (
                ((q_list[i + 1][1] - ref_y[i + 1]) / 1.5) ** 2
                + ((q_list[i + 1][2] - ref_psi1[i + 1]) / 0.20) ** 2
            )
            # Smooth steering command transitions
            J_ctrl_effort += 0.5 * (
                ((dcmd_mid_list[i] - dcmd_list[i]) / 0.05) ** 2
                + ((dcmd_list[i + 1] - dcmd_mid_list[i]) / 0.05) ** 2
            )
            if i + 1 < N:
                J_uniform += ((T_list[i + 1] - Ti) / T_seg_init) ** 2

        T_total_expr = ca.sum1(ca.vertcat(*T_list))
        J_total = (
            wt.w_position_jerk * (J_pos_jerk / max(T_ref_total, 1.0))
            + wt.w_yaw_smooth * (J_yaw_smooth / max(T_ref_total, 1.0))
            + wt.w_articulation_smooth * (J_beta_smooth / max(T_ref_total, 1.0))
            + wt.w_steering_rate * (J_steer_rate / max(T_ref_total, 1.0))
            + wt.w_control_effort * (J_ctrl_effort / max(T_ref_total, 1.0))
            + wt.w_reference_tracking * (J_ref_track / max(T_ref_total, 1.0))
            + wt.w_duration * (T_total_expr / max(T_ref_total, 1.0))
            + wt.w_segment_uniformity * J_uniform
        )

        w_vec = ca.vertcat(*w_vars)
        g_vec = ca.vertcat(*g_list)
        nlp = {"x": w_vec, "f": J_total, "g": g_vec}

        ipopt_opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.max_iter": int(problem.max_iter),
            "ipopt.max_cpu_time": float(problem.max_cpu_time_s),
            "ipopt.tol": float(problem.ipopt_tol),
            "ipopt.acceptable_tol": 1e-3,
            "ipopt.acceptable_iter": 10,
            "ipopt.mu_strategy": "adaptive",
            "ipopt.hessian_approximation": "exact",
        }
        solver = ca.nlpsol("joint_dynamic_minco", "ipopt", nlp, ipopt_opts)
        sol = solver(x0=w0, lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)
        stats = solver.stats()
        ret_status = str(stats.get("return_status", "Unknown"))
        solve_time = time.perf_counter() - t_wall_start
        iters = int(stats.get("iter_count", 0))
        succeeded = ret_status in ("Solve_Succeeded", "Solved_To_Acceptable_Level")
        timed_out = ret_status == "Maximum_CpuTime_Exceeded"

        if succeeded:
            err_code = "OK"
        elif timed_out:
            err_code = "SOLVER_TIMEOUT"
        else:
            err_code = "NLP_INFEASIBLE"

        # Extract physical solution via CasADi Function (avoids manual index slicing bugs!)
        extract_fn = ca.Function(
            "extract_sol",
            [w_vec],
            [
                ca.horzcat(*q_list),
                ca.horzcat(*v_list),
                ca.horzcat(*a_list),
                ca.vertcat(*delta_list),
                ca.vertcat(*ddelta_list),
                ca.vertcat(*dcmd_list),
                ca.vertcat(*dcmd_mid_list),
                ca.vertcat(*fx_list),
                ca.vertcat(*T_list),
            ],
        )
        q_opt, v_opt, a_opt, d_opt, dd_opt, dcmd_opt, dcmd_mid_opt, fx_opt, T_opt = [
            np.array(arr, dtype=np.float64) for arr in extract_fn(sol["x"])
        ]
        q_opt = q_opt.T  # (N+1, 4)
        v_opt = v_opt.T
        a_opt = a_opt.T
        d_opt = d_opt.ravel()
        dd_opt = dd_opt.ravel()
        dcmd_opt = dcmd_opt.ravel()
        dcmd_mid_opt = dcmd_mid_opt.ravel()
        fx_opt = fx_opt.ravel()
        T_opt = T_opt.ravel()

        # Reconstruct dense trajectory, polynomial coeffs, jerk energy, and exact collocation residuals.
        sub_per_seg = 25
        desc_coeffs = np.zeros((N, 4, 6), dtype=np.float64)
        t_dense, q_d, v_d, a_d, j_d = [], [], [], [], []
        d_d, dd_d, dcmd_d, fx_d = [], [], [], []
        pos_jerk_energy = 0.0
        max_dyn_res = 0.0
        max_steer_res = 0.0
        max_util = 0.0
        max_ltr = 0.0
        max_ay = 0.0
        max_sr = 0.0

        t_cursor = 0.0
        for i in range(N):
            Ti = float(T_opt[i])
            coeffs = quintic_hermite_coeffs(
                q_opt[i], v_opt[i], a_opt[i], q_opt[i + 1], v_opt[i + 1], a_opt[i + 1], Ti
            )
            desc_coeffs[i] = quintic_physical_descending_coeffs(coeffs, Ti)
            pos_jerk_energy += float(
                quintic_segment_jerk_energy(coeffs, Ti, np.array([1.0, 1.0, 0.0, 0.0]))
            )

            # Evaluate collocation residuals at Lobatto nodes
            for u in (*LOBATTO4_INTERIOR_NODES, 1.0):
                qu, vu, au, _ = eval_quintic_hermite(coeffs, Ti, u)
                du, ddu = cubic_hermite_eval(d_opt[i], dd_opt[i], d_opt[i + 1], dd_opt[i + 1], Ti, u)
                fxu = (1.0 - u) * fx_opt[i] + u * fx_opt[i + 1]
                r_dyn = np.array(
                    self.dyn.dynamics_residual_fn(qu, vu, au, du, fxu, problem.road_mu)
                ).reshape(4)
                M_u = np.array(self.dyn.mass_matrix_fn(qu))
                max_dyn_res = max(max_dyn_res, float(np.linalg.norm(np.linalg.solve(M_u, r_dyn))))

            d_mid, dd_mid = cubic_hermite_eval(d_opt[i], dd_opt[i], d_opt[i + 1], dd_opt[i + 1], Ti, 0.5)
            max_steer_res = max(
                max_steer_res,
                abs(p.tau_delta * dd_mid - (dcmd_mid_opt[i] - d_mid)),
                abs(p.tau_delta * dd_opt[i + 1] - (dcmd_opt[i + 1] - d_opt[i + 1])),
            )

            # Quadratic Lagrange interpolation of delta_cmd through (0, dcmd[i]), (0.5, dcmd_mid[i]), (1, dcmd[i+1])
            n_pts_seg = sub_per_seg + (1 if i == N - 1 else 0)
            for m in range(n_pts_seg):
                u = m / float(sub_per_seg)
                qu, vu, au, ju = eval_quintic_hermite(coeffs, Ti, u)
                du, ddu = cubic_hermite_eval(d_opt[i], dd_opt[i], d_opt[i + 1], dd_opt[i + 1], Ti, u)
                # Quadratic Lagrange basis on {0, 0.5, 1}
                l0 = (1.0 - u) * (1.0 - 2.0 * u)
                l1 = 4.0 * u * (1.0 - u)
                l2 = u * (2.0 * u - 1.0)
                dcmdu = l0 * dcmd_opt[i] + l1 * dcmd_mid_opt[i] + l2 * dcmd_opt[i + 1]
                fxu = (1.0 - u) * fx_opt[i] + u * fx_opt[i + 1]

                util_sq, _, ltr, accel_body, _ = self.dyn.observables_fn(
                    qu, vu, au, du, fxu, problem.road_mu
                )
                max_util = max(max_util, float(np.sqrt(np.max(np.array(util_sq)))))
                max_ltr = max(max_ltr, float(np.max(np.abs(np.array(ltr)))))
                ab = np.array(accel_body).ravel()
                max_ay = max(max_ay, float(max(abs(ab[1]), abs(ab[3]))))
                max_sr = max(max_sr, abs(float(ddu)))

                t_dense.append(t_cursor + u * Ti)
                q_d.append(qu)
                v_d.append(vu)
                a_d.append(au)
                j_d.append(ju)
                d_d.append(float(du))
                dd_d.append(float(ddu))
                dcmd_d.append(float(dcmdu))
                fx_d.append(float(fxu))

            t_cursor += Ti

        return NlpSolveResult(
            solver_succeeded=succeeded,
            timed_out=timed_out,
            error_code=err_code,
            ipopt_return_status=ret_status,
            solve_time_sec=solve_time,
            iterations=iters,
            objective_value=float(sol["f"]),
            total_duration_sec=float(np.sum(T_opt)),
            max_dynamics_accel_residual=max_dyn_res,
            max_steering_residual_rad=max_steer_res,
            segment_durations_s=T_opt,
            quintic_desc_coeffs=desc_coeffs,
            time_sec=np.asarray(t_dense, dtype=np.float64),
            q=np.asarray(q_d, dtype=np.float64),
            qdot=np.asarray(v_d, dtype=np.float64),
            qddot=np.asarray(a_d, dtype=np.float64),
            qjerk=np.asarray(j_d, dtype=np.float64),
            delta_actual_rad=np.asarray(d_d, dtype=np.float64),
            delta_rate_radps=np.asarray(dd_d, dtype=np.float64),
            delta_cmd_rad=np.asarray(dcmd_d, dtype=np.float64),
            fx_cmd_n=np.asarray(fx_d, dtype=np.float64),
            position_jerk_energy=pos_jerk_energy,
            max_nlp_friction_util=max_util,
            max_nlp_abs_ltr=max_ltr,
            max_nlp_abs_ay_mps2=max_ay,
            max_nlp_abs_steer_rate_radps=max_sr,
        )
