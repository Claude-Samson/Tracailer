"""WP2.1 & WP2.2 tests: quintic MINCO basis, CasADi 4-DOF dynamics parity, AD Jacobians, and mesh convergence."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import casadi as ca
import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dynamic_minco.minco_symbolic import (  # noqa: E402
    LOBATTO4_INTERIOR_NODES,
    cubic_hermite_eval,
    eval_quintic_hermite,
    quintic_hermite_coeffs,
    quintic_physical_descending_coeffs,
    quintic_segment_jerk_energy,
)
from dynamic_minco.truck_dynamics_casadi import (  # noqa: E402
    CasadiTruckDynamics,
    TruckCasadiParams,
)
from identification.c_bridge import CModelBridge  # noqa: E402
from reference.planar_4dof_reference import (  # noqa: E402
    ReferenceParams,
    SymPyEulerLagrangeReference,
)

CONFIG_PATH = REPO_ROOT / "config" / "provisional_heavy_truck_ref.yaml"


def test_wp21_quintic_hermite_interpolation_energy_and_cubic_steering():
    rng = np.random.default_rng(2027)
    q0 = rng.uniform(-10.0, 10.0, size=4)
    v0 = rng.uniform(-5.0, 5.0, size=4)
    a0 = rng.uniform(-2.0, 2.0, size=4)
    q1 = rng.uniform(-10.0, 10.0, size=4)
    v1 = rng.uniform(-5.0, 5.0, size=4)
    a1 = rng.uniform(-2.0, 2.0, size=4)
    T = 1.35

    coeffs = quintic_hermite_coeffs(q0, v0, a0, q1, v1, a1, T)
    q_s, v_s, a_s, _ = eval_quintic_hermite(coeffs, T, 0.0)
    q_e, v_e, a_e, _ = eval_quintic_hermite(coeffs, T, 1.0)

    assert np.max(np.abs(q_s - q0)) < 1e-13
    assert np.max(np.abs(v_s - v0)) < 1e-13
    assert np.max(np.abs(a_s - a0)) < 1e-12
    assert np.max(np.abs(q_e - q1)) < 1e-13
    assert np.max(np.abs(v_e - v1)) < 1e-12
    assert np.max(np.abs(a_e - a1)) < 1e-12

    # Exact weighted jerk energy vs 3-point Gauss-Legendre quadrature (exact for deg <= 5)
    weights = np.array([1.0, 1.5, 2.0, 2.5])
    ana_energy = quintic_segment_jerk_energy(coeffs, T, weights)
    gl_x = np.array([-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0)])
    gl_w = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    num_energy = 0.0
    for xk, wk in zip(gl_x, gl_w):
        u = 0.5 * (xk + 1.0)
        _, _, _, j = eval_quintic_hermite(coeffs, T, u)
        num_energy += wk * float(np.dot(j * weights, j))
    num_energy *= 0.5 * T
    assert abs(ana_energy - num_energy) / max(1.0, ana_energy) < 1e-13

    # Descending physical polynomial conversion matches eval_quintic_hermite at arbitrary tau
    desc = quintic_physical_descending_coeffs(coeffs, T)
    tau = 0.63 * T
    p_desc = np.array([np.polyval(desc[d], tau) for d in range(4)])
    p_herm, _, _, _ = eval_quintic_hermite(coeffs, T, 0.63)
    assert np.max(np.abs(p_desc - p_herm)) < 1e-12

    # Cubic Hermite steering endpoint interpolation
    d0, dd0, d1, dd1 = 0.02, 0.15, -0.05, -0.10
    y0, yd0 = cubic_hermite_eval(d0, dd0, d1, dd1, T, 0.0)
    y1, yd1 = cubic_hermite_eval(d0, dd0, d1, dd1, T, 1.0)
    assert abs(y0 - d0) < 1e-14 and abs(yd0 - dd0) < 1e-14
    assert abs(y1 - d1) < 1e-14 and abs(yd1 - dd1) < 1e-14


def test_wp22_casadi_mass_coriolis_and_dynamics_match_reference_and_cpp():
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ca_params = TruckCasadiParams.from_yaml(CONFIG_PATH)
    ca_dyn = CasadiTruckDynamics(ca_params, tire_mode="fiala")
    sym_ref = SymPyEulerLagrangeReference(ReferenceParams.from_yaml_dict(cfg))

    rng = np.random.default_rng(42)
    for _ in range(15):
        q = np.array([
            rng.uniform(-50, 50),
            rng.uniform(-50, 50),
            rng.uniform(-np.pi, np.pi),
            rng.uniform(-np.pi, np.pi),
        ])
        qdot = np.array([
            rng.uniform(10, 22),
            rng.uniform(-2, 2),
            rng.uniform(-0.4, 0.4),
            rng.uniform(-0.4, 0.4),
        ])
        M_ca = np.array(ca_dyn.mass_matrix_fn(q))
        h_ca = np.array(ca_dyn.coriolis_fn(q, qdot)).reshape(4)
        M_sym = sym_ref.mass_matrix(q)
        h_sym = sym_ref.coriolis_vector(q, qdot)
        assert np.max(np.abs(M_ca - M_sym)) / np.max(np.abs(M_sym)) < 1e-14
        assert np.max(np.abs(h_ca - h_sym)) / max(1.0, np.max(np.abs(h_sym))) < 1e-13

    # Verify CasADi dynamics residual vanishes along a real compiled C++17 RK4 trajectory!
    bridge = CModelBridge()
    dt = 0.002
    t = np.arange(0, 1.0 + 1e-9, dt)
    d_cmd = 0.03 * np.sin(2.0 * np.pi * t / 2.0)
    fx_cmd = np.full_like(t, 4500.0)
    mu = np.full_like(t, 0.80)
    q0 = np.array([0.0, 0.0, 0.0, 0.0])
    qdot0 = np.array([19.0, 0.0, 0.0, 0.0])
    sim = bridge.simulate_trip(
        CONFIG_PATH,
        q0=q0,
        qdot0=qdot0,
        delta0_rad=0.0,
        fx0_n=4500.0,
        time_sec=t,
        delta_cmd_rad=d_cmd,
        fx_cmd_n=fx_cmd,
        road_mu=mu,
        tire_mode="fiala",
        max_substep_dt_s=0.001,
    )

    # Reconstruct world q(t), qdot(t), and central-diff qddot(t) at interior samples
    psi1 = sim["psi1_rad"]
    vx1, vy1 = sim["vx1_mps"], sim["vy1_mps"]
    x1d = np.cos(psi1) * vx1 - np.sin(psi1) * vy1
    y1d = np.sin(psi1) * vx1 + np.cos(psi1) * vy1
    q_all = np.column_stack([sim["x1_m"], sim["y1_m"], psi1, sim["psi2_rad"]])
    qdot_all = np.column_stack([x1d, y1d, sim["r1_radps"], sim["r2_radps"]])

    max_accel_equiv_err = 0.0
    for k in range(20, len(t) - 20, 25):
        qddot_num = (qdot_all[k + 1] - qdot_all[k - 1]) / (2.0 * dt)
        res = np.array(
            ca_dyn.dynamics_residual_fn(
                q_all[k], qdot_all[k], qddot_num, sim["delta_actual_rad"][k], 4500.0, 0.80
            )
        ).reshape(4)
        M_k = np.array(ca_dyn.mass_matrix_fn(q_all[k]))
        accel_err = np.linalg.norm(np.linalg.solve(M_k, res))
        max_accel_equiv_err = max(max_accel_equiv_err, float(accel_err))

    assert max_accel_equiv_err < 1e-4


def test_wp22_casadi_ad_jacobian_and_energy_gradient_match_finite_differences():
    ca_params = TruckCasadiParams.from_yaml(CONFIG_PATH)
    ca_dyn = CasadiTruckDynamics(ca_params, tire_mode="fiala")

    # Pack all 33 decision variables for one full segment into vector z
    z = ca.MX.sym("z", 33)
    q0 = z[0:4]
    v0 = z[4:8]
    a0 = z[8:12]
    q1 = z[12:16]
    v1 = z[16:20]
    a1 = z[20:24]
    delta0, ddelta0 = z[24], z[25]
    delta1, ddelta1 = z[26], z[27]
    dcmd0, dcmd_mid, dcmd1 = z[28], z[29], z[30]
    fx0, fx1 = z[31], z[32]
    T = ca.MX(0.5)

    dyn_res, steer_res = ca_dyn.segment_collocation_residuals(
        q0, v0, a0, q1, v1, a1,
        delta0, ddelta0, delta1, ddelta1,
        dcmd0, dcmd_mid, dcmd1,
        fx0, fx1, T, 0.80,
    )
    g = ca.vertcat(*dyn_res, *steer_res)  # 14 scalar residual equations
    coeffs = quintic_hermite_coeffs(q0, v0, a0, q1, v1, a1, T)
    energy = quintic_segment_jerk_energy(coeffs, T, np.array([1.0, 1.5, 2.0, 2.5]))

    g_fn = ca.Function("g_fn", [z], [g])
    J_fn = ca.Function("J_fn", [z], [ca.jacobian(g, z)])
    e_fn = ca.Function("e_fn", [z], [energy])
    grad_e_fn = ca.Function("grad_e_fn", [z], [ca.gradient(energy, z)])

    # Realistic 70 km/h turning state (smooth interior of Fiala & drive/brake regimes)
    z0 = np.array([
        0.0, 0.0, 0.02, 0.01,          # q0
        19.0, -0.3, 0.08, 0.05,        # v0
        0.4, 1.2, 0.05, 0.04,          # a0
        9.5, 0.35, 0.06, 0.04,         # q1
        19.2, -0.4, 0.09, 0.07,        # v1
        0.3, 1.4, -0.02, 0.03,         # a1
        0.025, 0.05, 0.032, 0.01,      # delta0, dd0, delta1, dd1
        0.031, 0.034, 0.033,           # dcmd0, dcmd_mid, dcmd1
        12000.0, 15000.0,              # fx0, fx1 (traction)
    ], dtype=np.float64)

    J_ad = np.array(J_fn(z0))
    grad_e_ad = np.array(grad_e_fn(z0)).reshape(-1)

    J_fd = np.zeros_like(J_ad)
    grad_e_fd = np.zeros_like(grad_e_ad)
    for j in range(z0.size):
        eps = 1e-6 * max(1.0, abs(z0[j]))
        zp = z0.copy()
        zm = z0.copy()
        zp[j] += eps
        zm[j] -= eps
        J_fd[:, j] = (np.array(g_fn(zp)).reshape(-1) - np.array(g_fn(zm)).reshape(-1)) / (2.0 * eps)
        grad_e_fd[j] = (float(e_fn(zp)) - float(e_fn(zm))) / (2.0 * eps)

    # Compare every entry with row-scale normalization (dynamics rows are O(1e5-1e6) N*m,
    # so float64 FD noise on near-zero translationally-invariant entries is O(1e-2) absolute
    # while row-normalized error is ~4e-9).
    row_scale = np.maximum(1.0, np.max(np.abs(J_fd), axis=1, keepdims=True))
    rel_jac = np.abs(J_ad - J_fd) / row_scale
    assert np.max(rel_jac) < 1e-7
    rel_grad = np.abs(grad_e_ad - grad_e_fd) / np.maximum(1.0, np.max(np.abs(grad_e_fd)))
    assert np.max(rel_grad) < 1e-7


def test_wp22_lobatto4_collocation_residual_converges_under_mesh_refinement():
    """Along a real C++ RK4 trajectory, 4-point Gauss-Lobatto residual decays rapidly as N doubles."""
    ca_params = TruckCasadiParams.from_yaml(CONFIG_PATH)
    ca_dyn = CasadiTruckDynamics(ca_params, tire_mode="fiala")
    bridge = CModelBridge()

    T_total = 2.0
    dt = 0.0025
    n_pts = int(round(T_total / dt)) + 1
    t = np.linspace(0.0, T_total, n_pts)
    d_cmd = 0.035 * np.sin(2.0 * np.pi * t / 2.0)
    # Linear longitudinal force ramp matches the linear fx interpolation in segment_collocation_residuals,
    # isolating the true 4-point Gauss-Lobatto quintic collocation truncation error.
    fx_cmd = 6000.0 + 2000.0 * t
    mu = np.full_like(t, 0.80)

    sim = bridge.simulate_trip(
        CONFIG_PATH,
        q0=np.array([0.0, 0.0, 0.0, 0.0]),
        qdot0=np.array([19.44, 0.0, 0.0, 0.0]),
        delta0_rad=0.0,
        fx0_n=float(fx_cmd[0]),
        time_sec=t,
        delta_cmd_rad=d_cmd,
        fx_cmd_n=fx_cmd,
        road_mu=mu,
        tire_mode="fiala",
        max_substep_dt_s=0.00125,
    )

    psi1 = sim["psi1_rad"]
    x1d = np.cos(psi1) * sim["vx1_mps"] - np.sin(psi1) * sim["vy1_mps"]
    y1d = np.sin(psi1) * sim["vx1_mps"] + np.cos(psi1) * sim["vy1_mps"]
    q_all = np.column_stack([sim["x1_m"], sim["y1_m"], psi1, sim["psi2_rad"]])
    qdot_all = np.column_stack([x1d, y1d, sim["r1_radps"], sim["r2_radps"]])
    delta_all = sim["delta_actual_rad"]
    ddelta_all = (d_cmd - delta_all) / ca_params.tau_delta

    def exact_qddot_at(k: int) -> np.ndarray:
        """Compute exact junction qddot solving M(q)*qddot + h = Q(q,qdot,qddot,delta,fx)."""
        qk, qdk = q_all[k], qdot_all[k]
        M_k = np.array(ca_dyn.mass_matrix_fn(qk))
        h_k = np.array(ca_dyn.coriolis_fn(qk, qdk)).reshape(4)
        qdd = np.zeros(4, dtype=np.float64)
        for _ in range(5):
            Q_k = np.array(
                ca_dyn.generalized_force_fn(qk, qdk, qdd, delta_all[k], fx_cmd[k], 0.80)
            ).reshape(4)
            qdd = np.linalg.solve(M_k, Q_k - h_k)
        return qdd

    def max_interior_accel_residual(num_segments: int) -> float:
        stride = (n_pts - 1) // num_segments
        T_seg = T_total / num_segments
        worst = 0.0
        for i in range(num_segments):
            k0 = i * stride
            k1 = (i + 1) * stride
            coeffs = quintic_hermite_coeffs(
                q_all[k0], qdot_all[k0], exact_qddot_at(k0),
                q_all[k1], qdot_all[k1], exact_qddot_at(k1), T_seg
            )
            for u in LOBATTO4_INTERIOR_NODES:
                qu, vu, au, _ = eval_quintic_hermite(coeffs, T_seg, u)
                du, _ = cubic_hermite_eval(
                    delta_all[k0], ddelta_all[k0], delta_all[k1], ddelta_all[k1], T_seg, u
                )
                fxu = (1.0 - u) * fx_cmd[k0] + u * fx_cmd[k1]
                res = np.array(
                    ca_dyn.dynamics_residual_fn(qu, vu, au, du, fxu, 0.80)
                ).reshape(4)
                M_u = np.array(ca_dyn.mass_matrix_fn(qu))
                worst = max(worst, float(np.linalg.norm(np.linalg.solve(M_u, res))))
        return worst

    err_4 = max_interior_accel_residual(4)
    err_8 = max_interior_accel_residual(8)
    err_16 = max_interior_accel_residual(16)
    err_32 = max_interior_accel_residual(32)

    # Super-quadratic decay (actual ~7.95x, ~5.60x) down to the ~2e-4 ZOH sampling floor
    # of the dt=0.0025s C++ reference trajectory.
    assert err_4 > err_8 * 6.0
    assert err_8 > err_16 * 4.5
    assert err_16 < 1e-3
    assert err_32 < 3e-4
