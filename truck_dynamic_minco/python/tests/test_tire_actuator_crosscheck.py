"""Independent Python reference cross-check for WP0.4 closed-loop ArticulatedTruckModel."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from reference.planar_4dof_reference import (  # noqa: E402
    NewtonEulerTwoBodyReference,
    PointForceSpec,
    ReferenceParams,
)

CONFIG_PATH = REPO_ROOT / "config" / "provisional_heavy_truck_ref.yaml"
G_STD = 9.80665


def _find_cli() -> Path:
    env_bin = os.environ.get("TRUCK_SIM_CLI")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    default_bin = REPO_ROOT / "build" / "truck_sim_cli"
    if default_bin.is_file():
        return default_bin
    raise FileNotFoundError("truck_sim_cli not found")


def _rot2d(psi: float) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _eval_tire(mode: str, alpha: float, fx_cmd: float, fz: float, mu: float, c_alpha: float) -> tuple[float, float]:
    fz = max(0.0, fz)
    f_max = mu * fz
    if fz <= 1e-6 or f_max <= 1e-6:
        return 0.0, 0.0
    if mode == "linear":
        return fx_cmd, c_alpha * alpha
    # Fiala brush model
    fx = float(np.clip(fx_cmd, -f_max, f_max))
    fy_max = math.sqrt(max(0.0, f_max * f_max - fx * fx))
    if fy_max <= 1e-6:
        return fx, 0.0
    a_c = float(np.clip(alpha, -(0.5 * math.pi - 1e-3), 0.5 * math.pi - 1e-3))
    z = math.tan(a_c)
    z_sl = 3.0 * fy_max / c_alpha
    if abs(z) < z_sl:
        r = c_alpha * abs(z) / (3.0 * fy_max)
        fy = c_alpha * z * (1.0 - r + (r * r) / 3.0)
    else:
        fy = math.copysign(fy_max, z)
    return fx, fy


def _python_closed_loop_sim(
    cfg: dict, mode: str, vx0: float, delta_cmd: float, fx_cmd: float, mu: float, dt: float, steps: int
) -> tuple[np.ndarray, np.ndarray, float, float]:
    params = ReferenceParams.from_yaml_dict(cfg)
    ne = NewtonEulerTwoBodyReference(params)
    g = cfg["geometry"]
    m = cfg["mass_properties"]
    t_cfg = cfg["tires"]
    s_cfg = cfg["actuators"]["steering"]
    l_cfg = cfg["actuators"]["longitudinal"]

    v_eps = float(t_cfg["low_speed_vx_eps_mps"])
    L1 = float(g["tractor_wheelbase_m"])
    L2 = params.l_t - params.x_trailer_axle
    gamma_f = (-params.l_h - params.x_drive) / L1
    gamma_r = 1.0 - gamma_f

    fz0_f = float(g["tractor_front_axle"]["static_normal_load_n"])
    fz0_d = float(g["tractor_drive_axle_group"]["static_normal_load_n"])
    fz0_t = float(g["trailer_axle_group"]["static_normal_load_n"])

    def step_fx(curr_fx: float, cmd_fx: float, h: float) -> float:
        clamped = float(np.clip(cmd_fx, -l_cfg["max_total_brake_force_n"], l_cfg["max_total_drive_force_n"]))
        max_df = float(l_cfg["max_force_rate_nps"]) * h
        return float(
            np.clip(
                curr_fx + np.clip(clamped - curr_fx, -max_df, max_df),
                -l_cfg["max_total_brake_force_n"],
                l_cfg["max_total_drive_force_n"],
            )
        )

    def eval_derivs(q: np.ndarray, qdot: np.ndarray, delta: float, fx_actual: float):
        psi1, psi2 = float(q[2]), float(q[3])
        psi1d, psi2d = float(qdot[2]), float(qdot[3])

        # Steering derivative
        cmd_lim = min(float(s_cfg["max_steer_command_rad"]), float(s_cfg["max_steer_angle_rad"]))
        cmd_c = float(np.clip(delta_cmd, -cmd_lim, cmd_lim))
        d_rate = float(np.clip((cmd_c - delta) / float(s_cfg["time_constant_s"]),
                               -float(s_cfg["max_steer_rate_radps"]), float(s_cfg["max_steer_rate_radps"])))
        if (delta >= float(s_cfg["max_steer_angle_rad"]) and d_rate > 0.0) or (
            delta <= -float(s_cfg["max_steer_angle_rad"]) and d_rate < 0.0
        ):
            d_rate = 0.0

        # Longitudinal axle allocation
        if fx_actual >= 0.0:
            fx_f_a, fx_d_a, fx_t_a = 0.0, min(fx_actual, float(t_cfg["tractor_drive_group"]["max_drive_force_n"])), 0.0
        else:
            bmag = -fx_actual
            fx_f_a = -min(bmag * float(l_cfg["brake_dist_tractor_front"]), float(t_cfg["tractor_front"]["max_brake_force_n"]))
            fx_d_a = -min(bmag * float(l_cfg["brake_dist_tractor_drive"]), float(t_cfg["tractor_drive_group"]["max_brake_force_n"]))
            fx_t_a = -min(bmag * float(l_cfg["brake_dist_trailer_axle"]), float(t_cfg["trailer_axle_group"]["max_brake_force_n"]))

        # Contact velocities from direct rigid-body kinematics
        v1 = qdot[:2]
        e1p = np.array([-math.sin(psi1), math.cos(psi1)])
        e2p = np.array([-math.sin(psi2), math.cos(psi2)])
        v2 = v1 - params.l_h * e1p * psi1d - params.l_t * e2p * psi2d

        v_f_w = _rot2d(psi1 + delta).T @ (v1 + params.x_front * e1p * psi1d)
        v_d_w = _rot2d(psi1).T @ (v1 + params.x_drive * e1p * psi1d)
        v_t_w = _rot2d(psi2).T @ (v2 + params.x_trailer_axle * e2p * psi2d)

        alpha_f = -math.atan2(v_f_w[1], max(abs(v_f_w[0]), v_eps))
        alpha_d = -math.atan2(v_d_w[1], max(abs(v_d_w[0]), v_eps))
        alpha_t = -math.atan2(v_t_w[1], max(abs(v_t_w[0]), v_eps))

        ax1 = ay1 = ax2 = ay2 = 0.0
        prev_fz = (fz0_f, fz0_d, fz0_t)
        qddot = np.zeros(4)
        for it in range(6):
            dfz1 = params.m1 * ax1 * float(m["tractor_cg_height_m"]) / L1
            dfz2 = params.m2 * ax2 * float(m["trailer_cg_height_m"]) / L2
            fz_f = max(0.0, fz0_f - dfz1 - gamma_f * dfz2)
            fz_d = max(0.0, fz0_d + dfz1 - gamma_r * dfz2)
            fz_t = max(0.0, fz0_t + dfz2)

            rr_f = -float(t_cfg["tractor_front"]["rolling_resistance_coeff"]) * fz_f * math.tanh(v_f_w[0] / v_eps)
            rr_d = -float(t_cfg["tractor_drive_group"]["rolling_resistance_coeff"]) * fz_d * math.tanh(v_d_w[0] / v_eps)
            rr_t = -float(t_cfg["trailer_axle_group"]["rolling_resistance_coeff"]) * fz_t * math.tanh(v_t_w[0] / v_eps)

            fxf, fyf = _eval_tire(mode, alpha_f, fx_f_a + rr_f, fz_f, mu, float(t_cfg["tractor_front"]["cornering_stiffness_n_per_rad"]))
            fxd, fyd = _eval_tire(mode, alpha_d, fx_d_a + rr_d, fz_d, mu, float(t_cfg["tractor_drive_group"]["cornering_stiffness_n_per_rad"]))
            fxt, fyt = _eval_tire(mode, alpha_t, fx_t_a + rr_t, fz_t, mu, float(t_cfg["trailer_axle_group"]["cornering_stiffness_n_per_rad"]))

            specs = [
                PointForceSpec("tractor", np.array([params.x_front, params.y_front]), _rot2d(psi1 + delta) @ np.array([fxf, fyf])),
                PointForceSpec("tractor", np.array([params.x_drive, params.y_drive]), _rot2d(psi1) @ np.array([fxd, fyd])),
                PointForceSpec("trailer", np.array([params.x_trailer_axle, params.y_trailer_axle]), _rot2d(psi2) @ np.array([fxt, fyt])),
            ]
            qddot, _, a2_w = ne.solve(q, qdot, specs)
            a1_b = _rot2d(psi1).T @ qddot[:2]
            a2_b = _rot2d(psi2).T @ a2_w
            ax1, ay1, ax2, ay2 = float(a1_b[0]), float(a1_b[1]), float(a2_b[0]), float(a2_b[1])
            if it > 0 and max(abs(fz_f - prev_fz[0]), abs(fz_d - prev_fz[1]), abs(fz_t - prev_fz[2])) < 1e-6:
                break
            prev_fz = (fz_f, fz_d, fz_t)

        return qddot, d_rate

    q = np.zeros(4, dtype=np.float64)
    qdot = np.array([vx0, 0.0, 0.0, 0.0], dtype=np.float64)
    delta = 0.0
    fx_act = 0.0
    d_max = float(s_cfg["max_steer_angle_rad"])

    for _ in range(steps):
        fx_mid = step_fx(fx_act, fx_cmd, 0.5 * dt)
        fx_end = step_fx(fx_act, fx_cmd, dt)

        a1, r1 = eval_derivs(q, qdot, delta, fx_act)
        q2 = q + 0.5 * dt * qdot
        v2 = qdot + 0.5 * dt * a1
        d2 = float(np.clip(delta + 0.5 * dt * r1, -d_max, d_max))
        a2, r2 = eval_derivs(q2, v2, d2, fx_mid)

        q3 = q + 0.5 * dt * v2
        v3 = qdot + 0.5 * dt * a2
        d3 = float(np.clip(delta + 0.5 * dt * r2, -d_max, d_max))
        a3, r3 = eval_derivs(q3, v3, d3, fx_mid)

        q4 = q + dt * v3
        v4 = qdot + dt * a3
        d4 = float(np.clip(delta + dt * r3, -d_max, d_max))
        a4, r4 = eval_derivs(q4, v4, d4, fx_end)

        q = q + (dt / 6.0) * (qdot + 2.0 * v2 + 2.0 * v3 + v4)
        qdot = qdot + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        delta = float(np.clip(delta + (dt / 6.0) * (r1 + 2.0 * r2 + 2.0 * r3 + r4), -d_max, d_max))
        fx_act = fx_end

    return q, qdot, delta, fx_act


@pytest.mark.parametrize(
    "mode,vx0,delta_cmd,fx_cmd,mu",
    [
        ("linear", 70.0 / 3.6, 0.03, 5000.0, 0.80),
        ("fiala", 70.0 / 3.6, 0.03, 5000.0, 0.80),
        ("fiala", 70.0 / 3.6, 0.10, -80000.0, 0.35),
    ],
)
def test_cpp_closed_loop_plant_matches_python_newton_euler_reference(
    mode: str, vx0: float, delta_cmd: float, fx_cmd: float, mu: float
):
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dt = 0.005
    steps = 300  # 1.5 s simulation
    cli = _find_cli()
    out = subprocess.check_output(
        [
            str(cli),
            str(CONFIG_PATH),
            mode,
            f"{vx0:.17g}",
            f"{delta_cmd:.17g}",
            f"{fx_cmd:.17g}",
            f"{mu:.17g}",
            f"{dt:.17g}",
            str(steps),
        ],
        text=True,
    )
    cpp: dict[str, np.ndarray | float] = {}
    for line in out.strip().splitlines():
        parts = line.split()
        vals = np.array([float(x) for x in parts[1:]], dtype=np.float64)
        cpp[parts[0]] = vals if len(vals) > 1 else float(vals[0])

    q_ref, qdot_ref, delta_ref, fx_ref = _python_closed_loop_sim(
        cfg, mode, vx0, delta_cmd, fx_cmd, mu, dt, steps
    )

    assert np.max(np.abs(cpp["q"] - q_ref)) < 1e-9
    assert np.max(np.abs(cpp["qdot"] - qdot_ref)) < 1e-9
    assert abs(cpp["delta"] - delta_ref) < 1e-12
    assert abs(cpp["fx_actual"] - fx_ref) < 1e-9
