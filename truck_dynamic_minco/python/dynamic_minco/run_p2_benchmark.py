"""WP2.4 benchmark runner: quantitative P1 Stage A vs P2 Joint Dynamic MINCO comparison & G2 report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dynamic_minco.independent_verifier import verify_p2_solution_in_cpp  # noqa: E402
from dynamic_minco.joint_dynamic_minco_solver import (  # noqa: E402
    DynamicMincoConstraints,
    DynamicMincoProblem,
    JointDynamicMincoSolver,
)
from dynamic_minco.truck_dynamics_casadi import TruckCasadiParams  # noqa: E402
from identification.c_bridge import CModelBridge, ParameterOverrides  # noqa: E402


def build_problem_from_stage_a(
    bridge: CModelBridge,
    yaml_path: Path,
    *,
    waypoints_xy: list[tuple[float, float]],
    start_speed_mps: float,
    road_speed_limit_mps: float,
    road_mu: float,
    road_y_min_m: float,
    road_y_max_m: float,
    circles_xyr: tuple[tuple[float, float, float], ...] = (),
    num_segments: int = 10,
    free_duration: bool = True,
) -> tuple[dict, DynamicMincoProblem, list[tuple[float, float, float, float]]]:
    y_mid = 0.5 * (road_y_min_m + road_y_max_m)
    half_w = 0.5 * (road_y_max_m - road_y_min_m)
    x_min = min(p[0] for p in waypoints_xy) - 25.0
    x_max = max(p[0] for p in waypoints_xy) + 25.0
    road_xy_lr = [(x_min, y_mid, half_w, half_w), (x_max, y_mid, half_w, half_w)]

    p1 = bridge.run_stage_a_plan(
        yaml_path,
        waypoints_xy=waypoints_xy,
        start_yaw_rad=0.0,
        end_yaw_rad=0.0,
        start_speed_mps=start_speed_mps,
        road_speed_limit_mps=road_speed_limit_mps,
        max_lat_accel_mps2=2.5,
        road_mu=road_mu,
        circles_xyr=circles_xyr,
        road_xy_lr=road_xy_lr,
        allow_provisional_prototype=True,
    )
    if p1["verdict"] != "PASS":
        raise RuntimeError(f"P1 Stage A warm start did not PASS: {p1['verdict']} code={p1['error_code']}")

    tr = p1["trajectory"]
    # Estimate reference Fx from ax * total_mass + rolling resistance
    ca_params = TruckCasadiParams.from_yaml(yaml_path)
    total_mass = ca_params.m1 + ca_params.m2
    ref_fx = total_mass * tr["ax_mps2"] + 0.006 * total_mass * 9.80665

    q0 = np.array([tr["x1_m"][0], tr["y1_m"][0], tr["psi1_rad"][0], tr["psi2_rad"][0]], dtype=np.float64)
    v0 = np.array([start_speed_mps, 0.0, 0.0, 0.0], dtype=np.float64)

    problem = DynamicMincoProblem(
        q0=q0,
        v0=v0,
        delta0_rad=0.0,
        fx0_n=float(ref_fx[0]),
        ref_time_sec=tr["time_sec"],
        ref_x1_m=tr["x1_m"],
        ref_y1_m=tr["y1_m"],
        ref_psi1_rad=tr["psi1_rad"],
        ref_psi2_rad=tr["psi2_rad"],
        ref_vx1_mps=tr["vx1_mps"],
        ref_vy1_mps=tr["vy1_mps"],
        ref_r1_radps=tr["r1_radps"],
        ref_r2_radps=tr["r2_radps"],
        ref_delta_rad=tr["delta_actual_rad"],
        ref_dcmd_rad=tr["delta_cmd_rad"],
        ref_fx_n=ref_fx,
        terminal_x_min_m=float(tr["x1_m"][-1] - 2.0),
        road_y_min_m=road_y_min_m,
        road_y_max_m=road_y_max_m,
        circle_obstacles=circles_xyr,
        road_mu=road_mu,
        num_segments=num_segments,
        free_duration=free_duration,
        constraints=DynamicMincoConstraints(),
    )
    return p1, problem, road_xy_lr


def _compute_p1_position_jerk_energy(p1_traj: dict) -> float:
    t = p1_traj["time_sec"]
    dt = float(np.mean(np.diff(t)))
    vx = np.cos(p1_traj["psi1_rad"]) * p1_traj["vx1_mps"] - np.sin(p1_traj["psi1_rad"]) * p1_traj["vy1_mps"]
    vy = np.sin(p1_traj["psi1_rad"]) * p1_traj["vx1_mps"] + np.cos(p1_traj["psi1_rad"]) * p1_traj["vy1_mps"]
    ax = np.gradient(vx, dt, edge_order=2)
    ay = np.gradient(vy, dt, edge_order=2)
    jx = np.gradient(ax, dt, edge_order=2)
    jy = np.gradient(ay, dt, edge_order=2)
    return float(np.trapz(jx * jx + jy * jy, t))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run P2 Joint Dynamic MINCO benchmark & emit G2 report.")
    parser.add_argument(
        "--yaml",
        type=Path,
        default=REPO_ROOT / "config" / "provisional_heavy_truck_ref.yaml",
    )
    parser.add_argument(
        "--out-report",
        type=Path,
        default=REPO_ROOT / "docs" / "WP2_JOINT_DYNAMIC_MINCO_REPORT.md",
    )
    args = parser.parse_args()

    bridge = CModelBridge()
    ca_params = TruckCasadiParams.from_yaml(args.yaml)
    solver = JointDynamicMincoSolver(ca_params, tire_mode="fiala")

    scenarios = [
        (
            "E1_70kph_lane_change",
            "70 km/h 主干道变道 (+3.5 m)",
            [(0.0, 0.0), (50.0, 1.75), (100.0, 3.5)],
            70.0 / 3.6,
            70.0 / 3.6,
            0.80,
            -2.25,
            5.75,
            (),
        ),
        (
            "E3_60kph_s_curve",
            "60 km/h 连续 S 弯",
            [(0.0, 0.0), (40.0, 2.8), (85.0, -2.8), (125.0, 0.0)],
            60.0 / 3.6,
            60.0 / 3.6,
            0.80,
            -5.2,
            5.2,
            (),
        ),
        (
            "E6_65kph_obstacle_bypass",
            "65 km/h 道路障碍物绕行",
            [(0.0, 0.0), (48.0, 3.5), (96.0, 3.5)],
            65.0 / 3.6,
            65.0 / 3.6,
            0.80,
            -2.25,
            6.25,
            ((40.0, -0.3, 1.0),),
        ),
    ]

    lines = [
        "# P2 Joint Dynamic MINCO 离线稀疏 NLP 与 P1 定量对比报告",
        "",
        "- **治理声明**：本报告基于 `config/provisional_heavy_truck_ref.yaml`（`status: provisional`）在离线 CasADi 3.7 + IPOPT 原型上完成，用于验证 P2 数学框架、独立 C++17 复核与 P1→P2 定量收益，**不构成实车安全或在线实时性认证**。",
        "",
        "## 1. 同场景/同约束下 P1 Stage A vs P2 Joint Dynamic MINCO 定量对比",
        "",
        "| 场景 | 方法 | 独立 C++ 裁决 | 求解耗时 (s) | 最大摩擦利用率 | 最大 \\|LTR\\| | 最大转向速率 (rad/s) | 位置 Jerk 能量 | 障碍/路界最小余量 (m) | C++ 开环位置一致性 (m) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    e1_problem = None
    e1_road = None
    e1_res_n10 = None
    for sc_id, sc_name, wps, v0, vlim, mu, ymin, ymax, obs in scenarios:
        p1, prob, road = build_problem_from_stage_a(
            bridge,
            args.yaml,
            waypoints_xy=wps,
            start_speed_mps=v0,
            road_speed_limit_mps=vlim,
            road_mu=mu,
            road_y_min_m=ymin,
            road_y_max_m=ymax,
            circles_xyr=obs,
            num_segments=10,
        )
        p1_jerk = _compute_p1_position_jerk_energy(p1["trajectory"])
        p1_clr = min(p1["min_obstacle_clearance_m"], p1["min_road_clearance_m"])
        lines.append(
            f"| `{sc_id}` ({sc_name}) | P1 Stage A | {p1['verdict']} (proto) | — | "
            f"{p1['max_tire_friction_utilization']:.3f} | {p1['max_load_transfer_ratio']:.3f} | "
            f"{p1['max_abs_steering_rate_radps']:.3f} | {p1_jerk:.2f} | {p1_clr:.3f} | — |"
        )

        p2 = solver.solve(prob)
        ver = verify_p2_solution_in_cpp(
            bridge, args.yaml, prob, p2, road_xy_lr=road, allow_provisional_prototype_pass=True
        )
        p2_clr = min(
            ver.tractor_obstacle_clearance_m,
            ver.trailer_obstacle_clearance_m,
            ver.tractor_road_clearance_m,
            ver.trailer_road_clearance_m,
        )
        lines.append(
            f"| `{sc_id}` ({sc_name}) | **P2 Joint MINCO** | **{ver.verdict}** (proto) | "
            f"{p2.solve_time_sec:.2f} ({p2.iterations} it) | "
            f"{ver.max_cpp_friction_util:.3f} | {ver.max_cpp_abs_ltr:.3f} | "
            f"{ver.max_cpp_abs_steer_rate_radps:.3f} | **{p2.position_jerk_energy:.2f}** | "
            f"{p2_clr:.3f} | {ver.max_pos_discrepancy_m:.4f} |"
        )
        if sc_id == "E1_70kph_lane_change":
            e1_problem, e1_road, e1_res_n10 = prob, road, p2

    # Mesh refinement N=10 -> N=20 on E1
    assert e1_problem is not None and e1_road is not None and e1_res_n10 is not None
    e1_prob_n20 = DynamicMincoProblem(**{**e1_problem.__dict__, "num_segments": 20})
    e1_res_n20 = solver.solve(e1_prob_n20)
    e1_ver_n20 = verify_p2_solution_in_cpp(
        bridge, args.yaml, e1_prob_n20, e1_res_n20, road_xy_lr=e1_road, allow_provisional_prototype_pass=True
    )

    lines.extend([
        "",
        "## 2. 网格加密收敛性（E1：`N=10` vs `N=20`）",
        "",
        "| 分段数 N | IPOPT 状态 | 求解耗时 (s) | 目标值 J | 最大动力学残差 (m/s²) | C++ 开环位置偏差 (m) | C++ 独立裁决 |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
    ])
    e1_ver_n10 = verify_p2_solution_in_cpp(
        bridge, args.yaml, e1_problem, e1_res_n10, road_xy_lr=e1_road, allow_provisional_prototype_pass=True
    )
    for n_seg, r, v in [(10, e1_res_n10, e1_ver_n10), (20, e1_res_n20, e1_ver_n20)]:
        lines.append(
            f"| {n_seg} | `{r.ipopt_return_status}` | {r.solve_time_sec:.2f} | "
            f"{r.objective_value:.4f} | {r.max_dynamics_accel_residual:.2e} | "
            f"{v.max_pos_discrepancy_m:.4f} | {v.verdict} (proto) |"
        )

    # E7 Parameter perturbation check on E1 nominal controls
    perturbations = [
        ("挂车质量 +10%", ParameterOverrides(trailer_mass_kg=ca_params.m2 * 1.10)),
        ("挂车质量 -10%", ParameterOverrides(trailer_mass_kg=ca_params.m2 * 0.90)),
        (
            "全轴侧偏刚度 -10%",
            ParameterOverrides(
                tractor_front_c_alpha=ca_params.c_alpha_front * 0.90,
                tractor_drive_c_alpha=ca_params.c_alpha_drive * 0.90,
                trailer_axle_c_alpha=ca_params.c_alpha_trailer * 0.90,
            ),
        ),
    ]
    lines.extend([
        "",
        "## 3. E7 参数不确定性扰动复核（E1 标称 P2 控制开环注入扰动 C++ 模型）",
        "",
        "| 扰动工况 | C++ 独立裁决 | 最大位置漂移 (m) | 最大摩擦利用率 | 最大 \\|LTR\\| | 道路最小余量 (m) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ])
    for label, ov in perturbations:
        vp = verify_p2_solution_in_cpp(
            bridge,
            args.yaml,
            e1_problem,
            e1_res_n10,
            road_xy_lr=e1_road,
            overrides=ov,
            allow_provisional_prototype_pass=True,
            max_open_loop_pos_diff_m=2.0,
            max_open_loop_yaw_diff_rad=0.10,
        )
        r_clr = min(vp.tractor_road_clearance_m, vp.trailer_road_clearance_m)
        lines.append(
            f"| {label} | {vp.verdict} (proto) | {vp.max_pos_discrepancy_m:.3f} | "
            f"{vp.max_cpp_friction_util:.3f} | {vp.max_cpp_abs_ltr:.3f} | {r_clr:.3f} |"
        )

    report = "\n".join(lines) + "\n"
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
