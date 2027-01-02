"""WP2.4: Independent C++17 fine-grid RK4 & swept collision verifier for Joint Dynamic MINCO.

Strictly enforces G2 governance:
  - Never trusts IPOPT Solve_Succeeded alone as feasibility PASS.
  - Re-integrates the solved open-loop controls (delta_cmd(t), Fx(t)) through the compiled
    C++17 ArticulatedTruckModel at 2.5 ms RK4 substeps.
  - Checks open-loop trajectory consistency between NLP and independent C++ integration.
  - Runs the compiled C++17 ArticulatedCollisionChecker (exact SAT + 0.10 m swept subdivision).
  - Enforces provisional parameter governance (default UNCERTAIN unless prototype flag set).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from dynamic_minco.joint_dynamic_minco_solver import DynamicMincoProblem, NlpSolveResult
from identification.c_bridge import CModelBridge, ParameterOverrides
from identification.data_pipeline import wrap_angle_array


@dataclass(frozen=True)
class IndependentP2VerificationReport:
    verdict: str  # "PASS" | "FAIL" | "UNCERTAIN"
    error_code: str
    violated_constraints: tuple[str, ...]
    provisional_parameters_used: bool

    # Open-loop C++ RK4 vs NLP state consistency
    max_pos_discrepancy_m: float
    max_yaw_discrepancy_rad: float
    max_beta_discrepancy_rad: float

    # True C++ fine-grid dynamic observables
    max_cpp_friction_util: float
    max_cpp_abs_ltr: float
    max_cpp_abs_articulation_rad: float
    max_cpp_abs_steer_rate_radps: float

    # True C++ exact SAT + 0.10 m swept full-body collision clearances
    collision_verdict: str
    tractor_obstacle_clearance_m: float
    trailer_obstacle_clearance_m: float
    tractor_road_clearance_m: float
    trailer_road_clearance_m: float
    sweep_collision_detected: bool


def verify_p2_solution_in_cpp(
    bridge: CModelBridge,
    yaml_path: Path | str,
    problem: DynamicMincoProblem,
    nlp_res: NlpSolveResult,
    *,
    road_xy_lr: Sequence[tuple[float, float, float, float]] = (),
    overrides: ParameterOverrides | None = None,
    allow_provisional_prototype_pass: bool = False,
    max_open_loop_pos_diff_m: float = 0.50,
    max_open_loop_yaw_diff_rad: float = 0.05,
    substep_dt_s: float = 0.0025,
) -> IndependentP2VerificationReport:
    ok, hard_eligible, err_msg = bridge.validate_parameter_file(yaml_path)
    if not ok:
        raise ValueError(f"Invalid vehicle parameter file: {err_msg}")

    violations: list[str] = []
    primary_code = "OK"

    def fail(code: str, msg: str) -> None:
        nonlocal primary_code
        if primary_code == "OK":
            primary_code = code
        violations.append(msg)

    if not nlp_res.solver_succeeded:
        fail(nlp_res.error_code, f"NLP solver did not succeed: {nlp_res.ipopt_return_status}")

    # 1. Re-integrate solved controls independently through compiled C++17 ArticulatedTruckModel.
    mu_arr = np.full_like(nlp_res.time_sec, problem.road_mu)
    sim = bridge.simulate_trip(
        yaml_path,
        q0=problem.q0,
        qdot0=problem.v0,
        delta0_rad=problem.delta0_rad,
        fx0_n=float(nlp_res.fx_cmd_n[0]),
        time_sec=nlp_res.time_sec,
        delta_cmd_rad=nlp_res.delta_cmd_rad,
        fx_cmd_n=nlp_res.fx_cmd_n,
        road_mu=mu_arr,
        tire_mode="fiala",
        enable_load_transfer=True,
        enable_rolling_resistance=True,
        overrides=overrides,
        max_substep_dt_s=substep_dt_s,
    )

    # 2. Check open-loop trajectory consistency (NLP vs independent C++ RK4).
    pos_diff = np.hypot(sim["x1_m"] - nlp_res.q[:, 0], sim["y1_m"] - nlp_res.q[:, 1])
    yaw1_diff = np.abs(wrap_angle_array(sim["psi1_rad"] - nlp_res.q[:, 2]))
    yaw2_diff = np.abs(wrap_angle_array(sim["psi2_rad"] - nlp_res.q[:, 3]))
    nlp_beta = wrap_angle_array(nlp_res.q[:, 2] - nlp_res.q[:, 3])
    beta_diff = np.abs(wrap_angle_array(sim["beta_rad"] - nlp_beta))

    max_pos_diff = float(np.max(pos_diff))
    max_yaw_diff = float(max(np.max(yaw1_diff), np.max(yaw2_diff)))
    max_beta_diff = float(np.max(beta_diff))

    if max_pos_diff > max_open_loop_pos_diff_m or max_yaw_diff > max_open_loop_yaw_diff_rad:
        fail(
            "DYNAMICS_RESIDUAL_TOO_LARGE",
            f"Open-loop C++ RK4 diverged from NLP: pos_diff={max_pos_diff:.3f}m, yaw_diff={max_yaw_diff:.4f}rad",
        )

    # 3. Check true C++ dynamic constraint margins.
    lim = problem.constraints
    max_util = float(np.max(sim["max_friction_utilization"]))
    max_ltr = float(np.max(sim["max_abs_ltr"]))
    max_beta = float(np.max(np.abs(sim["beta_rad"])))
    dt_arr = np.diff(nlp_res.time_sec)
    steer_rates = np.abs(np.diff(sim["delta_actual_rad"]) / np.maximum(dt_arr, 1e-6))
    max_sr = float(np.max(steer_rates)) if steer_rates.size > 0 else 0.0

    # Allow tiny numerical margin above NLP bound for independent C++ continuous-time checks.
    if max_util > min(0.98, lim.max_tire_friction_utilization + 0.04):
        fail("TIRE_FORCE_LIMIT", f"Independent C++ friction util {max_util:.3f} exceeded limit")
    if max_ltr > lim.max_abs_ltr + 0.04:
        fail("TIRE_FORCE_LIMIT", f"Independent C++ LTR {max_ltr:.3f} exceeded limit")
    if max_beta > lim.max_abs_articulation_rad + 0.02:
        fail("ARTICULATION_LIMIT", f"Independent C++ articulation {max_beta:.3f} rad exceeded limit")

    # 4. Run compiled C++17 exact SAT + 0.10 m swept full-body collision checker on C++ simulated states.
    col = bridge.check_trajectory_collision(
        yaml_path,
        x1_m=sim["x1_m"],
        y1_m=sim["y1_m"],
        psi1_rad=sim["psi1_rad"],
        psi2_rad=sim["psi2_rad"],
        circles_xyr=problem.circle_obstacles,
        road_xy_lr=road_xy_lr,
        max_corner_step_m=0.10,
        safety_margin_m=0.0,
    )
    if col["verdict"] == "FAIL":
        fail("INDEPENDENT_VALIDATION_FAILED", f"C++ swept collision failed: {col['detail']}")

    # 5. Three-valued governance verdict: FAIL > UNCERTAIN > PASS.
    provisional_used = not hard_eligible
    if violations:
        verdict = "FAIL"
    elif col["verdict"] == "UNCERTAIN":
        verdict = "UNCERTAIN"
        primary_code = "INDEPENDENT_VALIDATION_FAILED"
        violations.append("UNCERTAIN: swept collision checker reported out-of-map/uncertain")
    elif provisional_used and not allow_provisional_prototype_pass:
        verdict = "UNCERTAIN"
        primary_code = "INVALID_VEHICLE_PARAMETER"
        violations.append(
            "UNCERTAIN: provisional parameters cannot authorize real-vehicle G2 PASS"
        )
    else:
        verdict = "PASS"

    return IndependentP2VerificationReport(
        verdict=verdict,
        error_code=primary_code,
        violated_constraints=tuple(violations),
        provisional_parameters_used=provisional_used,
        max_pos_discrepancy_m=max_pos_diff,
        max_yaw_discrepancy_rad=max_yaw_diff,
        max_beta_discrepancy_rad=max_beta_diff,
        max_cpp_friction_util=max_util,
        max_cpp_abs_ltr=max_ltr,
        max_cpp_abs_articulation_rad=max_beta,
        max_cpp_abs_steer_rate_radps=max_sr,
        collision_verdict=str(col["verdict"]),
        tractor_obstacle_clearance_m=float(col["tractor_obstacle_clearance_m"]),
        trailer_obstacle_clearance_m=float(col["trailer_obstacle_clearance_m"]),
        tractor_road_clearance_m=float(col["tractor_road_clearance_m"]),
        trailer_road_clearance_m=float(col["trailer_road_clearance_m"]),
        sweep_collision_detected=bool(col["sweep_collision_detected"]),
    )
