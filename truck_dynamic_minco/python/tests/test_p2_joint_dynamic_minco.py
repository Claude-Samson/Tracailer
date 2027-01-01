"""WP2.3 & WP2.4 tests: Joint Dynamic MINCO sparse NLP solver, C++ C-ABI bridge, and G2 verifier."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dynamic_minco.independent_verifier import verify_p2_solution_in_cpp
from dynamic_minco.joint_dynamic_minco_solver import (
    DynamicMincoProblem,
    JointDynamicMincoSolver,
)
from dynamic_minco.run_p2_benchmark import (
    _compute_p1_position_jerk_energy,
    build_problem_from_stage_a,
)
from dynamic_minco.truck_dynamics_casadi import TruckCasadiParams
from identification.c_bridge import CModelBridge, ParameterOverrides

PROVISIONAL_YAML = REPO_ROOT / "config" / "provisional_heavy_truck_ref.yaml"


@pytest.fixture(scope="module")
def bridge() -> CModelBridge:
    return CModelBridge()


@pytest.fixture(scope="module")
def casadi_params() -> TruckCasadiParams:
    return TruckCasadiParams.from_yaml(PROVISIONAL_YAML)


@pytest.fixture(scope="module")
def p2_solver(casadi_params: TruckCasadiParams) -> JointDynamicMincoSolver:
    return JointDynamicMincoSolver(casadi_params, tire_mode="fiala")


def test_c_api_stage_a_and_collision_bridge(bridge: CModelBridge) -> None:
    """Verify new C++ C-ABI endpoints: tdm_run_stage_a_plan & tdm_check_trajectory_collision."""
    road = [(-25.0, 1.75, 4.0, 4.0), (125.0, 1.75, 4.0, 4.0)]

    # Strict governance default: provisional params must return UNCERTAIN (never PASS).
    strict_res = bridge.run_stage_a_plan(
        PROVISIONAL_YAML,
        waypoints_xy=[(0.0, 0.0), (50.0, 1.75), (100.0, 3.5)],
        start_yaw_rad=0.0,
        end_yaw_rad=0.0,
        start_speed_mps=70.0 / 3.6,
        road_speed_limit_mps=70.0 / 3.6,
        max_lat_accel_mps2=2.5,
        road_mu=0.80,
        road_xy_lr=road,
        allow_provisional_prototype=False,
    )
    assert strict_res["verdict"] == "UNCERTAIN"

    # Explicit prototype opt-in should PASS on dry E1 lane change.
    proto_res = bridge.run_stage_a_plan(
        PROVISIONAL_YAML,
        waypoints_xy=[(0.0, 0.0), (50.0, 1.75), (100.0, 3.5)],
        start_yaw_rad=0.0,
        end_yaw_rad=0.0,
        start_speed_mps=70.0 / 3.6,
        road_speed_limit_mps=70.0 / 3.6,
        max_lat_accel_mps2=2.5,
        road_mu=0.80,
        road_xy_lr=road,
        allow_provisional_prototype=True,
    )
    assert proto_res["verdict"] == "PASS"
    tr = proto_res["trajectory"]
    assert len(tr["time_sec"]) > 50

    col = bridge.check_trajectory_collision(
        PROVISIONAL_YAML,
        x1_m=tr["x1_m"],
        y1_m=tr["y1_m"],
        psi1_rad=tr["psi1_rad"],
        psi2_rad=tr["psi2_rad"],
        circles_xyr=(),
        road_xy_lr=road,
        max_corner_step_m=0.10,
    )
    assert col["verdict"] == "PASS"
    assert not col["sweep_collision_detected"]
    assert col["tractor_road_clearance_m"] > 0.0
    assert col["trailer_road_clearance_m"] > 0.0


def test_p2_e1_70kph_lane_change_and_governance(
    bridge: CModelBridge, p2_solver: JointDynamicMincoSolver
) -> None:
    """Solve E1 with P1 warm start; verify C++ RK4 parity, smoothness, and strict governance."""
    p1, prob, road = build_problem_from_stage_a(
        bridge,
        PROVISIONAL_YAML,
        waypoints_xy=[(0.0, 0.0), (50.0, 1.75), (100.0, 3.5)],
        start_speed_mps=70.0 / 3.6,
        road_speed_limit_mps=70.0 / 3.6,
        road_mu=0.80,
        road_y_min_m=-2.25,
        road_y_max_m=5.75,
        num_segments=10,
    )
    p2 = p2_solver.solve(prob)
    assert p2.solver_succeeded, f"IPOPT failed: {p2.ipopt_return_status}"
    assert p2.error_code == "OK"
    assert p2.max_dynamics_accel_residual < 1e-3
    assert p2.quintic_desc_coeffs.shape == (10, 4, 6)

    # Independent C++17 verification under prototype opt-in must PASS with tight open-loop parity.
    ver_proto = verify_p2_solution_in_cpp(
        bridge,
        PROVISIONAL_YAML,
        prob,
        p2,
        road_xy_lr=road,
        allow_provisional_prototype_pass=True,
    )
    assert ver_proto.verdict == "PASS", f"Independent C++ verification failed: {ver_proto.violated_constraints}"
    assert ver_proto.max_pos_discrepancy_m < 0.50
    assert ver_proto.max_yaw_discrepancy_rad < 0.05
    assert ver_proto.max_cpp_friction_util <= 0.92
    assert ver_proto.max_cpp_abs_ltr <= 0.84
    assert ver_proto.tractor_road_clearance_m > 0.0
    assert ver_proto.trailer_road_clearance_m > 0.0

    # Governance gate: default (allow_provisional_prototype_pass=False) MUST return UNCERTAIN
    # even though IPOPT succeeded and C++ physics/collision passed!
    ver_strict = verify_p2_solution_in_cpp(
        bridge,
        PROVISIONAL_YAML,
        prob,
        p2,
        road_xy_lr=road,
        allow_provisional_prototype_pass=False,
    )
    assert ver_strict.provisional_parameters_used is True
    assert ver_strict.verdict == "UNCERTAIN"
    assert ver_strict.error_code == "INVALID_VEHICLE_PARAMETER"

    # P2 joint optimization should achieve lower or comparable position jerk energy than P1 Stage A.
    p1_jerk = _compute_p1_position_jerk_energy(p1["trajectory"])
    assert p2.position_jerk_energy < p1_jerk


def test_p2_e6_obstacle_avoidance_cpp_swept_clearance(
    bridge: CModelBridge, p2_solver: JointDynamicMincoSolver
) -> None:
    """Solve E6 obstacle bypass; verify full-body tractor + trailer C++ SAT/swept clearance."""
    _, prob, road = build_problem_from_stage_a(
        bridge,
        PROVISIONAL_YAML,
        waypoints_xy=[(0.0, 0.0), (48.0, 3.5), (96.0, 3.5)],
        start_speed_mps=65.0 / 3.6,
        road_speed_limit_mps=65.0 / 3.6,
        road_mu=0.80,
        road_y_min_m=-2.25,
        road_y_max_m=6.25,
        circles_xyr=((40.0, -0.3, 1.0),),
        num_segments=10,
    )
    p2 = p2_solver.solve(prob)
    assert p2.solver_succeeded, f"E6 IPOPT failed: {p2.ipopt_return_status}"

    ver = verify_p2_solution_in_cpp(
        bridge,
        PROVISIONAL_YAML,
        prob,
        p2,
        road_xy_lr=road,
        allow_provisional_prototype_pass=True,
    )
    assert ver.verdict == "PASS", f"E6 C++ verification failed: {ver.violated_constraints}"
    assert not ver.sweep_collision_detected
    assert ver.tractor_obstacle_clearance_m > 0.05
    assert ver.trailer_obstacle_clearance_m > 0.05
    assert ver.tractor_road_clearance_m > 0.0
    assert ver.trailer_road_clearance_m > 0.0


def test_p2_mesh_refinement_n10_to_n20(
    bridge: CModelBridge, p2_solver: JointDynamicMincoSolver
) -> None:
    """Verify E1 mesh refinement N=10 -> N=20 preserves feasibility and improves/maintains parity."""
    _, prob_n10, road = build_problem_from_stage_a(
        bridge,
        PROVISIONAL_YAML,
        waypoints_xy=[(0.0, 0.0), (50.0, 1.75), (100.0, 3.5)],
        start_speed_mps=70.0 / 3.6,
        road_speed_limit_mps=70.0 / 3.6,
        road_mu=0.80,
        road_y_min_m=-2.25,
        road_y_max_m=5.75,
        num_segments=10,
    )
    prob_n20 = DynamicMincoProblem(**{**prob_n10.__dict__, "num_segments": 20})

    r10 = p2_solver.solve(prob_n10)
    r20 = p2_solver.solve(prob_n20)
    assert r10.solver_succeeded
    assert r20.solver_succeeded

    v10 = verify_p2_solution_in_cpp(
        bridge, PROVISIONAL_YAML, prob_n10, r10, road_xy_lr=road, allow_provisional_prototype_pass=True
    )
    v20 = verify_p2_solution_in_cpp(
        bridge, PROVISIONAL_YAML, prob_n20, r20, road_xy_lr=road, allow_provisional_prototype_pass=True
    )
    assert v10.verdict == "PASS"
    assert v20.verdict == "PASS"
    assert v20.max_pos_discrepancy_m < 0.25
    # Objective should remain stable under mesh refinement (within 25%)
    assert abs(r20.objective_value - r10.objective_value) / max(r10.objective_value, 1e-6) < 0.25


def test_p2_e7_parameter_perturbation_and_timeout_handling(
    bridge: CModelBridge, casadi_params: TruckCasadiParams, p2_solver: JointDynamicMincoSolver
) -> None:
    """Verify E7 parameter perturbation replay and deterministic timeout/infeasibility error codes."""
    _, prob, road = build_problem_from_stage_a(
        bridge,
        PROVISIONAL_YAML,
        waypoints_xy=[(0.0, 0.0), (50.0, 1.75), (100.0, 3.5)],
        start_speed_mps=70.0 / 3.6,
        road_speed_limit_mps=70.0 / 3.6,
        road_mu=0.80,
        road_y_min_m=-2.25,
        road_y_max_m=5.75,
        num_segments=10,
    )
    p2 = p2_solver.solve(prob)
    assert p2.solver_succeeded

    # E7: +10% trailer mass perturbation injected into independent C++ plant
    ver_perturbed = verify_p2_solution_in_cpp(
        bridge,
        PROVISIONAL_YAML,
        prob,
        p2,
        road_xy_lr=road,
        overrides=ParameterOverrides(trailer_mass_kg=casadi_params.m2 * 1.10),
        allow_provisional_prototype_pass=True,
        max_open_loop_pos_diff_m=2.0,
        max_open_loop_yaw_diff_rad=0.10,
    )
    assert ver_perturbed.verdict == "PASS", f"E7 +10% mass perturbation failed: {ver_perturbed.violated_constraints}"
    assert np.isfinite(ver_perturbed.max_cpp_friction_util)
    assert np.isfinite(ver_perturbed.max_cpp_abs_ltr)

    # Timeout / iteration exhaustion handling: must NEVER report PASS.
    prob_tiny_budget = DynamicMincoProblem(**{**prob.__dict__, "max_iter": 1, "max_cpu_time_s": 0.001})
    p2_fail = p2_solver.solve(prob_tiny_budget)
    assert not p2_fail.solver_succeeded
    assert p2_fail.error_code in ("SOLVER_TIMEOUT", "NLP_INFEASIBLE")
    ver_fail = verify_p2_solution_in_cpp(
        bridge, PROVISIONAL_YAML, prob_tiny_budget, p2_fail, road_xy_lr=road, allow_provisional_prototype_pass=True
    )
    assert ver_fail.verdict == "FAIL"
    assert ver_fail.error_code in ("SOLVER_TIMEOUT", "NLP_INFEASIBLE")
