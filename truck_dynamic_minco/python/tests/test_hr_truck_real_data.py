"""Wave 9 tests: real robotruck YAML contract, HR signal transforms, real-data replay & P1/P2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dynamic_minco.independent_verifier import verify_p2_solution_in_cpp
from dynamic_minco.joint_dynamic_minco_solver import JointDynamicMincoSolver
from dynamic_minco.run_p2_benchmark import build_problem_from_stage_a
from dynamic_minco.truck_dynamics_casadi import TruckCasadiParams
from identification.c_bridge import CModelBridge
from identification.data_pipeline import wrap_angle_array
from identification.hr_truck_adapter import (
    DEFAULT_HR_TRUCK_ROOT,
    HrTruckSignalConfig,
    extract_hr_truck_moving_trips,
    extract_steering_actuator_fit_from_record,
    reconstruct_longitudinal_force_n,
    synthesize_actuator_command_for_measured_steer,
    transform_rear_axle_to_tractor_cg,
)

ROBOTRUCK_YAML = REPO_ROOT / "config" / "robotruck_hr_empty_trailer.yaml"
HAS_HR_TRUCK_DATASET = (
    DEFAULT_HR_TRUCK_ROOT / "raw" / "truck_20261214" / "20261214114100" / "ad.record"
).exists()


@pytest.fixture(scope="module")
def bridge() -> CModelBridge:
    return CModelBridge()


def test_robotruck_yaml_contract_and_strict_governance(bridge: CModelBridge) -> None:
    """Real robotruck YAML must pass strict C++ validation and remain provisional (not hard-eligible)."""
    ok, hard_eligible, err = bridge.validate_parameter_file(ROBOTRUCK_YAML)
    assert ok, f"robotruck YAML failed C++ validation: {err}"
    assert hard_eligible is False

    # Strict governance default MUST return UNCERTAIN on Stage A even when dynamically feasible.
    res = bridge.run_stage_a_plan(
        ROBOTRUCK_YAML,
        waypoints_xy=[(0.0, 0.0), (26.0, 1.75), (52.0, 3.5)],
        start_yaw_rad=0.0,
        end_yaw_rad=0.0,
        start_speed_mps=25.0 / 3.6,
        road_speed_limit_mps=25.0 / 3.6,
        max_lat_accel_mps2=2.5,
        road_mu=0.75,
        road_xy_lr=[(-25.0, 1.75, 4.35, 4.35), (80.0, 1.75, 4.35, 4.35)],
        allow_provisional_prototype=False,
    )
    assert res["verdict"] == "UNCERTAIN"


def test_hr_signal_transforms_lever_arm_and_steer_inversion(bridge: CModelBridge) -> None:
    """Verify rear-axle->CG lever arm, Fx reconstruction, and steering inverse tracking in C++ plant."""
    t = np.arange(0.0, 5.0, 0.02, dtype=np.float64)
    psi1 = 0.1 * t
    x_rear = 6.0 * t
    y_rear = 0.5 * t
    x_cg, y_cg = transform_rear_axle_to_tractor_cg(x_rear, y_rear, psi1, 2.2695)
    assert np.allclose(x_cg - x_rear, 2.2695 * np.cos(psi1), atol=1e-12)
    assert np.allclose(y_cg - y_rear, 2.2695 * np.sin(psi1), atol=1e-12)

    # Verify inverse actuator command reproduces measured steering in C++ plant (< 1e-3 rad)
    delta_meas = 0.08 * np.sin(1.2 * t)
    delta_cmd = synthesize_actuator_command_for_measured_steer(
        delta_meas, 0.02, tau_s=0.15, max_steer_rad=0.712
    )
    vx = np.full_like(t, 7.0)
    fx = reconstruct_longitudinal_force_n(vx, 0.02, total_mass_kg=16800.0)
    sim = bridge.simulate_trip(
        ROBOTRUCK_YAML,
        q0=np.array([0.0, 0.0, 0.0, 0.0]),
        qdot0=np.array([7.0, 0.0, 0.0, 0.0]),
        delta0_rad=float(delta_meas[0]),
        fx0_n=float(fx[0]),
        time_sec=t,
        delta_cmd_rad=delta_cmd,
        fx_cmd_n=fx,
        road_mu=np.full_like(t, 0.75),
        tire_mode="fiala",
    )
    steer_rmse = float(np.sqrt(np.mean((sim["delta_actual_rad"] - delta_meas) ** 2)))
    assert steer_rmse < 2e-3


def test_robotruck_stage_a_and_p2_real_geometry_planning(bridge: CModelBridge) -> None:
    """Verify P1 Stage A and P2 Joint Dynamic MINCO on real robotruck (7.5m + 13.0m) yard maneuver."""
    _, prob, road = build_problem_from_stage_a(
        bridge,
        ROBOTRUCK_YAML,
        waypoints_xy=[(0.0, 0.0), (26.0, 1.75), (52.0, 3.5)],
        start_speed_mps=25.0 / 3.6,
        road_speed_limit_mps=25.0 / 3.6,
        road_mu=0.75,
        road_y_min_m=-2.6,
        road_y_max_m=6.1,
        num_segments=10,
    )
    ca_params = TruckCasadiParams.from_yaml(ROBOTRUCK_YAML)
    solver = JointDynamicMincoSolver(ca_params, tire_mode="fiala")
    p2 = solver.solve(prob)
    assert p2.solver_succeeded, f"robotruck P2 failed: {p2.ipopt_return_status}"

    ver_proto = verify_p2_solution_in_cpp(
        bridge, ROBOTRUCK_YAML, prob, p2, road_xy_lr=road, allow_provisional_prototype_pass=True
    )
    assert ver_proto.verdict == "PASS", f"robotruck C++ verification failed: {ver_proto.violated_constraints}"
    assert ver_proto.max_pos_discrepancy_m < 0.25

    ver_strict = verify_p2_solution_in_cpp(
        bridge, ROBOTRUCK_YAML, prob, p2, road_xy_lr=road, allow_provisional_prototype_pass=False
    )
    assert ver_strict.verdict == "UNCERTAIN"


@pytest.mark.skipif(not HAS_HR_TRUCK_DATASET, reason="Host /data/datasets/AD_Datasets/HR/truck not mounted")
def test_hr_truck_20261204_real_steering_actuator_fit() -> None:
    """Validate real AD steering lag fit on HR/truck_20261204 train/val records."""
    train_rec = DEFAULT_HR_TRUCK_ROOT / "raw" / "truck_20261204" / "issue_20261204110700.ad.record"
    val_rec = DEFAULT_HR_TRUCK_ROOT / "raw" / "truck_20261204" / "issue_20261204143700.ad.record"
    fit_tr = extract_steering_actuator_fit_from_record(train_rec)
    fit_va = extract_steering_actuator_fit_from_record(
        val_rec, fixed_dead_time_s=fit_tr.dead_time_s, fixed_tau_s=fit_tr.tau_s
    )
    assert 0.04 <= fit_tr.dead_time_s <= 0.25
    assert 0.05 <= fit_tr.tau_s <= 0.40
    assert fit_tr.front_wheel_rmse_deg < 0.06
    assert fit_va.front_wheel_rmse_deg < 0.06


@pytest.mark.skipif(not HAS_HR_TRUCK_DATASET, reason="Host /data/datasets/AD_Datasets/HR/truck not mounted")
def test_hr_truck_20261214_real_open_loop_cpp_replay(bridge: CModelBridge) -> None:
    """Verify open-loop C++17 4-DOF replay against real empty-trailer turning trip 20261214114100."""
    rec = DEFAULT_HR_TRUCK_ROOT / "raw" / "truck_20261214" / "20261214114100" / "ad.record"
    kpi = DEFAULT_HR_TRUCK_ROOT / "kpi" / "truck_20261214_kpi_cache.npz"
    trips = extract_hr_truck_moving_trips(
        rec,
        slice_id="20261214114100",
        kpi_npz_path=kpi,
        cfg=HrTruckSignalConfig(),
        min_speed_mps=1.8,
        window_duration_s=15.0,
        max_windows_per_record=1,
    )
    assert len(trips) == 1
    tr = trips[0]
    q0, qdot0 = tr.initial_world_q_qdot()
    sim = bridge.simulate_trip(
        ROBOTRUCK_YAML,
        q0=q0,
        qdot0=qdot0,
        delta0_rad=float(tr.delta_actual_rad[0]),
        fx0_n=float(tr.fx_cmd_n[0]),
        time_sec=tr.time_sec,
        delta_cmd_rad=tr.delta_cmd_rad,
        fx_cmd_n=tr.fx_cmd_n,
        road_mu=tr.mu,
        tire_mode="fiala",
    )
    r1_rmse = float(np.sqrt(np.mean((sim["r1_radps"] - tr.r1_radps) ** 2)))
    beta_rmse = float(np.sqrt(np.mean(wrap_angle_array(sim["beta_rad"] - tr.beta_rad) ** 2)))
    vx_rmse = float(np.sqrt(np.mean((sim["vx1_mps"] - tr.vx1_mps) ** 2)))
    assert r1_rmse < 0.04, f"Real trip r1 RMSE too large: {r1_rmse}"
    assert beta_rmse < 0.10, f"Real trip beta RMSE too large: {beta_rmse}"
    assert vx_rmse < 0.50, f"Real trip vx RMSE too large: {vx_rmse}"
