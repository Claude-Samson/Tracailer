"""End-to-end WP0.5 tests: data screening, leak-free splitting, C++ replay CLI, and noisy synthetic ID."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from identification.c_bridge import CModelBridge  # noqa: E402
from identification.data_pipeline import (  # noqa: E402
    TripRecord,
    load_trip_csv,
    save_trip_csv,
    screen_and_synchronize_trip,
    split_trips_by_run,
    wrap_angle_array,
)
from identification.parameter_estimator import (  # noqa: E402
    export_identified_yaml,
    identify_lateral_dynamics,
    identify_steering_actuator,
)
from identification.replay_evaluator import (  # noqa: E402
    evaluate_validation_trips,
    generate_g0_evidence_markdown,
)
from identification.synthetic_benchmark import (  # noqa: E402
    SYNTHETIC_GROUND_TRUTH,
    build_synthetic_g0_dataset,
)

CONFIG_PATH = REPO_ROOT / "config" / "provisional_heavy_truck_ref.yaml"


def _find_replay_cli() -> Path:
    env_bin = os.environ.get("REPLAY_EVAL_CLI")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    default_bin = REPO_ROOT / "build" / "replay_eval_cli"
    if default_bin.is_file():
        return default_bin
    raise FileNotFoundError("replay_eval_cli not found")


def test_data_screening_angle_unwrap_and_leak_free_splitting():
    # Build a raw trip crossing +pi -> -pi with irregular timestamps.
    t = np.array([0.0, 0.018, 0.041, 0.062, 0.085, 0.110], dtype=np.float64)
    psi_true = np.pi - 0.05 + 1.0 * t  # crosses +pi cleanly
    psi_wrapped = wrap_angle_array(psi_true)

    good_trip = TripRecord(
        trip_id="wrap_trip",
        maneuver_type="steady_circle",
        payload_condition="ref",
        road_surface="dry",
        calibration_version="v1",
        time_sec=t,
        x1_m=15.0 * t,
        y1_m=np.zeros_like(t),
        psi1_rad=psi_wrapped,
        psi2_rad=psi_wrapped - 0.05,
        vx1_mps=np.full_like(t, 15.0),
        vy1_mps=np.zeros_like(t),
        r1_radps=np.full_like(t, 1.0),
        r2_radps=np.full_like(t, 1.0),
        delta_actual_rad=np.full_like(t, 0.02),
        delta_cmd_rad=np.full_like(t, 0.02),
        fx_cmd_n=np.full_like(t, 2000.0),
        mu=np.full_like(t, 0.8),
        trailer_yaw_valid=np.ones_like(t, dtype=bool),
    )
    synced, rep = screen_and_synchronize_trip(good_trip, target_dt_s=0.02)
    assert rep.passed and synced is not None
    # Unwrapped interpolated heading has no 2*pi discontinuity across +pi.
    assert np.max(np.abs(np.diff(synced.psi1_rad))) < 0.05

    # Reject non-monotonic timestamps & missing trailer yaw quality.
    bad_t = t.copy()
    bad_t[3] = bad_t[2]
    bad_mask = np.ones_like(t, dtype=bool)
    bad_mask[2] = False
    bad_trip = TripRecord(
        **{
            **good_trip.__dict__,
            "trip_id": "bad_trip",
            "time_sec": bad_t,
            "trailer_yaw_valid": bad_mask,
        }
    )
    synced_bad, rep_bad = screen_and_synchronize_trip(bad_trip)
    assert not rep_bad.passed and synced_bad is None
    assert any("monotonic" in r for r in rep_bad.reasons)
    assert any("Trailer yaw" in r for r in rep_bad.reasons)

    # Whole-trip split forbids duplicate IDs.
    with pytest.raises(ValueError, match="Duplicate trip_id"):
        split_trips_by_run([good_trip, good_trip], validation_trip_ids=["wrap_trip"])


def test_standalone_cpp_replay_cli_matches_c_bridge(tmp_path: Path):
    bridge = CModelBridge()
    trips, _ = build_synthetic_g0_dataset(bridge, CONFIG_PATH, seed=7, add_noise=False)
    trip = trips[1]

    in_csv = tmp_path / "trip_in.csv"
    out_csv = tmp_path / "trip_out.csv"
    save_trip_csv(trip, in_csv)

    # Verify CSV round-trip loader preserves values.
    reloaded = load_trip_csv(
        in_csv, trip_id=trip.trip_id, maneuver_type=trip.maneuver_type
    )
    assert np.max(np.abs(reloaded.x1_m - trip.x1_m)) < 1e-8

    cli = _find_replay_cli()
    subprocess.check_call(
        [str(cli), str(CONFIG_PATH), "fiala", str(in_csv), str(out_csv)]
    )
    cli_data = np.loadtxt(out_csv, delimiter=",", skiprows=1)

    q0, qdot0 = trip.initial_world_q_qdot()
    sim = bridge.simulate_trip(
        CONFIG_PATH,
        q0=q0,
        qdot0=qdot0,
        delta0_rad=float(trip.delta_actual_rad[0]),
        fx0_n=float(trip.fx_cmd_n[0]),
        time_sec=trip.time_sec,
        delta_cmd_rad=trip.delta_cmd_rad,
        fx_cmd_n=trip.fx_cmd_n,
        road_mu=trip.mu,
        tire_mode="fiala",
    )
    assert np.max(np.abs(cli_data[:, 1] - sim["x1_m"])) < 1e-8
    assert np.max(np.abs(cli_data[:, 7] - sim["r1_radps"])) < 1e-10
    assert np.max(np.abs(cli_data[:, 9] - sim["beta_rad"])) < 1e-10


def test_end_to_end_noisy_synthetic_identification_and_g0_evidence(tmp_path: Path):
    bridge = CModelBridge()
    raw_trips, val_ids = build_synthetic_g0_dataset(
        bridge, CONFIG_PATH, seed=20261230, add_noise=True
    )

    # 1. Screen and synchronize every trip.
    synced_trips = []
    for tr in raw_trips:
        synced, qrep = screen_and_synchronize_trip(tr, target_dt_s=0.02)
        assert qrep.passed and synced is not None
        synced_trips.append(synced)

    # 2. Leak-free whole-trip split into disjoint identification & validation sets.
    id_trips, val_trips = split_trips_by_run(synced_trips, validation_trip_ids=val_ids)
    assert len(id_trips) == 4 and len(val_trips) == 4

    # 3. Stage 1: Identify steering actuator time constant tau_delta.
    steer_res = identify_steering_actuator(bridge, CONFIG_PATH, id_trips)
    assert steer_res.success
    tau_est = steer_res.estimates["steering_time_constant_s"]
    tau_rel_err = abs(tau_est.value - SYNTHETIC_GROUND_TRUTH.steering_time_constant_s) / (
        SYNTHETIC_GROUND_TRUTH.steering_time_constant_s
    )
    assert tau_rel_err < 0.03
    assert tau_est.std_error > 0.0

    # 4. Stage 2: Identify 3-axle cornering stiffnesses and tractor/trailer yaw inertias.
    lat_res = identify_lateral_dynamics(
        bridge,
        CONFIG_PATH,
        id_trips,
        steering_time_constant_s=tau_est.value,
        tire_mode="fiala",
    )
    assert lat_res.success
    gt_map = {
        "tractor_front_c_alpha": SYNTHETIC_GROUND_TRUTH.tractor_front_c_alpha,
        "tractor_drive_c_alpha": SYNTHETIC_GROUND_TRUTH.tractor_drive_c_alpha,
        "trailer_axle_c_alpha": SYNTHETIC_GROUND_TRUTH.trailer_axle_c_alpha,
        "tractor_yaw_inertia_kgm2": SYNTHETIC_GROUND_TRUTH.tractor_yaw_inertia_kgm2,
        "trailer_yaw_inertia_kgm2": SYNTHETIC_GROUND_TRUTH.trailer_yaw_inertia_kgm2,
    }
    for name, gt_val in gt_map.items():
        est = lat_res.estimates[name]
        rel_err = abs(est.value - gt_val) / gt_val
        assert rel_err < 0.05, f"{name}: est={est.value}, gt={gt_val}, rel_err={rel_err:.4f}"
        assert np.isfinite(est.std_error) and est.std_error > 0.0

    # 5. Export identified YAML & verify strict C++ loader + provisional governance.
    id_yaml = export_identified_yaml(
        CONFIG_PATH,
        tmp_path / "identified_synthetic_provisional.yaml",
        steering_res=steer_res,
        lateral_res=lat_res,
        parameter_set_id="synthetic_id_v0_1",
        source_documents=["WP0.5 synthetic closed-loop identification benchmark"],
        calibration_version="wp05-synthetic-v0.1",
        status="provisional",
        allow_for_hard_constraints=False,
    )
    valid, eligible, err_msg = bridge.validate_parameter_file(id_yaml)
    assert valid, err_msg
    assert not eligible  # provisional must never authorize hard constraints

    # Governance check: non-verified YAML cannot enable hard constraints.
    with pytest.raises(ValueError, match="Governance violation"):
        export_identified_yaml(
            CONFIG_PATH,
            tmp_path / "illegal.yaml",
            steering_res=steer_res,
            lateral_res=lat_res,
            parameter_set_id="illegal",
            source_documents=["test"],
            calibration_version="v0",
            status="provisional",
            allow_for_hard_constraints=True,
        )

    # 6. Disjoint validation replay: baseline vs identified model.
    all_maneuvers = [tr.maneuver_type for tr in synced_trips]
    base_val = evaluate_validation_trips(
        bridge, CONFIG_PATH, val_trips, all_dataset_maneuvers=all_maneuvers
    )
    id_val = evaluate_validation_trips(
        bridge, id_yaml, val_trips, all_dataset_maneuvers=all_maneuvers
    )
    assert len(id_val.missing_maneuvers) == 0
    assert id_val.aggregate_rmse["r1_radps"] < base_val.aggregate_rmse["r1_radps"] / 5.0
    assert id_val.aggregate_rmse["r2_radps"] < base_val.aggregate_rmse["r2_radps"] / 5.0
    assert id_val.aggregate_rmse["beta_rad"] < base_val.aggregate_rmse["beta_rad"] / 5.0
    assert id_val.aggregate_rmse["r1_radps"] < 0.005
    assert id_val.aggregate_rmse["beta_rad"] < 0.005

    # 7. Generate Chinese G0 evidence report.
    report_md = generate_g0_evidence_markdown(
        dataset_label="Synthetic Noisy Benchmark v1",
        is_synthetic_benchmark=True,
        steering_res=steer_res,
        lateral_res=lat_res,
        baseline_val=base_val,
        identified_val=id_val,
    )
    assert "PROVISIONAL" in report_md
    assert "独立验证集" in report_md
    assert "val_steady_circle_60kph" in report_md
