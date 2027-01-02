"""Synthetic ground-truth multi-maneuver benchmark generator for WP0.5 verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from identification.c_bridge import CModelBridge, ParameterOverrides
from identification.data_pipeline import TripRecord

# Hidden ground-truth parameters deliberately perturbed 18-28% away from provisional_heavy_truck_ref.yaml
SYNTHETIC_GROUND_TRUTH = ParameterOverrides(
    tractor_front_c_alpha=268000.0,     # ref: 220000 (+21.8%)
    tractor_drive_c_alpha=415000.0,     # ref: 520000 (-20.2%)
    trailer_axle_c_alpha=790000.0,      # ref: 640000 (+23.4%)
    tractor_yaw_inertia_kgm2=42500.0,   # ref: 34000 (+25.0%)
    trailer_yaw_inertia_kgm2=355000.0,  # ref: 460000 (-22.8%)
    steering_time_constant_s=0.155,     # ref: 0.12 (+29.2%)
)


def _generate_trip(
    bridge: CModelBridge,
    base_yaml_path: Path | str,
    *,
    trip_id: str,
    maneuver_type: str,
    vx0_mps: float,
    duration_s: float,
    dt_s: float,
    delta_cmd_fn,
    fx_cmd_fn,
    mu_val: float,
    rng: np.random.Generator,
    add_noise: bool = True,
    tire_mode: str = "fiala",
) -> TripRecord:
    n = int(round(duration_s / dt_s)) + 1
    t = np.arange(n, dtype=np.float64) * dt_s
    delta_cmd = np.asarray([delta_cmd_fn(float(ti)) for ti in t], dtype=np.float64)
    fx_cmd = np.asarray([fx_cmd_fn(float(ti)) for ti in t], dtype=np.float64)
    mu = np.full(n, mu_val, dtype=np.float64)

    q0 = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    qdot0 = np.array([vx0_mps, 0.0, 0.0, 0.0], dtype=np.float64)

    sim = bridge.simulate_trip(
        base_yaml_path,
        q0=q0,
        qdot0=qdot0,
        delta0_rad=0.0,
        fx0_n=float(fx_cmd[0]),
        time_sec=t,
        delta_cmd_rad=delta_cmd,
        fx_cmd_n=fx_cmd,
        road_mu=mu,
        tire_mode=tire_mode,
        overrides=SYNTHETIC_GROUND_TRUTH,
    )

    if add_noise:
        # Realistic zero-mean sensor noise (keep initial sample clean for replay seeding)
        def noisy(arr: np.ndarray, sigma: float) -> np.ndarray:
            noise = rng.normal(0.0, sigma, size=arr.shape)
            noise[0] = 0.0
            return arr + noise

        x1 = noisy(sim["x1_m"], 0.02)
        y1 = noisy(sim["y1_m"], 0.02)
        psi1 = noisy(sim["psi1_rad"], 0.001)
        psi2 = noisy(sim["psi2_rad"], 0.0015)
        vx1 = noisy(sim["vx1_mps"], 0.02)
        vy1 = noisy(sim["vy1_mps"], 0.02)
        r1 = noisy(sim["r1_radps"], 0.0015)
        r2 = noisy(sim["r2_radps"], 0.0015)
        delta_act = noisy(sim["delta_actual_rad"], 0.0008)
    else:
        x1, y1 = sim["x1_m"], sim["y1_m"]
        psi1, psi2 = sim["psi1_rad"], sim["psi2_rad"]
        vx1, vy1 = sim["vx1_mps"], sim["vy1_mps"]
        r1, r2 = sim["r1_radps"], sim["r2_radps"]
        delta_act = sim["delta_actual_rad"]

    return TripRecord(
        trip_id=trip_id,
        maneuver_type=maneuver_type,
        payload_condition="synthetic_loaded_ref",
        road_surface=f"synthetic_dry_mu_{mu_val:.2f}",
        calibration_version="synthetic-gt-v1",
        time_sec=t,
        x1_m=x1,
        y1_m=y1,
        psi1_rad=psi1,
        psi2_rad=psi2,
        vx1_mps=vx1,
        vy1_mps=vy1,
        r1_radps=r1,
        r2_radps=r2,
        delta_actual_rad=delta_act,
        delta_cmd_rad=delta_cmd,
        fx_cmd_n=fx_cmd,
        mu=mu,
        trailer_yaw_valid=np.ones(n, dtype=bool),
    )


def build_synthetic_g0_dataset(
    bridge: CModelBridge,
    base_yaml_path: Path | str,
    *,
    seed: int = 20261230,
    add_noise: bool = True,
) -> tuple[list[TripRecord], list[str]]:
    """Build 8 complete synthetic trips covering all 6 required G0 maneuvers.

    Returns (all_trips, validation_trip_ids) for leak-free whole-trip splitting.
    """
    rng = np.random.default_rng(seed)
    trips = [
        # --- Identification trips (4 runs) ---
        _generate_trip(
            bridge,
            base_yaml_path,
            trip_id="id_step_steer_65kph",
            maneuver_type="step_steer",
            vx0_mps=65.0 / 3.6,
            duration_s=5.0,
            dt_s=0.02,
            delta_cmd_fn=lambda t: 0.032 if 0.5 <= t < 2.8 else (-0.028 if t >= 3.0 else 0.0),
            fx_cmd_fn=lambda t: 2700.0,
            mu_val=0.80,
            rng=rng,
            add_noise=add_noise,
        ),
        _generate_trip(
            bridge,
            base_yaml_path,
            trip_id="id_lane_change_70kph",
            maneuver_type="lane_change",
            vx0_mps=70.0 / 3.6,
            duration_s=5.0,
            dt_s=0.02,
            delta_cmd_fn=lambda t: 0.030 * np.sin(2.0 * np.pi * (t - 0.3) / 3.0)
            if 0.3 <= t <= 3.3
            else 0.0,
            fx_cmd_fn=lambda t: 2700.0,
            mu_val=0.80,
            rng=rng,
            add_noise=add_noise,
        ),
        _generate_trip(
            bridge,
            base_yaml_path,
            trip_id="id_slalom_60kph",
            maneuver_type="slalom_s_curve",
            vx0_mps=60.0 / 3.6,
            duration_s=6.0,
            dt_s=0.02,
            delta_cmd_fn=lambda t: 0.038 * np.sin(2.0 * np.pi * 0.45 * t),
            fx_cmd_fn=lambda t: 2700.0,
            mu_val=0.80,
            rng=rng,
            add_noise=add_noise,
        ),
        _generate_trip(
            bridge,
            base_yaml_path,
            trip_id="id_straight_accel_brake",
            maneuver_type="straight_accel_brake",
            vx0_mps=55.0 / 3.6,
            duration_s=5.0,
            dt_s=0.02,
            delta_cmd_fn=lambda t: 0.015 * np.sin(2.0 * np.pi * 0.35 * t),
            fx_cmd_fn=lambda t: 35000.0 if t < 2.2 else -55000.0,
            mu_val=0.80,
            rng=rng,
            add_noise=add_noise,
        ),
        # --- Disjoint validation trips (4 runs) ---
        _generate_trip(
            bridge,
            base_yaml_path,
            trip_id="val_steady_circle_60kph",
            maneuver_type="steady_circle",
            vx0_mps=60.0 / 3.6,
            duration_s=6.0,
            dt_s=0.02,
            delta_cmd_fn=lambda t: 0.026 * min(1.0, t / 0.8),
            fx_cmd_fn=lambda t: 2800.0,
            mu_val=0.80,
            rng=rng,
            add_noise=add_noise,
        ),
        _generate_trip(
            bridge,
            base_yaml_path,
            trip_id="val_lane_change_75kph",
            maneuver_type="lane_change",
            vx0_mps=75.0 / 3.6,
            duration_s=5.0,
            dt_s=0.02,
            delta_cmd_fn=lambda t: -0.026 * np.sin(2.0 * np.pi * (t - 0.2) / 3.2)
            if 0.2 <= t <= 3.4
            else 0.0,
            fx_cmd_fn=lambda t: 2700.0,
            mu_val=0.80,
            rng=rng,
            add_noise=add_noise,
        ),
        _generate_trip(
            bridge,
            base_yaml_path,
            trip_id="val_slalom_70kph",
            maneuver_type="slalom_s_curve",
            vx0_mps=70.0 / 3.6,
            duration_s=6.0,
            dt_s=0.02,
            delta_cmd_fn=lambda t: 0.028 * np.sin(2.0 * np.pi * 0.40 * t),
            fx_cmd_fn=lambda t: 2700.0,
            mu_val=0.80,
            rng=rng,
            add_noise=add_noise,
        ),
        _generate_trip(
            bridge,
            base_yaml_path,
            trip_id="val_straight_cruise_80kph",
            maneuver_type="straight_cruise",
            vx0_mps=80.0 / 3.6,
            duration_s=5.0,
            dt_s=0.02,
            delta_cmd_fn=lambda t: 0.0,
            fx_cmd_fn=lambda t: 2706.0,
            mu_val=0.80,
            rng=rng,
            add_noise=add_noise,
        ),
    ]
    val_ids = [
        "val_steady_circle_60kph",
        "val_lane_change_75kph",
        "val_slalom_70kph",
        "val_straight_cruise_80kph",
    ]
    return trips, val_ids
