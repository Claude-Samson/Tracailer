"""CLI runner to execute the WP0.5 synthetic identification benchmark and emit a G0 evidence report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from identification.c_bridge import CModelBridge  # noqa: E402
from identification.data_pipeline import (  # noqa: E402
    screen_and_synchronize_trip,
    split_trips_by_run,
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
from identification.synthetic_benchmark import build_synthetic_g0_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run WP0.5 synthetic noisy closed-loop parameter identification & G0 evidence generation."
    )
    parser.add_argument(
        "--base-yaml",
        type=Path,
        default=REPO_ROOT / "config" / "provisional_heavy_truck_ref.yaml",
    )
    parser.add_argument(
        "--out-yaml",
        type=Path,
        default=REPO_ROOT / "build" / "identified_synthetic_provisional.yaml",
    )
    parser.add_argument(
        "--out-report",
        type=Path,
        default=REPO_ROOT / "docs" / "WP0_5_IDENTIFICATION_AND_G0_REPORT.md",
    )
    args = parser.parse_args()

    bridge = CModelBridge()
    raw_trips, val_ids = build_synthetic_g0_dataset(
        bridge, args.base_yaml, seed=20261230, add_noise=True
    )
    synced = []
    for tr in raw_trips:
        s, rep = screen_and_synchronize_trip(tr, target_dt_s=0.02)
        if not rep.passed or s is None:
            raise RuntimeError(f"Screening failed for {tr.trip_id}: {rep.reasons}")
        synced.append(s)

    id_trips, val_trips = split_trips_by_run(synced, validation_trip_ids=val_ids)
    steer_res = identify_steering_actuator(bridge, args.base_yaml, id_trips)
    lat_res = identify_lateral_dynamics(
        bridge,
        args.base_yaml,
        id_trips,
        steering_time_constant_s=steer_res.estimates["steering_time_constant_s"].value,
        tire_mode="fiala",
    )
    export_identified_yaml(
        args.base_yaml,
        args.out_yaml,
        steering_res=steer_res,
        lateral_res=lat_res,
        parameter_set_id="wp05_synthetic_benchmark_provisional",
        source_documents=["WP0.5 synthetic noisy closed-loop identification benchmark"],
        calibration_version="wp05-synthetic-v0.1",
        status="provisional",
        allow_for_hard_constraints=False,
    )

    all_maneuvers = [tr.maneuver_type for tr in synced]
    base_val = evaluate_validation_trips(
        bridge, args.base_yaml, val_trips, all_dataset_maneuvers=all_maneuvers
    )
    id_val = evaluate_validation_trips(
        bridge, args.out_yaml, val_trips, all_dataset_maneuvers=all_maneuvers
    )

    report = generate_g0_evidence_markdown(
        dataset_label="Synthetic Noisy Benchmark (8 Trips, 6 Maneuvers)",
        is_synthetic_benchmark=True,
        steering_res=steer_res,
        lateral_res=lat_res,
        baseline_val=base_val,
        identified_val=id_val,
    )
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
