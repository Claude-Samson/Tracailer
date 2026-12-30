"""WP0.5 trip data schema, quality screening, time synchronization, and leak-free splitting."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

CSV_COLUMNS = (
    "time_sec",
    "x1_m",
    "y1_m",
    "psi1_rad",
    "psi2_rad",
    "vx1_mps",
    "vy1_mps",
    "r1_radps",
    "r2_radps",
    "delta_actual_rad",
    "delta_cmd_rad",
    "fx_cmd_n",
    "mu",
)


@dataclass(frozen=True)
class TripRecord:
    trip_id: str
    maneuver_type: str
    payload_condition: str
    road_surface: str
    calibration_version: str
    time_sec: np.ndarray
    x1_m: np.ndarray
    y1_m: np.ndarray
    psi1_rad: np.ndarray
    psi2_rad: np.ndarray
    vx1_mps: np.ndarray
    vy1_mps: np.ndarray
    r1_radps: np.ndarray
    r2_radps: np.ndarray
    delta_actual_rad: np.ndarray
    delta_cmd_rad: np.ndarray
    fx_cmd_n: np.ndarray
    mu: np.ndarray
    trailer_yaw_valid: np.ndarray | None = None

    @property
    def beta_rad(self) -> np.ndarray:
        return wrap_angle_array(self.psi1_rad - self.psi2_rad)

    def initial_world_q_qdot(self) -> tuple[np.ndarray, np.ndarray]:
        psi1_0 = float(self.psi1_rad[0])
        c1, s1 = np.cos(psi1_0), np.sin(psi1_0)
        vx0, vy0 = float(self.vx1_mps[0]), float(self.vy1_mps[0])
        x1d = c1 * vx0 - s1 * vy0
        y1d = s1 * vx0 + c1 * vy0
        q0 = np.array(
            [self.x1_m[0], self.y1_m[0], self.psi1_rad[0], self.psi2_rad[0]],
            dtype=np.float64,
        )
        qdot0 = np.array(
            [x1d, y1d, self.r1_radps[0], self.r2_radps[0]], dtype=np.float64
        )
        return q0, qdot0


@dataclass(frozen=True)
class DataQualityReport:
    trip_id: str
    passed: bool
    reasons: tuple[str, ...]
    num_raw_samples: int
    num_synced_samples: int
    duration_s: float
    max_time_gap_s: float
    invalid_trailer_yaw_fraction: float


def wrap_angle_array(angles_rad: np.ndarray) -> np.ndarray:
    wrapped = np.fmod(angles_rad + np.pi, 2.0 * np.pi)
    wrapped = np.where(wrapped <= 0.0, wrapped + 2.0 * np.pi, wrapped) - np.pi
    return np.where(wrapped <= -np.pi, np.pi, wrapped)


def screen_and_synchronize_trip(
    trip: TripRecord,
    *,
    target_dt_s: float = 0.02,
    max_allowed_gap_s: float = 0.15,
    max_invalid_trailer_yaw_frac: float = 0.0,
) -> tuple[TripRecord | None, DataQualityReport]:
    """Screen sensor quality and resample a trip onto a uniform synchronized time grid.

    Angles (psi1, psi2) are unwrapped before linear interpolation so +/-pi crossings
    never introduce artificial 2*pi spikes.
    """
    reasons: list[str] = []
    t = np.asarray(trip.time_sec, dtype=np.float64)
    n_raw = int(t.size)
    if n_raw < 5:
        reasons.append("Trip has fewer than 5 samples")

    channels = {
        "time_sec": t,
        "x1_m": trip.x1_m,
        "y1_m": trip.y1_m,
        "psi1_rad": trip.psi1_rad,
        "psi2_rad": trip.psi2_rad,
        "vx1_mps": trip.vx1_mps,
        "vy1_mps": trip.vy1_mps,
        "r1_radps": trip.r1_radps,
        "r2_radps": trip.r2_radps,
        "delta_actual_rad": trip.delta_actual_rad,
        "delta_cmd_rad": trip.delta_cmd_rad,
        "fx_cmd_n": trip.fx_cmd_n,
        "mu": trip.mu,
    }
    for name, arr in channels.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.shape != (n_raw,):
            reasons.append(f"Channel {name} shape mismatch")
        elif not np.all(np.isfinite(a)):
            reasons.append(f"Channel {name} contains NaN/Inf")

    dt_diffs = np.diff(t) if n_raw >= 2 else np.array([], dtype=np.float64)
    max_gap = float(np.max(dt_diffs)) if dt_diffs.size > 0 else 0.0
    if dt_diffs.size > 0 and np.any(dt_diffs <= 0.0):
        reasons.append("Timestamps are not strictly monotonic increasing")
    if max_gap > max_allowed_gap_s:
        reasons.append(
            f"Max timestamp gap {max_gap:.4f}s exceeds limit {max_allowed_gap_s:.4f}s"
        )

    invalid_frac = 0.0
    if trip.trailer_yaw_valid is not None:
        valid_mask = np.asarray(trip.trailer_yaw_valid, dtype=bool)
        if valid_mask.shape != (n_raw,):
            reasons.append("trailer_yaw_valid mask shape mismatch")
        else:
            invalid_frac = float(1.0 - np.mean(valid_mask))
            if invalid_frac > max_invalid_trailer_yaw_frac:
                reasons.append(
                    f"Trailer yaw invalid fraction {invalid_frac:.3f} exceeds "
                    f"limit {max_invalid_trailer_yaw_frac:.3f}"
                )

    if np.any(np.asarray(trip.mu, dtype=np.float64) <= 0.0):
        reasons.append("Non-positive road friction mu encountered")

    duration = float(t[-1] - t[0]) if n_raw >= 2 and np.all(np.isfinite(t)) else 0.0
    if reasons:
        return None, DataQualityReport(
            trip_id=trip.trip_id,
            passed=False,
            reasons=tuple(reasons),
            num_raw_samples=n_raw,
            num_synced_samples=0,
            duration_s=duration,
            max_time_gap_s=max_gap,
            invalid_trailer_yaw_fraction=invalid_frac,
        )

    # Synchronize onto uniform grid [t0, t_end] using angle-unwrapped interpolation.
    n_steps = max(2, int(np.floor(duration / target_dt_s)) + 1)
    t_sync = t[0] + np.arange(n_steps, dtype=np.float64) * target_dt_s
    t_sync = t_sync[t_sync <= t[-1] + 1e-12]

    psi1_unwrapped = np.unwrap(trip.psi1_rad)
    psi2_unwrapped = np.unwrap(trip.psi2_rad)

    synced = TripRecord(
        trip_id=trip.trip_id,
        maneuver_type=trip.maneuver_type,
        payload_condition=trip.payload_condition,
        road_surface=trip.road_surface,
        calibration_version=trip.calibration_version,
        time_sec=t_sync,
        x1_m=np.interp(t_sync, t, trip.x1_m),
        y1_m=np.interp(t_sync, t, trip.y1_m),
        psi1_rad=np.interp(t_sync, t, psi1_unwrapped),
        psi2_rad=np.interp(t_sync, t, psi2_unwrapped),
        vx1_mps=np.interp(t_sync, t, trip.vx1_mps),
        vy1_mps=np.interp(t_sync, t, trip.vy1_mps),
        r1_radps=np.interp(t_sync, t, trip.r1_radps),
        r2_radps=np.interp(t_sync, t, trip.r2_radps),
        delta_actual_rad=np.interp(t_sync, t, trip.delta_actual_rad),
        delta_cmd_rad=np.interp(t_sync, t, trip.delta_cmd_rad),
        fx_cmd_n=np.interp(t_sync, t, trip.fx_cmd_n),
        mu=np.interp(t_sync, t, trip.mu),
        trailer_yaw_valid=np.ones_like(t_sync, dtype=bool),
    )
    return synced, DataQualityReport(
        trip_id=trip.trip_id,
        passed=True,
        reasons=(),
        num_raw_samples=n_raw,
        num_synced_samples=int(t_sync.size),
        duration_s=duration,
        max_time_gap_s=max_gap,
        invalid_trailer_yaw_fraction=invalid_frac,
    )


def split_trips_by_run(
    trips: Sequence[TripRecord],
    *,
    validation_trip_ids: Sequence[str],
) -> tuple[list[TripRecord], list[TripRecord]]:
    """Strictly split full trips into disjoint identification and validation sets.

    Prevents temporal leakage by forbidding frame-level splitting or duplicate trip IDs.
    """
    seen: set[str] = set()
    for tr in trips:
        if tr.trip_id in seen:
            raise ValueError(f"Duplicate trip_id detected: {tr.trip_id}")
        seen.add(tr.trip_id)

    val_set = set(validation_trip_ids)
    missing = val_set - seen
    if missing:
        raise ValueError(f"Unknown validation trip_ids: {sorted(missing)}")

    id_trips = [tr for tr in trips if tr.trip_id not in val_set]
    val_trips = [tr for tr in trips if tr.trip_id in val_set]
    if not id_trips or not val_trips:
        raise ValueError(
            "Both identification and validation splits must contain at least one complete trip"
        )
    assert set(t.trip_id for t in id_trips).isdisjoint(set(t.trip_id for t in val_trips))
    return id_trips, val_trips


def save_trip_csv(trip: TripRecord, csv_path: Path | str) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        n = int(trip.time_sec.size)
        for i in range(n):
            writer.writerow(
                [
                    f"{trip.time_sec[i]:.15g}",
                    f"{trip.x1_m[i]:.15g}",
                    f"{trip.y1_m[i]:.15g}",
                    f"{trip.psi1_rad[i]:.15g}",
                    f"{trip.psi2_rad[i]:.15g}",
                    f"{trip.vx1_mps[i]:.15g}",
                    f"{trip.vy1_mps[i]:.15g}",
                    f"{trip.r1_radps[i]:.15g}",
                    f"{trip.r2_radps[i]:.15g}",
                    f"{trip.delta_actual_rad[i]:.15g}",
                    f"{trip.delta_cmd_rad[i]:.15g}",
                    f"{trip.fx_cmd_n[i]:.15g}",
                    f"{trip.mu[i]:.15g}",
                ]
            )


def load_trip_csv(
    csv_path: Path | str,
    *,
    trip_id: str,
    maneuver_type: str,
    payload_condition: str = "unknown",
    road_surface: str = "unknown",
    calibration_version: str = "unknown",
) -> TripRecord:
    path = Path(csv_path)
    cols: dict[str, list[float]] = {c: [] for c in CSV_COLUMNS}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for c in CSV_COLUMNS:
                cols[c].append(float(row[c]))
    return TripRecord(
        trip_id=trip_id,
        maneuver_type=maneuver_type,
        payload_condition=payload_condition,
        road_surface=road_surface,
        calibration_version=calibration_version,
        **{c: np.asarray(cols[c], dtype=np.float64) for c in CSV_COLUMNS},
    )
