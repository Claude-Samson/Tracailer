"""ctypes bridge to the compiled C++17 truck_dynamic_minco_capi shared library."""

from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


class _TdmParameterOverrides(ctypes.Structure):
    _fields_ = [
        ("tractor_front_c_alpha", ctypes.c_double),
        ("tractor_drive_c_alpha", ctypes.c_double),
        ("trailer_axle_c_alpha", ctypes.c_double),
        ("tractor_yaw_inertia_kgm2", ctypes.c_double),
        ("trailer_yaw_inertia_kgm2", ctypes.c_double),
        ("steering_time_constant_s", ctypes.c_double),
        ("trailer_mass_kg", ctypes.c_double),
    ]


class _TdmReplayOutput(ctypes.Structure):
    _fields_ = [
        ("x1_m", ctypes.POINTER(ctypes.c_double)),
        ("y1_m", ctypes.POINTER(ctypes.c_double)),
        ("psi1_rad", ctypes.POINTER(ctypes.c_double)),
        ("psi2_rad", ctypes.POINTER(ctypes.c_double)),
        ("vx1_mps", ctypes.POINTER(ctypes.c_double)),
        ("vy1_mps", ctypes.POINTER(ctypes.c_double)),
        ("r1_radps", ctypes.POINTER(ctypes.c_double)),
        ("r2_radps", ctypes.POINTER(ctypes.c_double)),
        ("beta_rad", ctypes.POINTER(ctypes.c_double)),
        ("delta_actual_rad", ctypes.POINTER(ctypes.c_double)),
        ("max_friction_utilization", ctypes.POINTER(ctypes.c_double)),
        ("max_abs_ltr", ctypes.POINTER(ctypes.c_double)),
    ]


class _TdmCollisionSummary(ctypes.Structure):
    _fields_ = [
        ("verdict", ctypes.c_int),
        ("error_code", ctypes.c_int),
        ("tractor_obstacle_clearance_m", ctypes.c_double),
        ("trailer_obstacle_clearance_m", ctypes.c_double),
        ("tractor_road_clearance_m", ctypes.c_double),
        ("trailer_road_clearance_m", ctypes.c_double),
        ("min_overall_clearance_m", ctypes.c_double),
        ("sweep_collision_detected", ctypes.c_int),
    ]


class _TdmStageASummary(ctypes.Structure):
    _fields_ = [
        ("verdict", ctypes.c_int),
        ("error_code", ctypes.c_int),
        ("attempts_used", ctypes.c_int),
        ("num_traj_points", ctypes.c_size_t),
        ("total_duration_sec", ctypes.c_double),
        ("max_tire_friction_utilization", ctypes.c_double),
        ("max_abs_lateral_accel_mps2", ctypes.c_double),
        ("max_abs_articulation_rad", ctypes.c_double),
        ("max_abs_steering_rate_radps", ctypes.c_double),
        ("max_load_transfer_ratio", ctypes.c_double),
        ("min_obstacle_clearance_m", ctypes.c_double),
        ("min_road_clearance_m", ctypes.c_double),
    ]


@dataclass(frozen=True)
class ParameterOverrides:
    tractor_front_c_alpha: float = math.nan
    tractor_drive_c_alpha: float = math.nan
    trailer_axle_c_alpha: float = math.nan
    tractor_yaw_inertia_kgm2: float = math.nan
    trailer_yaw_inertia_kgm2: float = math.nan
    steering_time_constant_s: float = math.nan
    trailer_mass_kg: float = math.nan


def find_capi_library() -> Path:
    env_lib = os.environ.get("TRUCK_DYNAMIC_MINCO_CAPI_LIB")
    if env_lib and Path(env_lib).is_file():
        return Path(env_lib)
    candidates = [
        REPO_ROOT / "build" / "libtruck_dynamic_minco_capi.so",
        REPO_ROOT / "build" / "libtruck_dynamic_minco_capi.dylib",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "libtruck_dynamic_minco_capi not found; build truck_dynamic_minco first "
        "or set TRUCK_DYNAMIC_MINCO_CAPI_LIB"
    )


class CModelBridge:
    """Zero-duplication Python wrapper calling the compiled C++17 core library."""

    def __init__(self, lib_path: Path | str | None = None) -> None:
        resolved = Path(lib_path) if lib_path is not None else find_capi_library()
        self._lib = ctypes.CDLL(str(resolved))

        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        self._lib.tdm_validate_parameter_file.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._lib.tdm_validate_parameter_file.restype = ctypes.c_int

        self._lib.tdm_simulate_trip.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_TdmParameterOverrides),
            c_dbl_p,
            c_dbl_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_size_t,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            ctypes.c_double,
            ctypes.POINTER(_TdmReplayOutput),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._lib.tdm_simulate_trip.restype = ctypes.c_int

        self._lib.tdm_check_trajectory_collision.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            ctypes.c_size_t,
            c_dbl_p,
            ctypes.c_size_t,
            c_dbl_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(_TdmCollisionSummary),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._lib.tdm_check_trajectory_collision.restype = ctypes.c_int

        self._lib.tdm_run_stage_a_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            c_dbl_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_size_t,
            c_dbl_p,
            ctypes.c_size_t,
            c_dbl_p,
            ctypes.c_int,
            ctypes.c_size_t,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            ctypes.POINTER(_TdmStageASummary),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._lib.tdm_run_stage_a_plan.restype = ctypes.c_int

    def validate_parameter_file(self, yaml_path: Path | str) -> tuple[bool, bool, str]:
        eligible = ctypes.c_int(0)
        err_buf = ctypes.create_string_buffer(512)
        rc = self._lib.tdm_validate_parameter_file(
            str(yaml_path).encode("utf-8"),
            ctypes.byref(eligible),
            err_buf,
            len(err_buf),
        )
        return rc == 0, bool(eligible.value), err_buf.value.decode("utf-8")

    def simulate_trip(
        self,
        yaml_path: Path | str,
        *,
        q0: np.ndarray,
        qdot0: np.ndarray,
        delta0_rad: float,
        fx0_n: float,
        time_sec: np.ndarray,
        delta_cmd_rad: np.ndarray,
        fx_cmd_n: np.ndarray,
        road_mu: np.ndarray | None = None,
        tire_mode: str = "fiala",
        enable_load_transfer: bool = True,
        enable_rolling_resistance: bool = True,
        overrides: ParameterOverrides | None = None,
        max_substep_dt_s: float = 0.005,
    ) -> dict[str, np.ndarray]:
        t_arr = np.ascontiguousarray(time_sec, dtype=np.float64)
        n = int(t_arr.shape[0])
        d_arr = np.ascontiguousarray(delta_cmd_rad, dtype=np.float64)
        f_arr = np.ascontiguousarray(fx_cmd_n, dtype=np.float64)
        q0_arr = np.ascontiguousarray(q0, dtype=np.float64)
        qdot0_arr = np.ascontiguousarray(qdot0, dtype=np.float64)

        mu_ptr = None
        mu_arr = None
        if road_mu is not None:
            mu_arr = np.ascontiguousarray(road_mu, dtype=np.float64)
            mu_ptr = mu_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        ov_ptr = None
        ov_struct = None
        if overrides is not None:
            ov_struct = _TdmParameterOverrides(
                overrides.tractor_front_c_alpha,
                overrides.tractor_drive_c_alpha,
                overrides.trailer_axle_c_alpha,
                overrides.tractor_yaw_inertia_kgm2,
                overrides.trailer_yaw_inertia_kgm2,
                overrides.steering_time_constant_s,
                overrides.trailer_mass_kg,
            )
            ov_ptr = ctypes.byref(ov_struct)

        keys = (
            "x1_m",
            "y1_m",
            "psi1_rad",
            "psi2_rad",
            "vx1_mps",
            "vy1_mps",
            "r1_radps",
            "r2_radps",
            "beta_rad",
            "delta_actual_rad",
            "max_friction_utilization",
            "max_abs_ltr",
        )
        bufs = {k: np.zeros(n, dtype=np.float64) for k in keys}
        out_struct = _TdmReplayOutput(
            **{k: bufs[k].ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for k in keys}
        )
        err_buf = ctypes.create_string_buffer(512)
        mode_int = 1 if tire_mode == "fiala" else 0

        rc = self._lib.tdm_simulate_trip(
            str(yaml_path).encode("utf-8"),
            mode_int,
            1 if enable_load_transfer else 0,
            1 if enable_rolling_resistance else 0,
            ov_ptr,
            q0_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            qdot0_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(delta0_rad),
            float(fx0_n),
            n,
            t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            f_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mu_ptr,
            float(max_substep_dt_s),
            ctypes.byref(out_struct),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(
                f"C++ tdm_simulate_trip failed (code={rc}): {err_buf.value.decode('utf-8')}"
            )
        return bufs

    def check_trajectory_collision(
        self,
        yaml_path: Path | str,
        *,
        x1_m: np.ndarray,
        y1_m: np.ndarray,
        psi1_rad: np.ndarray,
        psi2_rad: np.ndarray,
        circles_xyr: Sequence[tuple[float, float, float]] = (),
        road_xy_lr: Sequence[tuple[float, float, float, float]] = (),
        max_corner_step_m: float = 0.10,
        safety_margin_m: float = 0.0,
    ) -> dict[str, float | int | bool | str]:
        x1 = np.ascontiguousarray(x1_m, dtype=np.float64)
        y1 = np.ascontiguousarray(y1_m, dtype=np.float64)
        p1 = np.ascontiguousarray(psi1_rad, dtype=np.float64)
        p2 = np.ascontiguousarray(psi2_rad, dtype=np.float64)
        n = int(x1.size)

        c_arr = (
            np.ascontiguousarray(np.asarray(circles_xyr, dtype=np.float64).ravel())
            if len(circles_xyr) > 0
            else None
        )
        r_arr = (
            np.ascontiguousarray(np.asarray(road_xy_lr, dtype=np.float64).ravel())
            if len(road_xy_lr) > 0
            else None
        )

        summary = _TdmCollisionSummary()
        err_buf = ctypes.create_string_buffer(512)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        rc = self._lib.tdm_check_trajectory_collision(
            str(yaml_path).encode("utf-8"),
            n,
            x1.ctypes.data_as(c_dbl_p),
            y1.ctypes.data_as(c_dbl_p),
            p1.ctypes.data_as(c_dbl_p),
            p2.ctypes.data_as(c_dbl_p),
            len(circles_xyr),
            c_arr.ctypes.data_as(c_dbl_p) if c_arr is not None else None,
            len(road_xy_lr),
            r_arr.ctypes.data_as(c_dbl_p) if r_arr is not None else None,
            float(max_corner_step_m),
            float(safety_margin_m),
            ctypes.byref(summary),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(
                f"tdm_check_trajectory_collision failed: {err_buf.value.decode('utf-8')}"
            )
        verdict_map = {0: "PASS", 1: "FAIL", 2: "UNCERTAIN"}
        return {
            "verdict": verdict_map.get(summary.verdict, "FAIL"),
            "error_code": int(summary.error_code),
            "tractor_obstacle_clearance_m": float(summary.tractor_obstacle_clearance_m),
            "trailer_obstacle_clearance_m": float(summary.trailer_obstacle_clearance_m),
            "tractor_road_clearance_m": float(summary.tractor_road_clearance_m),
            "trailer_road_clearance_m": float(summary.trailer_road_clearance_m),
            "min_overall_clearance_m": float(summary.min_overall_clearance_m),
            "sweep_collision_detected": bool(summary.sweep_collision_detected),
            "detail": err_buf.value.decode("utf-8"),
        }

    def run_stage_a_plan(
        self,
        yaml_path: Path | str,
        *,
        waypoints_xy: Sequence[tuple[float, float]],
        start_yaw_rad: float,
        end_yaw_rad: float,
        start_speed_mps: float,
        road_speed_limit_mps: float,
        max_lat_accel_mps2: float = 2.5,
        road_mu: float = 0.80,
        circles_xyr: Sequence[tuple[float, float, float]] = (),
        road_xy_lr: Sequence[tuple[float, float, float, float]] = (),
        allow_provisional_prototype: bool = True,
        max_out_points: int = 2000,
    ) -> dict:
        wp_arr = np.ascontiguousarray(np.asarray(waypoints_xy, dtype=np.float64).ravel())
        c_arr = (
            np.ascontiguousarray(np.asarray(circles_xyr, dtype=np.float64).ravel())
            if len(circles_xyr) > 0
            else None
        )
        r_arr = (
            np.ascontiguousarray(np.asarray(road_xy_lr, dtype=np.float64).ravel())
            if len(road_xy_lr) > 0
            else None
        )

        keys = (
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
            "ax_mps2",
        )
        bufs = {k: np.zeros(max_out_points, dtype=np.float64) for k in keys}
        summary = _TdmStageASummary()
        err_buf = ctypes.create_string_buffer(512)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)

        rc = self._lib.tdm_run_stage_a_plan(
            str(yaml_path).encode("utf-8"),
            len(waypoints_xy),
            wp_arr.ctypes.data_as(c_dbl_p),
            float(start_yaw_rad),
            float(end_yaw_rad),
            float(start_speed_mps),
            float(road_speed_limit_mps),
            float(max_lat_accel_mps2),
            float(road_mu),
            len(circles_xyr),
            c_arr.ctypes.data_as(c_dbl_p) if c_arr is not None else None,
            len(road_xy_lr),
            r_arr.ctypes.data_as(c_dbl_p) if r_arr is not None else None,
            1 if allow_provisional_prototype else 0,
            max_out_points,
            *[bufs[k].ctypes.data_as(c_dbl_p) for k in keys],
            ctypes.byref(summary),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(
                f"tdm_run_stage_a_plan failed: {err_buf.value.decode('utf-8')}"
            )
        n = int(summary.num_traj_points)
        verdict_map = {0: "PASS", 1: "FAIL", 2: "UNCERTAIN"}
        return {
            "verdict": verdict_map.get(summary.verdict, "FAIL"),
            "error_code": int(summary.error_code),
            "attempts_used": int(summary.attempts_used),
            "total_duration_sec": float(summary.total_duration_sec),
            "max_tire_friction_utilization": float(summary.max_tire_friction_utilization),
            "max_abs_lateral_accel_mps2": float(summary.max_abs_lateral_accel_mps2),
            "max_abs_articulation_rad": float(summary.max_abs_articulation_rad),
            "max_abs_steering_rate_radps": float(summary.max_abs_steering_rate_radps),
            "max_load_transfer_ratio": float(summary.max_load_transfer_ratio),
            "min_obstacle_clearance_m": float(summary.min_obstacle_clearance_m),
            "min_road_clearance_m": float(summary.min_road_clearance_m),
            "trajectory": {k: bufs[k][:n].copy() for k in keys},
        }
