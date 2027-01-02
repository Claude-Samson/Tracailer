"""Open-loop C++ replay evaluator and G0 evidence pack generator (WP0.5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from identification.c_bridge import CModelBridge
from identification.data_pipeline import TripRecord, wrap_angle_array
from identification.parameter_estimator import IdentificationResult

REQUIRED_G0_MANEUVERS = (
    "straight_cruise",
    "straight_accel_brake",
    "steady_circle",
    "step_steer",
    "lane_change",
    "slalom_s_curve",
)


@dataclass(frozen=True)
class ChannelErrorStats:
    channel: str
    unit: str
    bias: float
    rmse: float
    p95_abs: float
    peak_abs: float
    peak_time_sec: float


@dataclass(frozen=True)
class TripReplayReport:
    trip_id: str
    maneuver_type: str
    payload_condition: str
    road_surface: str
    duration_s: float
    max_friction_utilization: float
    max_abs_ltr: float
    channel_stats: dict[str, ChannelErrorStats]


@dataclass(frozen=True)
class ValidationSuiteReport:
    parameter_yaml_path: str
    tire_mode: str
    hard_constraint_eligible: bool
    trip_reports: tuple[TripReplayReport, ...]
    aggregate_rmse: dict[str, float]
    covered_maneuvers: tuple[str, ...]
    missing_maneuvers: tuple[str, ...]


def _compute_channel_stats(
    channel: str, unit: str, time_sec: np.ndarray, err: np.ndarray
) -> ChannelErrorStats:
    abs_err = np.abs(err)
    peak_idx = int(np.argmax(abs_err))
    return ChannelErrorStats(
        channel=channel,
        unit=unit,
        bias=float(np.mean(err)),
        rmse=float(np.sqrt(np.mean(err * err))),
        p95_abs=float(np.percentile(abs_err, 95)),
        peak_abs=float(abs_err[peak_idx]),
        peak_time_sec=float(time_sec[peak_idx]),
    )


def evaluate_validation_trips(
    bridge: CModelBridge,
    parameter_yaml_path: Path | str,
    validation_trips: Sequence[TripRecord],
    *,
    all_dataset_maneuvers: Sequence[str] | None = None,
    tire_mode: str = "fiala",
) -> ValidationSuiteReport:
    ok, eligible, err_msg = bridge.validate_parameter_file(parameter_yaml_path)
    if not ok:
        raise ValueError(f"Invalid parameter file {parameter_yaml_path}: {err_msg}")

    reports: list[TripReplayReport] = []
    agg_sq: dict[str, list[np.ndarray]] = {
        "r1_radps": [],
        "r2_radps": [],
        "beta_rad": [],
        "vy1_mps": [],
        "vx1_mps": [],
        "delta_actual_rad": [],
        "pos_err_m": [],
    }

    for tr in validation_trips:
        q0, qdot0 = tr.initial_world_q_qdot()
        sim = bridge.simulate_trip(
            parameter_yaml_path,
            q0=q0,
            qdot0=qdot0,
            delta0_rad=float(tr.delta_actual_rad[0]),
            fx0_n=float(tr.fx_cmd_n[0]),
            time_sec=tr.time_sec,
            delta_cmd_rad=tr.delta_cmd_rad,
            fx_cmd_n=tr.fx_cmd_n,
            road_mu=tr.mu,
            tire_mode=tire_mode,
        )

        errs = {
            "r1_radps": ("rad/s", sim["r1_radps"] - tr.r1_radps),
            "r2_radps": ("rad/s", sim["r2_radps"] - tr.r2_radps),
            "beta_rad": ("rad", wrap_angle_array(sim["beta_rad"] - tr.beta_rad)),
            "vy1_mps": ("m/s", sim["vy1_mps"] - tr.vy1_mps),
            "vx1_mps": ("m/s", sim["vx1_mps"] - tr.vx1_mps),
            "delta_actual_rad": ("rad", sim["delta_actual_rad"] - tr.delta_actual_rad),
            "pos_err_m": (
                "m",
                np.hypot(sim["x1_m"] - tr.x1_m, sim["y1_m"] - tr.y1_m),
            ),
        }

        ch_stats: dict[str, ChannelErrorStats] = {}
        for ch, (unit, e) in errs.items():
            ch_stats[ch] = _compute_channel_stats(ch, unit, tr.time_sec, e)
            agg_sq[ch].append(e)

        reports.append(
            TripReplayReport(
                trip_id=tr.trip_id,
                maneuver_type=tr.maneuver_type,
                payload_condition=tr.payload_condition,
                road_surface=tr.road_surface,
                duration_s=float(tr.time_sec[-1] - tr.time_sec[0]),
                max_friction_utilization=float(np.max(sim["max_friction_utilization"])),
                max_abs_ltr=float(np.max(sim["max_abs_ltr"])),
                channel_stats=ch_stats,
            )
        )

    agg_rmse = {
        ch: float(np.sqrt(np.mean(np.concatenate(vals) ** 2)))
        for ch, vals in agg_sq.items()
    }
    covered_set = set(
        all_dataset_maneuvers
        if all_dataset_maneuvers is not None
        else [r.maneuver_type for r in reports]
    )
    covered = tuple(sorted(covered_set))
    missing = tuple(m for m in REQUIRED_G0_MANEUVERS if m not in covered_set)

    return ValidationSuiteReport(
        parameter_yaml_path=str(parameter_yaml_path),
        tire_mode=tire_mode,
        hard_constraint_eligible=eligible,
        trip_reports=tuple(reports),
        aggregate_rmse=agg_rmse,
        covered_maneuvers=covered,
        missing_maneuvers=missing,
    )


def generate_g0_evidence_markdown(
    *,
    dataset_label: str,
    is_synthetic_benchmark: bool,
    steering_res: IdentificationResult,
    lateral_res: IdentificationResult,
    baseline_val: ValidationSuiteReport,
    identified_val: ValidationSuiteReport,
) -> str:
    """Render a Chinese Markdown G0 evidence report matching 04_VALIDATION_PROTOCOL §9."""
    verdict = (
        "PROVISIONAL（仅完成合成真值闭环验证，尚未导入实车数据，不可签发实车 G0 PASS）"
        if is_synthetic_benchmark or not identified_val.hard_constraint_eligible
        else "READY_FOR_G0_REVIEW"
    )
    lines = [
        f"# WP0.5 参数辨识与 G0 验证证据报告（{dataset_label}）",
        "",
        f"- **当前门禁裁决**：`{verdict}`",
        f"- **轮胎模型**：`{identified_val.tire_mode}`",
        f"- **允许用于规划硬约束**：`{identified_val.hard_constraint_eligible}`",
        f"- **参数文件**：`{identified_val.parameter_yaml_path}`",
        "",
        "## 1. 参数辨识结果与 95% 置信区间",
        "",
        "| 参数 | 辨识值 | 标准差 (SE) | 95% 置信区间 | 单位 |",
        "| :--- | ---: | ---: | :--- | :--- |",
    ]
    for est in (*steering_res.estimates.values(), *lateral_res.estimates.values()):
        lines.append(
            f"| `{est.name}` | {est.value:.4f} | {est.std_error:.4f} | "
            f"[{est.ci95_low:.4f}, {est.ci95_high:.4f}] | {est.unit} |"
        )

    lines.extend(
        [
            "",
            "## 2. 独立验证集（完整行程切分）重放误差对比：辨识前 vs 辨识后",
            "",
            "| 通道 | 辨识前 RMSE | 辨识后 RMSE | 误差降幅 |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for ch in ("r1_radps", "r2_radps", "beta_rad", "vy1_mps", "delta_actual_rad", "pos_err_m"):
        b = baseline_val.aggregate_rmse[ch]
        a = identified_val.aggregate_rmse[ch]
        ratio = b / max(a, 1e-12)
        lines.append(f"| `{ch}` | {b:.5f} | {a:.5f} | {ratio:.2f}x |")

    lines.extend(
        [
            "",
            "## 3. 各验证行程峰值误差与发生时刻",
            "",
            "| 行程 ID | 工况 | r1 峰值误差 (时刻) | beta 峰值误差 (时刻) | 位置峰值误差 (时刻) | 最大摩擦利用率 | 最大 \\|LTR\\| |",
            "| :--- | :--- | :--- | :--- | :--- | ---: | ---: |",
        ]
    )
    for rep in identified_val.trip_reports:
        r1s = rep.channel_stats["r1_radps"]
        bs = rep.channel_stats["beta_rad"]
        ps = rep.channel_stats["pos_err_m"]
        lines.append(
            f"| `{rep.trip_id}` | `{rep.maneuver_type}` | "
            f"{r1s.peak_abs:.4f} rad/s @ {r1s.peak_time_sec:.2f}s | "
            f"{bs.peak_abs:.4f} rad @ {bs.peak_time_sec:.2f}s | "
            f"{ps.peak_abs:.3f} m @ {ps.peak_time_sec:.2f}s | "
            f"{rep.max_friction_utilization:.3f} | {rep.max_abs_ltr:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. 工况覆盖与未验证范围声明",
            "",
            f"- **已覆盖工况**：{', '.join(identified_val.covered_maneuvers)}",
            f"- **缺失工况**：{', '.join(identified_val.missing_maneuvers) if identified_val.missing_maneuvers else '无'}",
            "- **明确未验证范围**：尚未覆盖真实 49 t 实车称重/轴荷、空载与多载荷分布、低附着冰雪实车测试及真实挂车航向传感器延迟/噪声特性；相关参数当前严格标注为 `provisional`。",
            "",
        ]
    )
    return "\n".join(lines)
