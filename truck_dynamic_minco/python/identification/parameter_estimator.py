"""Two-stage WP0.5 parameter estimator directly fitting the compiled C++17 plant."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml
from scipy.optimize import least_squares

from identification.c_bridge import CModelBridge, ParameterOverrides
from identification.data_pipeline import TripRecord, wrap_angle_array


@dataclass(frozen=True)
class ParameterEstimate:
    name: str
    value: float
    std_error: float
    ci95_low: float
    ci95_high: float
    unit: str


@dataclass(frozen=True)
class IdentificationResult:
    estimates: dict[str, ParameterEstimate]
    correlation_matrix: np.ndarray
    parameter_names: tuple[str, ...]
    cost: float
    nfev: int
    success: bool
    message: str


def _covariance_from_jacobian(
    jac: np.ndarray, residuals: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m, p = jac.shape
    dof = max(1, m - p)
    s2 = float(np.dot(residuals, residuals)) / dof
    jtj = jac.T @ jac
    # Regularized pseudo-inverse for numerical safety if near-collinear.
    cov = s2 * np.linalg.pinv(jtj, rcond=1e-12)
    std = np.sqrt(np.maximum(0.0, np.diag(cov)))
    denom = np.outer(std, std)
    corr = np.where(denom > 0.0, cov / np.where(denom > 0.0, denom, 1.0), 0.0)
    np.fill_diagonal(corr, 1.0)
    return cov, std, corr


def identify_steering_actuator(
    bridge: CModelBridge,
    base_yaml_path: Path | str,
    trips: Sequence[TripRecord],
    *,
    initial_tau_s: float = 0.12,
    bounds_s: tuple[float, float] = (0.02, 0.80),
) -> IdentificationResult:
    """Stage 1: Identify steering first-order time constant tau_delta via C++ plant replay."""

    def residual_fn(theta: np.ndarray) -> np.ndarray:
        tau = float(theta[0])
        ov = ParameterOverrides(steering_time_constant_s=tau)
        res_chunks: list[np.ndarray] = []
        for tr in trips:
            q0, qdot0 = tr.initial_world_q_qdot()
            sim = bridge.simulate_trip(
                base_yaml_path,
                q0=q0,
                qdot0=qdot0,
                delta0_rad=float(tr.delta_actual_rad[0]),
                fx0_n=float(tr.fx_cmd_n[0]),
                time_sec=tr.time_sec,
                delta_cmd_rad=tr.delta_cmd_rad,
                fx_cmd_n=tr.fx_cmd_n,
                road_mu=tr.mu,
                tire_mode="linear",
                overrides=ov,
            )
            res_chunks.append(sim["delta_actual_rad"] - tr.delta_actual_rad)
        return np.concatenate(res_chunks)

    sol = least_squares(
        residual_fn,
        x0=np.array([initial_tau_s], dtype=np.float64),
        bounds=([bounds_s[0]], [bounds_s[1]]),
        method="trf",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    _, std, corr = _covariance_from_jacobian(sol.jac, sol.fun)
    val = float(sol.x[0])
    se = float(std[0])
    est = ParameterEstimate(
        name="steering_time_constant_s",
        value=val,
        std_error=se,
        ci95_low=val - 1.96 * se,
        ci95_high=val + 1.96 * se,
        unit="s",
    )
    return IdentificationResult(
        estimates={est.name: est},
        correlation_matrix=corr,
        parameter_names=(est.name,),
        cost=float(sol.cost),
        nfev=int(sol.nfev),
        success=bool(sol.success),
        message=str(sol.message),
    )


def identify_lateral_dynamics(
    bridge: CModelBridge,
    base_yaml_path: Path | str,
    trips: Sequence[TripRecord],
    *,
    steering_time_constant_s: float,
    tire_mode: str = "fiala",
    weights: dict[str, float] | None = None,
) -> IdentificationResult:
    """Stage 2: Identify [C_alpha_front, C_alpha_drive, C_alpha_trailer, I1z, I2z].

    Parameters are normalized internally by initial guess scale for well-conditioned
    trust-region reflective optimization against the exact compiled C++17 plant.
    """
    with Path(base_yaml_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = (
        "tractor_front_c_alpha",
        "tractor_drive_c_alpha",
        "trailer_axle_c_alpha",
        "tractor_yaw_inertia_kgm2",
        "trailer_yaw_inertia_kgm2",
    )
    units = ("N/rad", "N/rad", "N/rad", "kg*m^2", "kg*m^2")
    scale = np.array(
        [
            float(cfg["tires"]["tractor_front"]["cornering_stiffness_n_per_rad"]),
            float(cfg["tires"]["tractor_drive_group"]["cornering_stiffness_n_per_rad"]),
            float(cfg["tires"]["trailer_axle_group"]["cornering_stiffness_n_per_rad"]),
            float(cfg["mass_properties"]["tractor_yaw_inertia_kgm2"]),
            float(cfg["mass_properties"]["trailer_yaw_inertia_kgm2"]),
        ],
        dtype=np.float64,
    )

    # Measurement noise-normalized channel weights (1 / nominal sigma).
    w = weights or {
        "r1_radps": 1.0 / 0.005,
        "r2_radps": 1.0 / 0.005,
        "beta_rad": 1.0 / 0.005,
        "vy1_mps": 1.0 / 0.05,
    }

    def residual_fn(u: np.ndarray) -> np.ndarray:
        p = u * scale
        ov = ParameterOverrides(
            tractor_front_c_alpha=float(p[0]),
            tractor_drive_c_alpha=float(p[1]),
            trailer_axle_c_alpha=float(p[2]),
            tractor_yaw_inertia_kgm2=float(p[3]),
            trailer_yaw_inertia_kgm2=float(p[4]),
            steering_time_constant_s=float(steering_time_constant_s),
        )
        chunks: list[np.ndarray] = []
        for tr in trips:
            q0, qdot0 = tr.initial_world_q_qdot()
            sim = bridge.simulate_trip(
                base_yaml_path,
                q0=q0,
                qdot0=qdot0,
                delta0_rad=float(tr.delta_actual_rad[0]),
                fx0_n=float(tr.fx_cmd_n[0]),
                time_sec=tr.time_sec,
                delta_cmd_rad=tr.delta_cmd_rad,
                fx_cmd_n=tr.fx_cmd_n,
                road_mu=tr.mu,
                tire_mode=tire_mode,
                overrides=ov,
            )
            chunks.append(w["r1_radps"] * (sim["r1_radps"] - tr.r1_radps))
            chunks.append(w["r2_radps"] * (sim["r2_radps"] - tr.r2_radps))
            chunks.append(
                w["beta_rad"] * wrap_angle_array(sim["beta_rad"] - tr.beta_rad)
            )
            chunks.append(w["vy1_mps"] * (sim["vy1_mps"] - tr.vy1_mps))
        return np.concatenate(chunks)

    sol = least_squares(
        residual_fn,
        x0=np.ones(len(names), dtype=np.float64),
        bounds=(np.full(len(names), 0.25), np.full(len(names), 3.0)),
        method="trf",
        diff_step=1e-4,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=120,
    )

    # Rescale Jacobian back to physical SI units: J_phys = J_norm / scale
    jac_phys = sol.jac / scale[None, :]
    _, std_phys, corr = _covariance_from_jacobian(jac_phys, sol.fun)
    vals_phys = sol.x * scale

    estimates: dict[str, ParameterEstimate] = {}
    for idx, name in enumerate(names):
        v = float(vals_phys[idx])
        se = float(std_phys[idx])
        estimates[name] = ParameterEstimate(
            name=name,
            value=v,
            std_error=se,
            ci95_low=v - 1.96 * se,
            ci95_high=v + 1.96 * se,
            unit=units[idx],
        )

    return IdentificationResult(
        estimates=estimates,
        correlation_matrix=corr,
        parameter_names=names,
        cost=float(sol.cost),
        nfev=int(sol.nfev),
        success=bool(sol.success),
        message=str(sol.message),
    )


def export_identified_yaml(
    base_yaml_path: Path | str,
    output_yaml_path: Path | str,
    *,
    steering_res: IdentificationResult,
    lateral_res: IdentificationResult,
    parameter_set_id: str,
    source_documents: Sequence[str],
    calibration_version: str,
    status: str = "provisional",
    allow_for_hard_constraints: bool = False,
) -> Path:
    """Write a versioned YAML parameter file adhering to WP0.1 governance rules."""
    if status != "verified" and allow_for_hard_constraints:
        raise ValueError(
            "Governance violation: non-verified parameters cannot enable allow_for_hard_constraints"
        )
    with Path(base_yaml_path).open("r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))

    cfg["parameter_set_id"] = parameter_set_id
    cfg["source_revision"] = calibration_version

    cfg["actuators"]["steering"]["time_constant_s"] = round(
        steering_res.estimates["steering_time_constant_s"].value, 6
    )
    cfg["tires"]["tractor_front"]["cornering_stiffness_n_per_rad"] = round(
        lateral_res.estimates["tractor_front_c_alpha"].value, 3
    )
    cfg["tires"]["tractor_drive_group"]["cornering_stiffness_n_per_rad"] = round(
        lateral_res.estimates["tractor_drive_c_alpha"].value, 3
    )
    cfg["tires"]["trailer_axle_group"]["cornering_stiffness_n_per_rad"] = round(
        lateral_res.estimates["trailer_axle_c_alpha"].value, 3
    )
    cfg["mass_properties"]["tractor_yaw_inertia_kgm2"] = round(
        lateral_res.estimates["tractor_yaw_inertia_kgm2"].value, 3
    )
    cfg["mass_properties"]["trailer_yaw_inertia_kgm2"] = round(
        lateral_res.estimates["trailer_yaw_inertia_kgm2"].value, 3
    )

    unc_parts = []
    for est in (*steering_res.estimates.values(), *lateral_res.estimates.values()):
        rel_pct = (1.96 * est.std_error / max(abs(est.value), 1e-9)) * 100.0
        unc_parts.append(f"{est.name}=+/-{rel_pct:.2f}%(95%CI)")
    cfg["provenance"]["source_documents"] = list(source_documents)
    cfg["provenance"]["calibration_version"] = calibration_version
    cfg["provenance"]["uncertainty"] = "; ".join(unc_parts)
    cfg["provenance"]["status"] = status
    cfg["provenance"]["allow_for_hard_constraints"] = bool(allow_for_hard_constraints)

    out_path = Path(output_yaml_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out_path
