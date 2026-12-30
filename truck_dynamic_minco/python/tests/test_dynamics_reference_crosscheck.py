"""Cross-check C++ Planar4DofDynamics against BOTH SymPy Euler-Lagrange and 2-body Newton-Euler."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from reference.planar_4dof_reference import (  # noqa: E402
    NewtonEulerTwoBodyReference,
    PointForceSpec,
    ReferenceParams,
    SymPyEulerLagrangeReference,
)

CONFIG_PATH = REPO_ROOT / "config" / "provisional_heavy_truck_ref.yaml"


def _find_cli_binary() -> Path:
    env_bin = os.environ.get("DYNAMICS_EVAL_CLI")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    default_bin = REPO_ROOT / "build" / "dynamics_eval_cli"
    if default_bin.is_file():
        return default_bin
    raise FileNotFoundError(
        "dynamics_eval_cli not found; build truck_dynamic_minco first or set DYNAMICS_EVAL_CLI"
    )


def _rot2d(psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _run_cpp_dynamics(
    cli_bin: Path,
    q: np.ndarray,
    qdot: np.ndarray,
    delta: float,
    f_front_w: np.ndarray,
    f_drive_w: np.ndarray,
    f_trailer_w: np.ndarray,
    tau1: float,
    tau2: float,
) -> dict[str, np.ndarray | float]:
    args = [
        str(cli_bin),
        str(CONFIG_PATH),
        *[f"{x:.17g}" for x in q],
        *[f"{x:.17g}" for x in qdot],
        f"{delta:.17g}",
        f"{f_front_w[0]:.17g}",
        f"{f_front_w[1]:.17g}",
        f"{f_drive_w[0]:.17g}",
        f"{f_drive_w[1]:.17g}",
        f"{f_trailer_w[0]:.17g}",
        f"{f_trailer_w[1]:.17g}",
        f"{tau1:.17g}",
        f"{tau2:.17g}",
    ]
    out = subprocess.check_output(args, text=True)
    parsed: dict[str, np.ndarray | float] = {}
    for line in out.strip().splitlines():
        parts = line.split()
        key = parts[0]
        vals = np.array([float(v) for v in parts[1:]], dtype=np.float64)
        if key == "M":
            parsed[key] = vals.reshape(4, 4)
        elif key == "T":
            parsed[key] = float(vals[0])
        else:
            parsed[key] = vals
    return parsed


@pytest.mark.parametrize("seed", [11, 42, 99, 2026])
def test_cpp_dynamics_matches_sympy_lagrangian_and_newton_euler(seed: int):
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    params = ReferenceParams.from_yaml_dict(cfg)
    sym_ref = SymPyEulerLagrangeReference(params)
    ne_ref = NewtonEulerTwoBodyReference(params)
    cli_bin = _find_cli_binary()

    rng = np.random.default_rng(seed)
    for _ in range(10):
        q = np.array(
            [
                rng.uniform(-100.0, 100.0),
                rng.uniform(-100.0, 100.0),
                rng.uniform(-3.0 * np.pi, 3.0 * np.pi),
                rng.uniform(-3.0 * np.pi, 3.0 * np.pi),
            ],
            dtype=np.float64,
        )
        qdot = np.array(
            [
                rng.uniform(-25.0, 25.0),
                rng.uniform(-5.0, 5.0),
                rng.uniform(-0.8, 0.8),
                rng.uniform(-0.8, 0.8),
            ],
            dtype=np.float64,
        )
        delta = float(rng.uniform(-0.5, 0.5))
        f_front_w = rng.uniform(-30000.0, 30000.0, size=2)
        f_drive_w = rng.uniform(-50000.0, 50000.0, size=2)
        f_trailer_w = rng.uniform(-50000.0, 50000.0, size=2)
        tau1 = float(rng.uniform(-10000.0, 10000.0))
        tau2 = float(rng.uniform(-10000.0, 10000.0))

        cpp = _run_cpp_dynamics(
            cli_bin, q, qdot, delta, f_front_w, f_drive_w, f_trailer_w, tau1, tau2
        )

        # 1. Cross-check M(q), h(q, qdot), T(q, qdot), and qddot against SymPy Euler-Lagrange
        # Use scale-normalized relative tolerances (M_33 ~ 1.53e6 kg*m^2 -> 1 ULP = 2.33e-10).
        M_sym = sym_ref.mass_matrix(q)
        h_sym = sym_ref.coriolis_vector(q, qdot)
        T_sym = sym_ref.kinetic_energy(q, qdot)
        qddot_sym = sym_ref.forward_dynamics(q, qdot, cpp["Q"])

        assert np.max(np.abs(cpp["M"] - M_sym)) / max(1.0, np.max(np.abs(M_sym))) < 1e-14
        assert np.max(np.abs(cpp["h"] - h_sym)) / max(1.0, np.max(np.abs(h_sym))) < 1e-13
        assert abs(cpp["T"] - T_sym) / max(1.0, abs(T_sym)) < 1e-14
        assert np.max(np.abs(cpp["qddot"] - qddot_sym)) / max(1.0, np.max(np.abs(qddot_sym))) < 1e-12

        # 2. Cross-check qddot, F_H, and a2 against completely independent 6x6 Newton-Euler solver
        psi1, psi2 = float(q[2]), float(q[3])
        ext_specs = [
            PointForceSpec(
                body="tractor",
                point_body=np.array([params.x_front, params.y_front]),
                force_world=_rot2d(psi1 + delta) @ f_front_w,
            ),
            PointForceSpec(
                body="tractor",
                point_body=np.array([params.x_drive, params.y_drive]),
                force_world=_rot2d(psi1) @ f_drive_w,
            ),
            PointForceSpec(
                body="trailer",
                point_body=np.array([params.x_trailer_axle, params.y_trailer_axle]),
                force_world=_rot2d(psi2) @ f_trailer_w,
            ),
        ]
        qddot_ne, fh_ne, a2_ne = ne_ref.solve(q, qdot, ext_specs, tau1, tau2)

        assert np.max(np.abs(cpp["qddot"] - qddot_ne)) / max(1.0, np.max(np.abs(qddot_ne))) < 1e-12
        assert np.max(np.abs(cpp["F_H"] - fh_ne)) / max(1.0, np.max(np.abs(fh_ne))) < 1e-12
        assert np.max(np.abs(cpp["a2"] - a2_ne)) / max(1.0, np.max(np.abs(a2_ne))) < 1e-12
