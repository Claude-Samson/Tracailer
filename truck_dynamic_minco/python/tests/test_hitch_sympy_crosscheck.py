"""Independent SymPy symbolic derivation & C++ cross-check for WP0.2 HitchKinematics."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config" / "provisional_heavy_truck_ref.yaml"


def _find_cli_binary() -> Path:
    env_bin = os.environ.get("HITCH_EVAL_CLI")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    default_bin = REPO_ROOT / "build" / "hitch_eval_cli"
    if default_bin.is_file():
        return default_bin
    raise FileNotFoundError(
        "hitch_eval_cli not found; build truck_dynamic_minco first or set HITCH_EVAL_CLI"
    )


def _build_sympy_reference(geom: dict):
    X1, Y1, psi1, psi2 = sp.symbols("X1 Y1 psi1 psi2", real=True)
    X1d, Y1d, psi1d, psi2d = sp.symbols("X1d Y1d psi1d psi2d", real=True)
    q = sp.Matrix([X1, Y1, psi1, psi2])
    qdot = sp.Matrix([X1d, Y1d, psi1d, psi2d])

    l_h = sp.Float(geom["tractor_cg_to_hitch_m"])
    l_t = sp.Float(geom["trailer_cg_to_hitch_m"])
    x_f = sp.Float(geom["tractor_front_axle"]["x_in_body_m"])
    y_f = sp.Float(geom["tractor_front_axle"]["y_in_body_m"])
    x_dr = sp.Float(geom["tractor_drive_axle_group"]["x_in_body_m"])
    y_dr = sp.Float(geom["tractor_drive_axle_group"]["y_in_body_m"])
    x_ta = sp.Float(geom["trailer_axle_group"]["x_in_body_m"])
    y_ta = sp.Float(geom["trailer_axle_group"]["y_in_body_m"])

    def R(psi):
        return sp.Matrix([[sp.cos(psi), -sp.sin(psi)], [sp.sin(psi), sp.cos(psi)]])

    def e(psi):
        return sp.Matrix([sp.cos(psi), sp.sin(psi)])

    p1 = sp.Matrix([X1, Y1])
    p_H = p1 - l_h * e(psi1)
    p2 = p_H - l_t * e(psi2)
    p_front = p1 + R(psi1) * sp.Matrix([x_f, y_f])
    p_drive = p1 + R(psi1) * sp.Matrix([x_dr, y_dr])
    p_trailer_axle = p2 + R(psi2) * sp.Matrix([x_ta, y_ta])

    J_H = p_H.jacobian(q)
    J_p2 = p2.jacobian(q)
    J_front = p_front.jacobian(q)
    J_drive = p_drive.jacobian(q)
    J_trailer_axle = p_trailer_axle.jacobian(q)

    p2_dot = J_p2 * qdot
    # (d J_p2 / dt) * qdot = d(J_p2 * qdot)/dq * qdot
    p2_bias = p2_dot.jacobian(q) * qdot

    args = (X1, Y1, psi1, psi2, X1d, Y1d, psi1d, psi2d)
    exprs = {
        "p_H": p_H,
        "p2": p2,
        "p_front": p_front,
        "p_drive": p_drive,
        "p_trailer_axle": p_trailer_axle,
        "p2_dot": p2_dot,
        "p2_bias": p2_bias,
        "J_H": J_H,
        "J_p2": J_p2,
        "J_front": J_front,
        "J_drive": J_drive,
        "J_trailer_axle": J_trailer_axle,
    }
    return {k: sp.lambdify(args, v, "numpy") for k, v in exprs.items()}


def _run_cpp_eval(cli_bin: Path, q_vals: np.ndarray, qdot_vals: np.ndarray) -> dict[str, np.ndarray]:
    cmd = [
        str(cli_bin),
        str(CONFIG_PATH),
        *[f"{x:.17g}" for x in q_vals],
        *[f"{x:.17g}" for x in qdot_vals],
    ]
    out = subprocess.check_output(cmd, text=True)
    parsed: dict[str, np.ndarray] = {}
    for line in out.strip().splitlines():
        parts = line.split()
        key = parts[0]
        vals = np.array([float(x) for x in parts[1:]], dtype=np.float64)
        parsed[key] = vals.reshape(2, 4) if key.startswith("J_") else vals
    return parsed


@pytest.mark.parametrize("seed", [7, 42, 123, 2026])
def test_cpp_hitch_kinematics_matches_sympy_reference(seed: int):
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sym_fns = _build_sympy_reference(cfg["geometry"])
    cli_bin = _find_cli_binary()

    rng = np.random.default_rng(seed)
    for _ in range(10):
        q = np.array(
            [
                rng.uniform(-200.0, 200.0),
                rng.uniform(-200.0, 200.0),
                rng.uniform(-3.0 * np.pi, 3.0 * np.pi),
                rng.uniform(-3.0 * np.pi, 3.0 * np.pi),
            ],
            dtype=np.float64,
        )
        qdot = np.array(
            [
                rng.uniform(-25.0, 25.0),
                rng.uniform(-5.0, 5.0),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
            ],
            dtype=np.float64,
        )
        cpp_out = _run_cpp_eval(cli_bin, q, qdot)
        args = (*q.tolist(), *qdot.tolist())

        for key, fn in sym_fns.items():
            ref = np.asarray(fn(*args), dtype=np.float64).reshape(cpp_out[key].shape)
            err = np.max(np.abs(cpp_out[key] - ref))
            assert err < 1e-12, f"Mismatch on {key}: max_err={err}"
