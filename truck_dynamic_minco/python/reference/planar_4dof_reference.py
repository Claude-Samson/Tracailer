"""Independent Python reference implementations for WP0.3 4-DOF Planar Dynamics.

Provides TWO mathematically independent reference formulations to cross-check
the C++17 Planar4DofDynamics core library:
1. SymPyEulerLagrangeReference: directly differentiates total kinetic energy T(q, qdot)
   via Euler-Lagrange equations d/dt(dT/dqdot) - dT/dq = Q.
2. NewtonEulerTwoBodyReference: constructs the 6x6 constrained rigid-body Newton-Euler
   system for [X1_dd, Y1_dd, psi1_dd, psi2_dd, F_Hx, F_Hy]^T directly from individual
   tractor & trailer free-body diagrams without Lagrangian elimination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class ReferenceParams:
    m1: float
    m2: float
    I1: float
    I2: float
    l_h: float
    l_t: float
    x_front: float
    y_front: float
    x_drive: float
    y_drive: float
    x_trailer_axle: float
    y_trailer_axle: float

    @classmethod
    def from_yaml_dict(cls, cfg: dict) -> "ReferenceParams":
        g = cfg["geometry"]
        m = cfg["mass_properties"]
        return cls(
            m1=float(m["tractor_mass_kg"]),
            m2=float(m["trailer_mass_kg"]),
            I1=float(m["tractor_yaw_inertia_kgm2"]),
            I2=float(m["trailer_yaw_inertia_kgm2"]),
            l_h=float(g["tractor_cg_to_hitch_m"]),
            l_t=float(g["trailer_cg_to_hitch_m"]),
            x_front=float(g["tractor_front_axle"]["x_in_body_m"]),
            y_front=float(g["tractor_front_axle"]["y_in_body_m"]),
            x_drive=float(g["tractor_drive_axle_group"]["x_in_body_m"]),
            y_drive=float(g["tractor_drive_axle_group"]["y_in_body_m"]),
            x_trailer_axle=float(g["trailer_axle_group"]["x_in_body_m"]),
            y_trailer_axle=float(g["trailer_axle_group"]["y_in_body_m"]),
        )


@dataclass(frozen=True)
class PointForceSpec:
    body: str  # "tractor" or "trailer"
    point_body: np.ndarray  # shape (2,)
    force_world: np.ndarray  # shape (2,)


def _rot2d(psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _cross2d(r: np.ndarray, f: np.ndarray) -> float:
    return float(r[0] * f[1] - r[1] * f[0])


class SymPyEulerLagrangeReference:
    """Symbolic Euler-Lagrange derivation from total kinetic energy T(q, qdot)."""

    def __init__(self, params: ReferenceParams) -> None:
        self.params = params
        X1, Y1, psi1, psi2 = sp.symbols("X1 Y1 psi1 psi2", real=True)
        X1d, Y1d, psi1d, psi2d = sp.symbols("X1d Y1d psi1d psi2d", real=True)
        X1dd, Y1dd, psi1dd, psi2dd = sp.symbols("X1dd Y1dd psi1dd psi2dd", real=True)

        q = sp.Matrix([X1, Y1, psi1, psi2])
        qdot = sp.Matrix([X1d, Y1d, psi1d, psi2d])
        qddot = sp.Matrix([X1dd, Y1dd, psi1dd, psi2dd])

        m1 = sp.Float(params.m1)
        m2 = sp.Float(params.m2)
        I1 = sp.Float(params.I1)
        I2 = sp.Float(params.I2)
        l_h = sp.Float(params.l_h)
        l_t = sp.Float(params.l_t)

        e1 = sp.Matrix([sp.cos(psi1), sp.sin(psi1)])
        e2 = sp.Matrix([sp.cos(psi2), sp.sin(psi2)])

        p1 = sp.Matrix([X1, Y1])
        p2 = p1 - l_h * e1 - l_t * e2
        p1_dot = p1.jacobian(q) * qdot
        p2_dot = p2.jacobian(q) * qdot

        T = (
            sp.Rational(1, 2) * m1 * (p1_dot.T * p1_dot)[0]
            + sp.Rational(1, 2) * I1 * psi1d**2
            + sp.Rational(1, 2) * m2 * (p2_dot.T * p2_dot)[0]
            + sp.Rational(1, 2) * I2 * psi2d**2
        )

        # Euler-Lagrange: d/dt (dT/dqdot) - dT/dq = M(q)*qddot + h(q, qdot)
        dT_dqdot = sp.Matrix([sp.diff(T, v) for v in qdot])
        dT_dq = sp.Matrix([sp.diff(T, v) for v in q])
        M_sym = dT_dqdot.jacobian(qdot)
        # Time derivative of dT/dqdot = (d/dq)(dT/dqdot)*qdot + M*qddot
        h_sym = dT_dqdot.jacobian(q) * qdot - dT_dq

        self._M_fn = sp.lambdify((X1, Y1, psi1, psi2), M_sym, "numpy")
        self._h_fn = sp.lambdify((X1, Y1, psi1, psi2, X1d, Y1d, psi1d, psi2d), h_sym, "numpy")
        self._T_fn = sp.lambdify((X1, Y1, psi1, psi2, X1d, Y1d, psi1d, psi2d), T, "numpy")

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(self._M_fn(*q.tolist()), dtype=np.float64).reshape(4, 4)

    def coriolis_vector(self, q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
        return np.asarray(
            self._h_fn(*q.tolist(), *qdot.tolist()), dtype=np.float64
        ).reshape(4)

    def kinetic_energy(self, q: np.ndarray, qdot: np.ndarray) -> float:
        return float(self._T_fn(*q.tolist(), *qdot.tolist()))

    def forward_dynamics(self, q: np.ndarray, qdot: np.ndarray, Q: np.ndarray) -> np.ndarray:
        M = self.mass_matrix(q)
        h = self.coriolis_vector(q, qdot)
        return np.linalg.solve(M, Q - h)


class NewtonEulerTwoBodyReference:
    """Direct 2-body constrained Newton-Euler free-body solver (6x6 linear system).

    Unknown vector u = [X1_dd, Y1_dd, psi1_dd, psi2_dd, F_Hx, F_Hy]^T, where
    F_H = [F_Hx, F_Hy]^T is the internal fifth-wheel force exerted BY tractor ON trailer.

    Six independent rigid-body equations:
      (1-2) Tractor translation: m1 * a1 + F_H = sum F_{1,ext}
      (3)   Tractor yaw:         I1 * psi1_dd + (-l_h e1) x (-F_H) = sum (r_{1,i} x F_{1,i}) + tau1
            Note: (-l_h e1) x (-F_H) = (l_h e1) x F_H = l_h*(c1*F_Hy - s1*F_Hx)
            So moving F_H to LHS: I1 * psi1_dd - l_h*c1*F_Hy + l_h*s1*F_Hx = tau1_ext
      (4-5) Trailer translation: m2 * a2(a1, psi1_dd, psi2_dd) - F_H = sum F_{2,ext}
            where a2 = a1 - l_h e1' psi1_dd - l_t e2' psi2_dd + l_h e1 psi1_d^2 + l_t e2 psi2_d^2
      (6)   Trailer yaw:         I2 * psi2_dd - (l_t e2) x F_H = sum (r_{2,j} x F_{2,j}) + tau2
    """

    def __init__(self, params: ReferenceParams) -> None:
        self.params = params

    def solve(
        self,
        q: np.ndarray,
        qdot: np.ndarray,
        external_forces: Sequence[PointForceSpec],
        tau1_nm: float = 0.0,
        tau2_nm: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.params
        psi1, psi2 = float(q[2]), float(q[3])
        psi1d, psi2d = float(qdot[2]), float(qdot[3])
        c1, s1 = np.cos(psi1), np.sin(psi1)
        c2, s2 = np.cos(psi2), np.sin(psi2)
        R1, R2 = _rot2d(psi1), _rot2d(psi2)

        sum_f1 = np.zeros(2, dtype=np.float64)
        sum_f2 = np.zeros(2, dtype=np.float64)
        sum_tau1 = float(tau1_nm)
        sum_tau2 = float(tau2_nm)

        for spec in external_forces:
            if spec.body == "tractor":
                sum_f1 += spec.force_world
                r_world = R1 @ spec.point_body
                sum_tau1 += _cross2d(r_world, spec.force_world)
            elif spec.body == "trailer":
                sum_f2 += spec.force_world
                r_world = R2 @ spec.point_body
                sum_tau2 += _cross2d(r_world, spec.force_world)
            else:
                raise ValueError(f"Unknown body: {spec.body}")

        # Acceleration bias for trailer CG: a2 = a1 + [lh*s1, -lh*c1]*psi1dd + [lt*s2, -lt*c2]*psi2dd + bias
        a2_bias = np.array(
            [
                p.l_h * c1 * psi1d**2 + p.l_t * c2 * psi2d**2,
                p.l_h * s1 * psi1d**2 + p.l_t * s2 * psi2d**2,
            ],
            dtype=np.float64,
        )

        # Unknowns: [X1_dd, Y1_dd, psi1_dd, psi2_dd, F_Hx, F_Hy]
        A = np.zeros((6, 6), dtype=np.float64)
        b = np.zeros(6, dtype=np.float64)

        # Tractor translation: m1 * a1 + F_H = sum_f1
        A[0, 0] = p.m1
        A[0, 4] = 1.0
        b[0] = sum_f1[0]

        A[1, 1] = p.m1
        A[1, 5] = 1.0
        b[1] = sum_f1[1]

        # Tractor yaw: I1 * psi1_dd - ((-l_h e1) x (-F_H)) = sum_tau1
        # Wait: tractor free-body torque from hitch is r_H1 x (-F_H) = (-l_h e1) x (-F_H)
        # = +(l_h e1) x F_H = l_h * (c1 * F_Hy - s1 * F_Hx).
        # Equation: I1 * psi1_dd = sum_tau1 + l_h * (c1 * F_Hy - s1 * F_Hx)
        # => I1 * psi1_dd + l_h * s1 * F_Hx - l_h * c1 * F_Hy = sum_tau1
        A[2, 2] = p.I1
        A[2, 4] = p.l_h * s1
        A[2, 5] = -p.l_h * c1
        b[2] = sum_tau1

        # Trailer translation: m2 * a2 - F_H = sum_f2
        # m2 * (X1_dd + lh*s1*psi1_dd + lt*s2*psi2_dd) - F_Hx = sum_f2[0] - m2 * a2_bias[0]
        A[3, 0] = p.m2
        A[3, 2] = p.m2 * p.l_h * s1
        A[3, 3] = p.m2 * p.l_t * s2
        A[3, 4] = -1.0
        b[3] = sum_f2[0] - p.m2 * a2_bias[0]

        A[4, 1] = p.m2
        A[4, 2] = -p.m2 * p.l_h * c1
        A[4, 3] = -p.m2 * p.l_t * c2
        A[4, 5] = -1.0
        b[4] = sum_f2[1] - p.m2 * a2_bias[1]

        # Trailer yaw: I2 * psi2_dd = sum_tau2 + (l_t e2) x F_H
        # = sum_tau2 + l_t * (c2 * F_Hy - s2 * F_Hx)
        # => I2 * psi2_dd + l_t * s2 * F_Hx - l_t * c2 * F_Hy = sum_tau2
        A[5, 3] = p.I2
        A[5, 4] = p.l_t * s2
        A[5, 5] = -p.l_t * c2
        b[5] = sum_tau2

        sol = np.linalg.solve(A, b)
        qddot = sol[:4]
        hitch_force_on_trailer = sol[4:6]
        a2 = np.array(
            [
                qddot[0] + p.l_h * s1 * qddot[2] + p.l_t * s2 * qddot[3] + a2_bias[0],
                qddot[1] - p.l_h * c1 * qddot[2] - p.l_t * c2 * qddot[3] + a2_bias[1],
            ],
            dtype=np.float64,
        )
        return qddot, hitch_force_on_trailer, a2
