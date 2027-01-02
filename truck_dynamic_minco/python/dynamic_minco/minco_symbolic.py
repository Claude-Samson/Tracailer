"""WP2.1: Symbolic 4-DOF piecewise quintic MINCO Hermite parameterization & scaling.

Represents each segment q_i(tau) for tau in [0, T_i] as a unique C^2-continuous quintic
polynomial determined by endpoint states (q_i, qdot_i, qddot_i) and (q_{i+1}, qdot_{i+1}, qddot_{i+1}):
  - Guarantees exact C^0, C^1, C^2 continuity across all segment junctions by construction.
  - Yields a strictly block-banded sparse Jacobian/Hessian for IPOPT.
  - Evaluates exact analytical q, qdot, qddot, q^{(3)} at 4-point Gauss-Lobatto nodes
    u in {0, 0.5 - 1/(2*sqrt(5)), 0.5 + 1/(2*sqrt(5)), 1}.
  - Evaluates exact weighted jerk energy integral int_0^{T_i} ||q_i^{(3)}(tau)||_W^2 d tau.
  - Represents steering actuator state delta(tau) as a C^1-continuous piecewise cubic Hermite
    polynomial evaluated at Hermite-Simpson nodes u in {0, 0.5, 1}.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import casadi as ca
import numpy as np

# 4-point Gauss-Lobatto nodes on [0, 1] (interior nodes are roots of P_3'(2u-1)).
_INV_2SQRT5 = 1.0 / (2.0 * math.sqrt(5.0))
LOBATTO4_NODES: tuple[float, ...] = (0.0, 0.5 - _INV_2SQRT5, 0.5 + _INV_2SQRT5, 1.0)
LOBATTO4_INTERIOR_NODES: tuple[float, float] = (0.5 - _INV_2SQRT5, 0.5 + _INV_2SQRT5)
LOBATTO4_WEIGHTS: tuple[float, ...] = (1.0 / 12.0, 5.0 / 12.0, 5.0 / 12.0, 1.0 / 12.0)


@dataclass(frozen=True)
class VariableScaling:
    """Dimensionless scaling factors for well-conditioned IPOPT convergence."""

    q_scale: tuple[float, float, float, float] = (50.0, 10.0, 0.5, 0.5)
    qdot_scale: tuple[float, float, float, float] = (20.0, 3.0, 0.5, 0.5)
    qddot_scale: tuple[float, float, float, float] = (3.0, 3.0, 1.0, 1.0)
    delta_scale: float = 0.20
    delta_dot_scale: float = 0.45
    delta_cmd_scale: float = 0.20
    fx_scale: float = 80000.0
    duration_scale: float = 1.0


def quintic_hermite_coeffs(
    q0: ca.SX | ca.MX | np.ndarray,
    v0: ca.SX | ca.MX | np.ndarray,
    a0: ca.SX | ca.MX | np.ndarray,
    q1: ca.SX | ca.MX | np.ndarray,
    v1: ca.SX | ca.MX | np.ndarray,
    a1: ca.SX | ca.MX | np.ndarray,
    T: ca.SX | ca.MX | float,
) -> tuple:
    """Return ascending-power coefficients (c0, c1, c2, c3, c4, c5) on normalized u = tau / T in [0, 1].

    p(u) = c0 + c1*u + c2*u^2 + c3*u^3 + c4*u^4 + c5*u^5, where:
      p(0) = q0,  p'(0) = T*v0,  p''(0) = T^2*a0,
      p(1) = q1,  p'(1) = T*v1,  p''(1) = T^2*a1.
    Physical time derivatives are:
      dq/dt   = p'(u) / T,
      d2q/dt2 = p''(u) / T^2,
      d3q/dt3 = p'''(u) / T^3.
    """
    T2 = T * T
    c0 = q0
    c1 = T * v0
    c2 = 0.5 * T2 * a0

    dq = q1 - q0
    # Solve standard 3x3 Hermite boundary system at u = 1:
    #   c3 +   c4 +    c5 = dq - c1 - c2
    # 3*c3 + 4*c4 +  5*c5 = T*v1 - c1 - 2*c2
    # 6*c3 +12*c4 + 20*c5 = T^2*a1 - 2*c2
    r0 = dq - c1 - c2
    r1 = T * v1 - c1 - 2.0 * c2
    r2 = T2 * a1 - 2.0 * c2

    c3 = 10.0 * r0 - 4.0 * r1 + 0.5 * r2
    c4 = -15.0 * r0 + 7.0 * r1 - r2
    c5 = 6.0 * r0 - 3.0 * r1 + 0.5 * r2
    return (c0, c1, c2, c3, c4, c5)


def eval_quintic_hermite(coeffs: tuple, T: ca.SX | ca.MX | float, u: float) -> tuple:
    """Evaluate (q, qdot, qddot, qjerk) at normalized time u in [0, 1]."""
    c0, c1, c2, c3, c4, c5 = coeffs
    u2 = u * u
    u3 = u2 * u
    u4 = u2 * u2
    u5 = u4 * u

    q = c0 + c1 * u + c2 * u2 + c3 * u3 + c4 * u4 + c5 * u5
    dp = c1 + 2.0 * c2 * u + 3.0 * c3 * u2 + 4.0 * c4 * u3 + 5.0 * c5 * u4
    ddp = 2.0 * c2 + 6.0 * c3 * u + 12.0 * c4 * u2 + 20.0 * c5 * u3
    dddp = 6.0 * c3 + 24.0 * c4 * u + 60.0 * c5 * u2

    inv_T = 1.0 / T
    inv_T2 = inv_T * inv_T
    inv_T3 = inv_T2 * inv_T
    return q, dp * inv_T, ddp * inv_T2, dddp * inv_T3


def quintic_segment_jerk_energy(
    coeffs: tuple, T: ca.SX | ca.MX | float, weights: np.ndarray | ca.DM
) -> ca.SX | ca.MX | float:
    """Exact integral int_0^T q'''(tau)^T diag(weights) q'''(tau) d tau.

    Since q'''(tau) = (6 c3 + 24 c4 u + 60 c5 u^2) / T^3 and d tau = T du:
      J = (1 / T^5) * int_0^1 ||6 c3 + 24 c4 u + 60 c5 u^2||_W^2 du
        = (36 c3^T W c3 + 144 c3^T W c4 + 192 c4^T W c4
           + 240 c3^T W c5 + 720 c4^T W c5 + 720 c5^T W c5) / T^5.
    """
    _, _, _, c3, c4, c5 = coeffs
    w = weights
    if isinstance(c3, (ca.SX, ca.MX)):
        w_dm = ca.DM(w)
        def wdot(a, b):
            return ca.dot(a * w_dm, b)
    else:
        w_np = np.asarray(w, dtype=np.float64)
        def wdot(a, b):
            return float(np.dot(a * w_np, b))

    num = (
        36.0 * wdot(c3, c3)
        + 144.0 * wdot(c3, c4)
        + 192.0 * wdot(c4, c4)
        + 240.0 * wdot(c3, c5)
        + 720.0 * wdot(c4, c5)
        + 720.0 * wdot(c5, c5)
    )
    return num / (T**5)


def quintic_physical_descending_coeffs(coeffs: tuple, T: float) -> np.ndarray:
    """Convert normalized ascending (c0..c5) to C++ PolyTrajectory<Dim, 5> descending [tau^5..tau^0]."""
    c0, c1, c2, c3, c4, c5 = [np.asarray(c, dtype=np.float64) for c in coeffs]
    inv_T = 1.0 / T
    # Descending powers: [c5/T^5, c4/T^4, c3/T^3, c2/T^2, c1/T, c0]
    return np.column_stack(
        [
            c5 * (inv_T**5),
            c4 * (inv_T**4),
            c3 * (inv_T**3),
            c2 * (inv_T**2),
            c1 * inv_T,
            c0,
        ]
    )


def cubic_hermite_eval(
    y0: ca.SX | ca.MX | float,
    yd0: ca.SX | ca.MX | float,
    y1: ca.SX | ca.MX | float,
    yd1: ca.SX | ca.MX | float,
    T: ca.SX | ca.MX | float,
    u: float,
) -> tuple:
    """Evaluate C^1 cubic Hermite scalar spline (y, ydot) at normalized u in [0, 1]."""
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2

    dh00 = 6.0 * u2 - 6.0 * u
    dh10 = 3.0 * u2 - 4.0 * u + 1.0
    dh01 = -6.0 * u2 + 6.0 * u
    dh11 = 3.0 * u2 - 2.0 * u

    y = h00 * y0 + h10 * T * yd0 + h01 * y1 + h11 * T * yd1
    ydot = (dh00 * y0 + dh01 * y1) / T + dh10 * yd0 + dh11 * yd1
    return y, ydot
