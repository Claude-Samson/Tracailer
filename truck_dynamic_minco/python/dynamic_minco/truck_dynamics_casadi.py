"""WP2.2: CasADi symbolic 4-DOF articulated truck dynamics, smooth Fiala tire, load transfer & collocation.

Implements the exact physics of the P0 C++17 ArticulatedTruckModel in smooth, AD-friendly
CasADi SX expressions so IPOPT receives exact analytical first and second derivatives:
  - Fifth-wheel constraint & contact point Jacobians (tractor front/drive, trailer axle)
  - 4-DOF Lagrangian mass matrix M(q) and Coriolis/centrifugal vector h(q, qdot)
  - Smooth low-speed stabilized slip angle alpha_i
  - Smooth C^1 saturating Fiala nonlinear brush tire with combined Fx-Fy friction circle
  - Quasi-static longitudinal/lateral normal load transfer & screening LTR
  - First-order steering actuator dynamics tau_delta * delta_dot = delta_cmd - delta
  - 4-point Gauss-Lobatto collocation residual builder for piecewise quintic MINCO trajectories
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import casadi as ca
import numpy as np
import yaml

from dynamic_minco.minco_symbolic import (
    LOBATTO4_INTERIOR_NODES,
    cubic_hermite_eval,
    eval_quintic_hermite,
    quintic_hermite_coeffs,
)

G_STD = 9.80665


@dataclass(frozen=True)
class TruckCasadiParams:
    # Geometry
    l_h: float
    l_t: float
    wheelbase: float
    x_front: float
    y_front: float
    x_drive: float
    y_drive: float
    x_trailer_axle: float
    y_trailer_axle: float
    track_front: float
    track_drive: float
    track_trailer: float
    fz0_front: float
    fz0_drive: float
    fz0_trailer: float
    tractor_polygon: np.ndarray  # shape (K1, 2)
    trailer_polygon: np.ndarray  # shape (K2, 2)

    # Mass & inertia
    m1: float
    m2: float
    I1: float
    I2: float
    h_cg1: float
    h_cg2: float

    # Tires
    v_eps: float
    c_alpha_front: float
    c_alpha_drive: float
    c_alpha_trailer: float
    rr_front: float
    rr_drive: float
    rr_trailer: float
    max_drive_axle_n: float
    max_brake_front_n: float
    max_brake_drive_n: float
    max_brake_trailer_n: float

    # Actuators
    tau_delta: float
    max_steer_rad: float
    max_steer_rate_radps: float
    max_total_drive_n: float
    max_total_brake_n: float
    max_force_rate_nps: float
    brake_dist_front: float
    brake_dist_drive: float
    brake_dist_trailer: float

    # Default road
    mu_default: float

    @classmethod
    def from_yaml(cls, yaml_path: Path | str) -> "TruckCasadiParams":
        with Path(yaml_path).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        g = cfg["geometry"]
        m = cfg["mass_properties"]
        t = cfg["tires"]
        s = cfg["actuators"]["steering"]
        lon = cfg["actuators"]["longitudinal"]
        return cls(
            l_h=float(g["tractor_cg_to_hitch_m"]),
            l_t=float(g["trailer_cg_to_hitch_m"]),
            wheelbase=float(g["tractor_wheelbase_m"]),
            x_front=float(g["tractor_front_axle"]["x_in_body_m"]),
            y_front=float(g["tractor_front_axle"]["y_in_body_m"]),
            x_drive=float(g["tractor_drive_axle_group"]["x_in_body_m"]),
            y_drive=float(g["tractor_drive_axle_group"]["y_in_body_m"]),
            x_trailer_axle=float(g["trailer_axle_group"]["x_in_body_m"]),
            y_trailer_axle=float(g["trailer_axle_group"]["y_in_body_m"]),
            track_front=float(g["tractor_front_axle"]["track_width_m"]),
            track_drive=float(g["tractor_drive_axle_group"]["track_width_m"]),
            track_trailer=float(g["trailer_axle_group"]["track_width_m"]),
            fz0_front=float(g["tractor_front_axle"]["static_normal_load_n"]),
            fz0_drive=float(g["tractor_drive_axle_group"]["static_normal_load_n"]),
            fz0_trailer=float(g["trailer_axle_group"]["static_normal_load_n"]),
            tractor_polygon=np.asarray(g["tractor_body_polygon_m"], dtype=np.float64),
            trailer_polygon=np.asarray(g["trailer_body_polygon_m"], dtype=np.float64),
            m1=float(m["tractor_mass_kg"]),
            m2=float(m["trailer_mass_kg"]),
            I1=float(m["tractor_yaw_inertia_kgm2"]),
            I2=float(m["trailer_yaw_inertia_kgm2"]),
            h_cg1=float(m["tractor_cg_height_m"]),
            h_cg2=float(m["trailer_cg_height_m"]),
            v_eps=float(t["low_speed_vx_eps_mps"]),
            c_alpha_front=float(t["tractor_front"]["cornering_stiffness_n_per_rad"]),
            c_alpha_drive=float(t["tractor_drive_group"]["cornering_stiffness_n_per_rad"]),
            c_alpha_trailer=float(t["trailer_axle_group"]["cornering_stiffness_n_per_rad"]),
            rr_front=float(t["tractor_front"]["rolling_resistance_coeff"]),
            rr_drive=float(t["tractor_drive_group"]["rolling_resistance_coeff"]),
            rr_trailer=float(t["trailer_axle_group"]["rolling_resistance_coeff"]),
            max_drive_axle_n=float(t["tractor_drive_group"]["max_drive_force_n"]),
            max_brake_front_n=float(t["tractor_front"]["max_brake_force_n"]),
            max_brake_drive_n=float(t["tractor_drive_group"]["max_brake_force_n"]),
            max_brake_trailer_n=float(t["trailer_axle_group"]["max_brake_force_n"]),
            tau_delta=float(s["time_constant_s"]),
            max_steer_rad=float(s["max_steer_angle_rad"]),
            max_steer_rate_radps=float(s["max_steer_rate_radps"]),
            max_total_drive_n=float(lon["max_total_drive_force_n"]),
            max_total_brake_n=float(lon["max_total_brake_force_n"]),
            max_force_rate_nps=float(lon["max_force_rate_nps"]),
            brake_dist_front=float(lon["brake_dist_tractor_front"]),
            brake_dist_drive=float(lon["brake_dist_tractor_drive"]),
            brake_dist_trailer=float(lon["brake_dist_trailer_axle"]),
            mu_default=float(cfg["road"]["friction_estimate"]),
        )


def _rot2d(psi: ca.SX) -> ca.SX:
    c = ca.cos(psi)
    s = ca.sin(psi)
    return ca.vertcat(ca.horzcat(c, -s), ca.horzcat(s, c))


def _drot2d(psi: ca.SX) -> ca.SX:
    c = ca.cos(psi)
    s = ca.sin(psi)
    return ca.vertcat(ca.horzcat(-s, -c), ca.horzcat(c, -s))


def _smooth_abs(x: ca.SX, eps: float = 1e-6) -> ca.SX:
    return ca.sqrt(x * x + eps * eps)


def _smooth_pos(x: ca.SX, eps: float = 1e-3) -> ca.SX:
    # Smooth approximation of max(x, 0) = 0.5 * (x + sqrt(x^2 + eps^2))
    return 0.5 * (x + ca.sqrt(x * x + eps * eps))


class CasadiTruckDynamics:
    """Symbolic CasADi 4-DOF articulated truck dynamics & collocation residual builder."""

    def __init__(
        self,
        params: TruckCasadiParams,
        *,
        tire_mode: str = "fiala",
        enable_load_transfer: bool = True,
        enable_rolling_resistance: bool = True,
    ) -> None:
        self.params = params
        self.tire_mode = tire_mode
        self.enable_load_transfer = enable_load_transfer
        self.enable_rolling_resistance = enable_rolling_resistance
        self._build_symbolic_functions()

    def _smooth_fiala_fy(
        self, alpha: ca.SX, fx_n: ca.SX, fz_n: ca.SX, mu: ca.SX, c_alpha: float
    ) -> tuple[ca.SX, ca.SX, ca.SX]:
        f_max = mu * ca.fmax(fz_n, 1.0)
        fy_max = ca.sqrt(ca.fmax(1.0, f_max * f_max - fx_n * fx_n))
        if self.tire_mode == "linear":
            fy = c_alpha * alpha
            util_sq = (fx_n * fx_n + fy * fy) / (f_max * f_max)
            return fx_n, fy, util_sq

        # C^1-smooth Fiala brush model matching C++ FialaTireModel exactly in smooth interior.
        alpha_c = ca.fmax(-1.4, ca.fmin(1.4, alpha))
        z = ca.tan(alpha_c)
        abs_z = _smooth_abs(z, 1e-7)
        z_sl = (3.0 * fy_max) / c_alpha
        ratio = (c_alpha * abs_z) / (3.0 * fy_max)
        fy_elastic = c_alpha * z * (1.0 - ratio + (1.0 / 3.0) * ratio * ratio)
        fy_sat = ca.sign(z) * fy_max
        fy = ca.if_else(abs_z < z_sl, fy_elastic, fy_sat)
        util_sq = (fx_n * fx_n + fy * fy) / (f_max * f_max)
        return fx_n, fy, util_sq

    def _build_symbolic_functions(self) -> None:
        p = self.params
        q = ca.SX.sym("q", 4)
        qdot = ca.SX.sym("qdot", 4)
        qddot = ca.SX.sym("qddot", 4)
        delta = ca.SX.sym("delta")
        fx_total = ca.SX.sym("fx_total")
        mu = ca.SX.sym("mu")

        psi1 = q[2]
        psi2 = q[3]
        psi1d = qdot[2]
        psi2d = qdot[3]
        c1, s1 = ca.cos(psi1), ca.sin(psi1)
        c2, s2 = ca.cos(psi2), ca.sin(psi2)
        R1 = _rot2d(psi1)
        R2 = _rot2d(psi2)
        dR1 = _drot2d(psi1)
        dR2 = _drot2d(psi2)

        # Fifth-wheel kinematics & Jacobians
        J_p2 = ca.vertcat(
            ca.horzcat(1.0, 0.0, p.l_h * s1, p.l_t * s2),
            ca.horzcat(0.0, 1.0, -p.l_h * c1, -p.l_t * c2),
        )
        a2_bias = ca.vertcat(
            p.l_h * c1 * psi1d * psi1d + p.l_t * c2 * psi2d * psi2d,
            p.l_h * s1 * psi1d * psi1d + p.l_t * s2 * psi2d * psi2d,
        )

        # Axle contact Jacobians (2x4)
        r_f = ca.DM([p.x_front, p.y_front])
        r_d = ca.DM([p.x_drive, p.y_drive])
        r_t = ca.DM([p.x_trailer_axle, p.y_trailer_axle])

        dR1_rf = dR1 @ r_f
        dR1_rd = dR1 @ r_d
        dR2_rt = dR2 @ r_t

        J_front = ca.vertcat(
            ca.horzcat(1.0, 0.0, dR1_rf[0], 0.0),
            ca.horzcat(0.0, 1.0, dR1_rf[1], 0.0),
        )
        J_drive = ca.vertcat(
            ca.horzcat(1.0, 0.0, dR1_rd[0], 0.0),
            ca.horzcat(0.0, 1.0, dR1_rd[1], 0.0),
        )
        J_trailer = ca.vertcat(
            ca.horzcat(1.0, 0.0, p.l_h * s1, p.l_t * s2 + dR2_rt[0]),
            ca.horzcat(0.0, 1.0, -p.l_h * c1, -p.l_t * c2 + dR2_rt[1]),
        )

        # Mass matrix M(q) and Coriolis vector h(q, qdot)
        m_tot = p.m1 + p.m2
        cos_beta = ca.cos(psi1 - psi2)
        sin_beta = ca.sin(psi1 - psi2)
        M = ca.vertcat(
            ca.horzcat(m_tot, 0.0, p.m2 * p.l_h * s1, p.m2 * p.l_t * s2),
            ca.horzcat(0.0, m_tot, -p.m2 * p.l_h * c1, -p.m2 * p.l_t * c2),
            ca.horzcat(
                p.m2 * p.l_h * s1,
                -p.m2 * p.l_h * c1,
                p.I1 + p.m2 * p.l_h * p.l_h,
                p.m2 * p.l_h * p.l_t * cos_beta,
            ),
            ca.horzcat(
                p.m2 * p.l_t * s2,
                -p.m2 * p.l_t * c2,
                p.m2 * p.l_h * p.l_t * cos_beta,
                p.I2 + p.m2 * p.l_t * p.l_t,
            ),
        )
        h = ca.vertcat(
            p.m2 * (p.l_h * c1 * psi1d * psi1d + p.l_t * c2 * psi2d * psi2d),
            p.m2 * (p.l_h * s1 * psi1d * psi1d + p.l_t * s2 * psi2d * psi2d),
            p.m2 * p.l_h * p.l_t * sin_beta * psi2d * psi2d,
            -p.m2 * p.l_h * p.l_t * sin_beta * psi1d * psi1d,
        )

        # Body-frame accelerations directly from (q, qdot, qddot) -> exact simultaneous load transfer!
        a1_world = qddot[0:2]
        a2_world = J_p2 @ qddot + a2_bias
        a1_body = R1.T @ a1_world
        a2_body = R2.T @ a2_world
        ax1, ay1 = a1_body[0], a1_body[1]
        ax2, ay2 = a2_body[0], a2_body[1]

        if self.enable_load_transfer:
            L1 = p.wheelbase
            L2 = p.l_t - p.x_trailer_axle
            gamma_f = (-p.l_h - p.x_drive) / L1
            gamma_r = 1.0 - gamma_f
            dfz1 = (p.m1 * ax1 * p.h_cg1) / L1
            dfz2 = (p.m2 * ax2 * p.h_cg2) / L2
            fz_front = p.fz0_front - dfz1 - gamma_f * dfz2
            fz_drive = p.fz0_drive + dfz1 - gamma_r * dfz2
            fz_trailer = p.fz0_trailer + dfz2
        else:
            fz_front = ca.SX(p.fz0_front)
            fz_drive = ca.SX(p.fz0_drive)
            fz_trailer = ca.SX(p.fz0_trailer)

        ltr_front = (2.0 * ay1 * p.h_cg1) / (G_STD * p.track_front)
        ltr_drive = (2.0 * ay1 * p.h_cg1) / (G_STD * p.track_drive)
        ltr_trailer = (2.0 * ay2 * p.h_cg2) / (G_STD * p.track_trailer)

        # Smooth longitudinal drive/brake allocation across the 3 axle groups
        # Drive (>=0) -> tractor drive axle; Brake (<0) -> distributed across all 3 axles
        fx_drive_pos = _smooth_pos(fx_total, eps=10.0)
        fx_brake_mag = _smooth_pos(-fx_total, eps=10.0)
        fx_f_alloc = -p.brake_dist_front * fx_brake_mag
        fx_d_alloc = fx_drive_pos - p.brake_dist_drive * fx_brake_mag
        fx_t_alloc = -p.brake_dist_trailer * fx_brake_mag

        # Wheel-frame contact velocities & stabilized slip angles
        v_f_w = _rot2d(psi1 + delta).T @ (J_front @ qdot)
        v_d_w = R1.T @ (J_drive @ qdot)
        v_t_w = R2.T @ (J_trailer @ qdot)

        def slip_angle(vw: ca.SX) -> ca.SX:
            # Smoothly matches max(|vx|, v_eps) cleanly for highway & low speeds
            vx_eff = ca.fmax(_smooth_abs(vw[0], 1e-6), p.v_eps)
            return -ca.atan2(vw[1], vx_eff)

        alpha_f = slip_angle(v_f_w)
        alpha_d = slip_angle(v_d_w)
        alpha_t = slip_angle(v_t_w)

        if self.enable_rolling_resistance:
            rr_f = -p.rr_front * ca.fmax(fz_front, 0.0) * ca.tanh(v_f_w[0] / p.v_eps)
            rr_d = -p.rr_drive * ca.fmax(fz_drive, 0.0) * ca.tanh(v_d_w[0] / p.v_eps)
            rr_t = -p.rr_trailer * ca.fmax(fz_trailer, 0.0) * ca.tanh(v_t_w[0] / p.v_eps)
        else:
            rr_f = rr_d = rr_t = 0.0

        fxf, fyf, util_sq_f = self._smooth_fiala_fy(
            alpha_f, fx_f_alloc + rr_f, fz_front, mu, p.c_alpha_front
        )
        fxd, fyd, util_sq_d = self._smooth_fiala_fy(
            alpha_d, fx_d_alloc + rr_d, fz_drive, mu, p.c_alpha_drive
        )
        fxt, fyt, util_sq_t = self._smooth_fiala_fy(
            alpha_t, fx_t_alloc + rr_t, fz_trailer, mu, p.c_alpha_trailer
        )

        # Rotate wheel forces to world frame and map to generalized forces Q = sum J_i^T F_i
        F_f_world = _rot2d(psi1 + delta) @ ca.vertcat(fxf, fyf)
        F_d_world = R1 @ ca.vertcat(fxd, fyd)
        F_t_world = R2 @ ca.vertcat(fxt, fyt)

        Q = J_front.T @ F_f_world + J_drive.T @ F_d_world + J_trailer.T @ F_t_world
        residual = M @ qddot + h - Q

        # Export reusable compiled CasADi functions
        self.mass_matrix_fn = ca.Function("M_fn", [q], [M])
        self.coriolis_fn = ca.Function("h_fn", [q, qdot], [h])
        self.generalized_force_fn = ca.Function(
            "Q_fn", [q, qdot, qddot, delta, fx_total, mu], [Q]
        )
        self.dynamics_residual_fn = ca.Function(
            "dyn_res_fn",
            [q, qdot, qddot, delta, fx_total, mu],
            [residual],
        )
        self.observables_fn = ca.Function(
            "obs_fn",
            [q, qdot, qddot, delta, fx_total, mu],
            [
                ca.vertcat(util_sq_f, util_sq_d, util_sq_t),
                ca.vertcat(fz_front, fz_drive, fz_trailer),
                ca.vertcat(ltr_front, ltr_drive, ltr_trailer),
                ca.vertcat(ax1, ay1, ax2, ay2),
                ca.vertcat(alpha_f, alpha_d, alpha_t),
            ],
            ["q", "qdot", "qddot", "delta", "fx_total", "mu"],
            ["util_sq", "fz", "ltr", "accel_body", "slip_angles"],
        )

        # World-frame body polygon corner positions for tractor & trailer (for smooth collision constraints)
        p1 = q[0:2]
        p2 = p1 - p.l_h * ca.vertcat(c1, s1) - p.l_t * ca.vertcat(c2, s2)
        tr_corners = ca.horzcat(
            *[p1 + R1 @ ca.DM(v) for v in p.tractor_polygon]
        )
        tl_corners = ca.horzcat(
            *[p2 + R2 @ ca.DM(v) for v in p.trailer_polygon]
        )
        self.body_corners_fn = ca.Function(
            "body_corners_fn", [q], [tr_corners, tl_corners]
        )

    def segment_collocation_residuals(
        self,
        q0: ca.MX,
        v0: ca.MX,
        a0: ca.MX,
        q1: ca.MX,
        v1: ca.MX,
        a1: ca.MX,
        delta0: ca.MX,
        ddelta0: ca.MX,
        delta1: ca.MX,
        ddelta1: ca.MX,
        dcmd0: ca.MX,
        dcmd_mid: ca.MX,
        dcmd1: ca.MX,
        fx0: ca.MX,
        fx1: ca.MX,
        T: ca.MX,
        mu: float | ca.MX,
    ) -> tuple[list[ca.MX], list[ca.MX]]:
        """Build exact 4-point Gauss-Lobatto dynamics & Hermite-Simpson steering residuals on one segment.

        Returns (dynamics_residuals_interior_and_end, steering_residuals_mid_and_end):
          - dynamics residuals at u in {u1, u2, 1.0} (3 x 4 = 12 scalar equations per segment,
            complementing u = 0 at segment 0 so every Lobatto node is satisfied!)
          - steering actuator residuals at u in {0.5, 1.0} (2 scalar equations per segment,
            complementing u = 0 at segment 0!)
        """
        coeffs = quintic_hermite_coeffs(q0, v0, a0, q1, v1, a1, T)
        dyn_res: list[ca.MX] = []
        # Interior Gauss-Lobatto nodes u1, u2 plus endpoint u = 1.0
        for u in (*LOBATTO4_INTERIOR_NODES, 1.0):
            qu, vu, au, _ = eval_quintic_hermite(coeffs, T, u)
            du, _ = cubic_hermite_eval(delta0, ddelta0, delta1, ddelta1, T, u)
            fxu = (1.0 - u) * fx0 + u * fx1
            dyn_res.append(self.dynamics_residual_fn(qu, vu, au, du, fxu, mu))

        # Steering actuator ODE: tau_delta * delta_dot - (delta_cmd - delta) = 0
        d_mid, dd_mid = cubic_hermite_eval(delta0, ddelta0, delta1, ddelta1, T, 0.5)
        tau = self.params.tau_delta
        steer_res = [
            tau * dd_mid - (dcmd_mid - d_mid),
            tau * ddelta1 - (dcmd1 - delta1),
        ]
        return dyn_res, steer_res
