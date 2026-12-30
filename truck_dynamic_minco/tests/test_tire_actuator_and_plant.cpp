#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <string>

#include "truck_dynamic_minco/actuator/actuator_model.hpp"
#include "truck_dynamic_minco/common/math_utils.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/tire/load_transfer.hpp"
#include "truck_dynamic_minco/tire/tire_model.hpp"
#include "truck_dynamic_minco/vehicle_model/articulated_truck_model.hpp"

using namespace truck_dynamic_minco;

namespace {

VehicleParameters loadRefParams() {
  const std::string path = std::string(TRUCK_DYNAMIC_MINCO_SOURCE_DIR) +
                           "/config/provisional_heavy_truck_ref.yaml";
  const auto res = loadVehicleParametersFromFile(path);
  REQUIRE(res.ok());
  return *res.value;
}

}  // namespace

TEST_CASE("Slip angle sign convention, standstill zero-force, and low-speed stability",
          "[wp0.4][tire][slip]") {
  const double v_eps = 0.5;

  // Forward motion along +X with left steering delta = +0.1 rad -> alpha = +0.1 rad.
  const Eigen::Vector2d v_world(20.0, 0.0);
  const Eigen::Vector2d v_wheel_left =
      computeWheelFrameVelocity(v_world, 0.0, 0.1);
  const double alpha_left = computeStabilizedSlipAngle(v_wheel_left, v_eps);
  REQUIRE(alpha_left == Catch::Approx(0.1).margin(1e-12));

  // Standstill (v = 0) with non-zero steering must produce zero slip angle (no phantom force).
  const Eigen::Vector2d v_zero_wheel =
      computeWheelFrameVelocity(Eigen::Vector2d::Zero(), 0.5, 0.35);
  REQUIRE(computeStabilizedSlipAngle(v_zero_wheel, v_eps) ==
          Catch::Approx(0.0).margin(1e-15));

  // Pure lateral drift to left (vy > 0) with delta = 0 produces negative slip angle (restoring Fy < 0).
  const Eigen::Vector2d v_drift(20.0, 2.0);
  const double alpha_drift = computeStabilizedSlipAngle(v_drift, v_eps);
  REQUIRE(alpha_drift == Catch::Approx(-std::atan2(2.0, 20.0)).margin(1e-12));

  // Near-zero vx with small lateral speed stays finite and bounded.
  const double alpha_low =
      computeStabilizedSlipAngle(Eigen::Vector2d(1e-6, 0.05), v_eps);
  REQUIRE(isFinite(alpha_low));
  REQUIRE(std::abs(alpha_low) < 0.11);
}

TEST_CASE("Linear and Fiala tire models: small-angle agreement, C1 derivative, friction circle, and unloading",
          "[wp0.4][tire]") {
  const VehicleParameters params = loadRefParams();
  const LinearTireModel linear;
  const FialaTireModel fiala;

  const double fz = params.geometry.tractor_front_axle.static_normal_load_n;
  const double mu = 0.80;

  SECTION("Small slip angle: Fiala matches Linear slope and force") {
    const TireEvalInput in{0.002, 0.0, fz, mu, params.tires.tractor_front};
    const TireEvalOutput lin = linear.evaluate(in);
    const TireEvalOutput fia = fiala.evaluate(in);
    REQUIRE(lin.fy_n > 0.0);
    REQUIRE(fia.fy_n == Catch::Approx(lin.fy_n).epsilon(0.02));
    REQUIRE(fia.dfy_dalpha_n_per_rad ==
            Catch::Approx(params.tires.tractor_front.cornering_stiffness_n_per_rad)
                .epsilon(0.02));
    REQUIRE_FALSE(lin.exceeds_linear_region);
    REQUIRE_FALSE(fia.friction_saturated);
  }

  SECTION("Fiala analytical dFy/dalpha matches central finite differences across all regimes") {
    const double eps = 1e-6;
    for (double fx_cmd : {0.0, -25000.0, 15000.0}) {
      for (double alpha : {-0.45, -0.18, -0.05, 0.0, 0.03, 0.12, 0.30, 0.60}) {
        const TireEvalInput in{alpha, fx_cmd, fz, mu, params.tires.tractor_front};
        const TireEvalInput in_p{alpha + eps, fx_cmd, fz, mu,
                                 params.tires.tractor_front};
        const TireEvalInput in_m{alpha - eps, fx_cmd, fz, mu,
                                 params.tires.tractor_front};
        const TireEvalOutput out = fiala.evaluate(in);
        const double num_deriv =
            (fiala.evaluate(in_p).fy_n - fiala.evaluate(in_m).fy_n) / (2.0 * eps);
        const double scale =
            std::max(1.0, params.tires.tractor_front.cornering_stiffness_n_per_rad);
        REQUIRE(std::abs(out.dfy_dalpha_n_per_rad - num_deriv) / scale < 1e-5);
      }
    }
  }

  SECTION("Fiala strictly obeys combined friction circle under heavy braking and low mu") {
    for (double mu_case : {0.25, 0.50, 0.85}) {
      for (double fx_cmd : {-80000.0, -20000.0, 0.0, 30000.0}) {
        for (double alpha : {-0.5, -0.15, 0.0, 0.20, 0.70}) {
          const TireEvalInput in{alpha, fx_cmd, fz, mu_case,
                                 params.tires.tractor_front};
          const TireEvalOutput out = fiala.evaluate(in);
          const double f_tot = std::hypot(out.fx_n, out.fy_n);
          REQUIRE(f_tot <= mu_case * fz + 1e-7);
          REQUIRE(out.friction_utilization <= 1.0 + 1e-9);
        }
      }
    }
  }

  SECTION("Unloaded tire (Fz <= 0) produces zero force and flags tire_unloaded") {
    const TireEvalInput in{0.1, -5000.0, 0.0, mu, params.tires.tractor_front};
    const TireEvalOutput lin = linear.evaluate(in);
    const TireEvalOutput fia = fiala.evaluate(in);
    REQUIRE(lin.tire_unloaded);
    REQUIRE(fia.tire_unloaded);
    REQUIRE(lin.fx_n == 0.0);
    REQUIRE(lin.fy_n == 0.0);
    REQUIRE(fia.fx_n == 0.0);
    REQUIRE(fia.fy_n == 0.0);
  }
}

TEST_CASE("Quasi-static load transfer conserves total vertical load and detects wheel unloading",
          "[wp0.4][load_transfer]") {
  const VehicleParameters params = loadRefParams();
  const QuasiStaticLoadTransfer lt(params);
  const double static_sum =
      params.geometry.tractor_front_axle.static_normal_load_n +
      params.geometry.tractor_drive_axle_group.static_normal_load_n +
      params.geometry.trailer_axle_group.static_normal_load_n;

  SECTION("Zero acceleration matches static normal loads with LTR = 0") {
    const auto rep = lt.compute(0.0, 0.0, 0.0, 0.0);
    REQUIRE(rep.tractor_front.total_normal_load_n ==
            Catch::Approx(params.geometry.tractor_front_axle.static_normal_load_n));
    REQUIRE(rep.tractor_drive.total_normal_load_n ==
            Catch::Approx(params.geometry.tractor_drive_axle_group.static_normal_load_n));
    REQUIRE(rep.trailer_axle.total_normal_load_n ==
            Catch::Approx(params.geometry.trailer_axle_group.static_normal_load_n));
    REQUIRE(rep.max_abs_load_transfer_ratio == Catch::Approx(0.0));
    REQUIRE_FALSE(rep.any_wheel_unloaded);
  }

  SECTION("Braking shifts load forward while conserving total vertical weight exactly") {
    const auto rep = lt.compute(-4.0, 0.0, -4.0, 0.0);
    const double dyn_sum = rep.tractor_front.total_normal_load_n +
                           rep.tractor_drive.total_normal_load_n +
                           rep.trailer_axle.total_normal_load_n;
    REQUIRE(dyn_sum == Catch::Approx(static_sum).margin(1e-7));
    REQUIRE(rep.tractor_front.total_normal_load_n >
            params.geometry.tractor_front_axle.static_normal_load_n);
    REQUIRE(rep.trailer_axle.total_normal_load_n <
            params.geometry.trailer_axle_group.static_normal_load_n);
  }

  SECTION("Left turn (+ay) loads right wheel, unloads left wheel, and clamps Fz >= 0") {
    const auto moderate = lt.compute(0.0, 2.5, 0.0, 2.5);
    REQUIRE(moderate.trailer_axle.right_wheel_load_n >
            moderate.trailer_axle.left_wheel_load_n);
    REQUIRE(moderate.trailer_axle.load_transfer_ratio > 0.0);
    REQUIRE_FALSE(moderate.any_wheel_unloaded);

    // Extreme lateral acceleration exceeds trailer static rollover threshold (t / (2*h) * g ~ 5.13 m/s^2)
    const auto extreme = lt.compute(0.0, 6.5, 0.0, 6.5);
    REQUIRE(extreme.trailer_axle.wheel_unloaded);
    REQUIRE(extreme.any_wheel_unloaded);
    REQUIRE(extreme.trailer_axle.left_wheel_load_n >= 0.0);
    REQUIRE(extreme.trailer_axle.load_transfer_ratio > 1.0);
  }
}

TEST_CASE("Steering and longitudinal actuator models satisfy step response and hard limits",
          "[wp0.4][actuator]") {
  const VehicleParameters params = loadRefParams();
  const SteeringActuatorModel steer(params.actuators.steering);
  const LongitudinalActuatorModel lon(params.actuators.longitudinal, params.tires);

  SECTION("Unsaturated steering step response matches analytical first-order exponential") {
    // Small step: |cmd - delta0| / tau = 0.04 / 0.12 = 0.333 rad/s < max_steer_rate (0.45 rad/s)
    const double cmd = 0.04;
    double delta_sim = 0.0;
    const double dt = 0.005;
    for (int k = 1; k <= 100; ++k) {
      delta_sim = steer.stepDiscrete(delta_sim, cmd, dt);
      const double exact =
          steer.analyticalUnsaturatedStepResponse(0.0, cmd, k * dt);
      REQUIRE(delta_sim == Catch::Approx(exact).margin(1e-12));
    }
    // Steering ratio round-trip
    REQUIRE(steer.steeringWheelToFrontWheel(
                steer.frontWheelToSteeringWheel(0.15)) ==
            Catch::Approx(0.15).margin(1e-14));
  }

  SECTION("Large steering command enforces rate limit and max angle limit") {
    const auto deriv = steer.evaluateDerivative(0.0, 1.5);  // exceeds 0.55 rad
    REQUIRE(deriv.command_saturated);
    REQUIRE(deriv.rate_saturated);
    REQUIRE(deriv.steer_rate_radps ==
            Catch::Approx(params.actuators.steering.max_steer_rate_radps));

    const auto at_limit =
        steer.evaluateDerivative(params.actuators.steering.max_steer_angle_rad, 0.8);
    REQUIRE(at_limit.angle_saturated);
    REQUIRE(at_limit.steer_rate_radps == Catch::Approx(0.0));
  }

  SECTION("Longitudinal actuator enforces rate limits, drive routing, and brake distribution") {
    bool f_sat = false;
    bool r_sat = false;
    const double f1 = lon.stepTotalForce(0.0, 50000.0, 0.1, &f_sat, &r_sat);
    REQUIRE_FALSE(f_sat);
    REQUIRE(r_sat);
    REQUIRE(f1 == Catch::Approx(params.actuators.longitudinal.max_force_rate_nps * 0.1));

    const auto drive_alloc = lon.allocateToAxles(60000.0);
    REQUIRE(drive_alloc.tractor_front_fx_n == Catch::Approx(0.0));
    REQUIRE(drive_alloc.tractor_drive_fx_n == Catch::Approx(60000.0));
    REQUIRE(drive_alloc.trailer_axle_fx_n == Catch::Approx(0.0));

    const auto brake_alloc = lon.allocateToAxles(-100000.0);
    REQUIRE(brake_alloc.tractor_front_fx_n ==
            Catch::Approx(-100000.0 * params.actuators.longitudinal.brake_dist_tractor_front));
    REQUIRE(brake_alloc.tractor_drive_fx_n ==
            Catch::Approx(-100000.0 * params.actuators.longitudinal.brake_dist_tractor_drive));
    REQUIRE(brake_alloc.trailer_axle_fx_n ==
            Catch::Approx(-100000.0 * params.actuators.longitudinal.brake_dist_trailer_axle));
    REQUIRE(brake_alloc.total_applied_force_n == Catch::Approx(-100000.0));
  }
}

TEST_CASE("Integrated ArticulatedTruckModel: 70 km/h lane change, linear vs Fiala, and RK4 convergence",
          "[wp0.4][plant]") {
  const VehicleParameters params = loadRefParams();
  TruckModelOptions lin_opts;
  lin_opts.tire_model_type = TireModelType::kLinear;
  TruckModelOptions fiala_opts;
  fiala_opts.tire_model_type = TireModelType::kFialaNonlinear;

  const ArticulatedTruckModel lin_model(params, lin_opts);
  const ArticulatedTruckModel fiala_model(params, fiala_opts);

  // Initial state: steady 70 km/h (~19.444 m/s) along +X.
  ExtendedTruckState init;
  init.q = GeneralizedCoordinates::Zero();
  init.qdot = GeneralizedVelocity(70.0 / 3.6, 0.0, 0.0, 0.0);

  SECTION("Gentle 70 km/h sinusoidal lane-change steering: Linear and Fiala agree closely") {
    auto sim = [&](const ArticulatedTruckModel& model, double dt) {
      ExtendedTruckState s = init;
      TruckDynamicsSnapshot last_snap;
      const int steps = static_cast<int>(std::llround(4.0 / dt));
      for (int k = 0; k < steps; ++k) {
        const double t = k * dt;
        TruckControlCommand cmd;
        cmd.steering_command_rad =
            (t < 3.0) ? (0.025 * std::sin(2.0 * kPi * t / 3.0)) : 0.0;
        cmd.longitudinal_force_command_n = 2700.0;  // roughly balances rolling resistance
        const auto next = model.stepRK4(s, cmd, dt);
        REQUIRE(next.ok());
        s = *next.value;
        if (k == steps - 1) {
          const auto snap = model.evaluate(s, cmd);
          REQUIRE(snap.ok());
          last_snap = *snap.value;
        }
      }
      return std::make_pair(s, last_snap);
    };

    const auto [s_lin, snap_lin] = sim(lin_model, 0.005);
    const auto [s_fia, snap_fia] = sim(fiala_model, 0.005);

    // Truck moves forward ~77 m and shifts left (+Y > 1.5 m) cleanly without saturating tires.
    REQUIRE(s_fia.q(kIdxTractorX) > 70.0);
    REQUIRE(s_fia.q(kIdxTractorY) > 1.5);
    REQUIRE_FALSE(snap_fia.any_tire_saturated);
    REQUIRE_FALSE(snap_fia.any_wheel_unloaded);
    // In linear zone, Linear and Fiala positions match closely.
    REQUIRE((s_lin.q.head<2>() - s_fia.q.head<2>()).norm() < 0.25);

    // Step-size convergence check for ZOH sinusoidal command (O(dt) input discretization):
    // err(dt=0.01 vs 0.0025) / err(dt=0.005 vs 0.0025) ~ 3.0.
    const auto [s_coarse, _c] = sim(fiala_model, 0.01);
    const auto [s_fine, _f] = sim(fiala_model, 0.0025);
    const double err_coarse = (s_coarse.q - s_fine.q).norm();
    const double err_med = (s_fia.q - s_fine.q).norm();
    REQUIRE(err_med < 2e-3);
    REQUIRE(err_coarse / err_med > 2.5);

    // Pure constant-command RK4 step-size convergence on smooth ODE (start at steady cruise Fx
    // to avoid a C0 rate-limiter corner inside coarse steps -> exact O(dt^4) convergence):
    auto simConst = [&](double dt) {
      ExtendedTruckState s = init;
      s.longitudinal_force_actual_n = 2700.0;
      TruckControlCommand cmd;
      cmd.steering_command_rad = 0.025;
      cmd.longitudinal_force_command_n = 2700.0;
      const int steps = static_cast<int>(std::llround(2.0 / dt));
      for (int k = 0; k < steps; ++k) {
        const auto next = fiala_model.stepRK4(s, cmd, dt);
        REQUIRE(next.ok());
        s = *next.value;
      }
      return s;
    };
    const ExtendedTruckState c_02 = simConst(0.02);
    const ExtendedTruckState c_01 = simConst(0.01);
    const ExtendedTruckState c_005 = simConst(0.005);
    const ExtendedTruckState c_ref = simConst(0.0025);
    const double rk_err_02 = (c_02.q - c_ref.q).norm();
    const double rk_err_01 = (c_01.q - c_ref.q).norm();
    const double rk_err_005 = (c_005.q - c_ref.q).norm();
    REQUIRE(rk_err_005 < 1e-8);
    REQUIRE(rk_err_02 / rk_err_01 > 10.0);
  }

  SECTION("Aggressive turn on low-friction road (mu=0.25): Fiala caps friction <= 1 while Linear flags saturation") {
    ExtendedTruckState s_lin = init;
    ExtendedTruckState s_fia = init;
    TruckControlCommand cmd;
    cmd.steering_command_rad = 0.12;  // aggressive steer at 70 km/h on slippery road
    cmd.longitudinal_force_command_n = -60000.0;  // braking while turning
    cmd.road_friction_mu_override = 0.25;

    bool linear_saw_violation = false;
    double fiala_max_util = 0.0;
    for (int k = 0; k < 400; ++k) {  // 2.0 s evasive horizon
      const auto sl = lin_model.evaluate(s_lin, cmd);
      const auto sf = fiala_model.evaluate(s_fia, cmd);
      REQUIRE(sl.ok());
      REQUIRE(sf.ok());
      if (sl.value->max_tire_friction_utilization > 1.0) {
        linear_saw_violation = true;
      }
      fiala_max_util =
          std::max(fiala_max_util, sf.value->max_tire_friction_utilization);

      const auto nl = lin_model.stepRK4(s_lin, cmd, 0.005);
      const auto nf = fiala_model.stepRK4(s_fia, cmd, 0.005);
      REQUIRE(nl.ok());
      REQUIRE(nf.ok());
      s_lin = *nl.value;
      s_fia = *nf.value;
    }

    REQUIRE(linear_saw_violation);
    REQUIRE(fiala_max_util <= 1.0 + 1e-9);
    // Linear model unrealistically turns far tighter than physically possible on mu=0.25 slippery road.
    REQUIRE(s_lin.q(kIdxTractorY) > s_fia.q(kIdxTractorY) + 1.0);
  }
}
