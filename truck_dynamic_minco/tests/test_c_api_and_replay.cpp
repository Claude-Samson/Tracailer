#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "truck_dynamic_minco/common/math_utils.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/interfaces/c_api.h"
#include "truck_dynamic_minco/vehicle_model/articulated_truck_model.hpp"

using namespace truck_dynamic_minco;

namespace {

std::string configPath(const std::string& filename) {
  return std::string(TRUCK_DYNAMIC_MINCO_SOURCE_DIR) + "/config/" + filename;
}

}  // namespace

TEST_CASE("C-ABI validate_parameter_file enforces strict schema and governance",
          "[wp0.5][c_api]") {
  int eligible = -1;
  char err[256];

  const int rc_schema = tdm_validate_parameter_file(
      configPath("vehicle_parameters_schema.yaml").c_str(), &eligible, err,
      sizeof(err));
  REQUIRE(rc_schema != 0);
  REQUIRE(eligible == 0);

  const int rc_prov = tdm_validate_parameter_file(
      configPath("provisional_heavy_truck_ref.yaml").c_str(), &eligible, err,
      sizeof(err));
  REQUIRE(rc_prov == 0);
  REQUIRE(eligible == 0);  // provisional must not authorize hard constraints
}

TEST_CASE("C-ABI tdm_simulate_trip matches C++ ArticulatedTruckModel::stepRK4 bit-for-bit",
          "[wp0.5][c_api]") {
  const std::string yaml = configPath("provisional_heavy_truck_ref.yaml");
  const auto res = loadVehicleParametersFromFile(yaml);
  REQUIRE(res.ok());

  TruckModelOptions opts;
  opts.tire_model_type = TireModelType::kFialaNonlinear;
  ArticulatedTruckModel model(*res.value, opts);

  const size_t n = 101;
  const double dt_sample = 0.02;  // 4 RK4 substeps of 0.005 s per sample
  std::vector<double> t(n), d_cmd(n), fx_cmd(n), mu(n);
  for (size_t i = 0; i < n; ++i) {
    t[i] = static_cast<double>(i) * dt_sample;
    d_cmd[i] = 0.03 * std::sin(2.0 * kPi * t[i] / 2.0);
    fx_cmd[i] = 2700.0;
    mu[i] = 0.80;
  }

  const double q0[4] = {0.0, 0.0, 0.0, 0.0};
  const double qdot0[4] = {19.0, 0.0, 0.0, 0.0};

  std::vector<double> x1(n), y1(n), psi1(n), psi2(n), vx1(n), vy1(n), r1(n),
      r2(n), beta(n), delta(n), max_util(n), max_ltr(n);
  TdmReplayOutput out{x1.data(),  y1.data(),   psi1.data(),    psi2.data(),
                      vx1.data(), vy1.data(),  r1.data(),      r2.data(),
                      beta.data(), delta.data(), max_util.data(), max_ltr.data()};
  char err[256];
  const int rc = tdm_simulate_trip(yaml.c_str(), 1, 1, 1, nullptr, q0, qdot0,
                                   0.0, 2700.0, n, t.data(), d_cmd.data(),
                                   fx_cmd.data(), mu.data(), 0.005, &out, err,
                                   sizeof(err));
  REQUIRE(rc == 0);

  // Direct C++ reference loop
  ExtendedTruckState st;
  st.q = GeneralizedCoordinates(0.0, 0.0, 0.0, 0.0);
  st.qdot = GeneralizedVelocity(19.0, 0.0, 0.0, 0.0);
  st.longitudinal_force_actual_n = 2700.0;
  for (size_t i = 0; i < n; ++i) {
    REQUIRE(x1[i] == Catch::Approx(st.q(0)).margin(1e-12));
    REQUIRE(y1[i] == Catch::Approx(st.q(1)).margin(1e-12));
    REQUIRE(psi1[i] == Catch::Approx(st.q(2)).margin(1e-12));
    REQUIRE(psi2[i] == Catch::Approx(st.q(3)).margin(1e-12));
    REQUIRE(delta[i] == Catch::Approx(st.steering_actual_rad).margin(1e-12));
    if (i + 1 < n) {
      TruckControlCommand cmd;
      cmd.steering_command_rad = d_cmd[i];
      cmd.longitudinal_force_command_n = fx_cmd[i];
      cmd.road_friction_mu_override = mu[i];
      for (int s = 0; s < 4; ++s) {
        const auto next = model.stepRK4(st, cmd, 0.005);
        REQUIRE(next.ok());
        st = *next.value;
      }
    }
  }
}

TEST_CASE("C-ABI rejects non-monotonic timestamps and invalid parameter overrides",
          "[wp0.5][c_api][errors]") {
  const std::string yaml = configPath("provisional_heavy_truck_ref.yaml");
  const double q0[4] = {0.0, 0.0, 0.0, 0.0};
  const double qdot0[4] = {15.0, 0.0, 0.0, 0.0};
  double t_bad[3] = {0.0, 0.02, 0.01};
  double d_cmd[3] = {0.0, 0.0, 0.0};
  double fx_cmd[3] = {0.0, 0.0, 0.0};
  double mu[3] = {0.8, 0.8, 0.8};
  double x1[3];
  TdmReplayOutput out{};
  out.x1_m = x1;
  char err[256];

  REQUIRE(tdm_simulate_trip(yaml.c_str(), 1, 1, 1, nullptr, q0, qdot0, 0.0, 0.0,
                            3, t_bad, d_cmd, fx_cmd, mu, 0.005, &out, err,
                            sizeof(err)) != 0);

  double t_ok[3] = {0.0, 0.02, 0.04};
  TdmParameterOverrides bad_ov{
      -1000.0,  // invalid negative cornering stiffness
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
  };
  REQUIRE(tdm_simulate_trip(yaml.c_str(), 1, 1, 1, &bad_ov, q0, qdot0, 0.0, 0.0,
                            3, t_ok, d_cmd, fx_cmd, mu, 0.005, &out, err,
                            sizeof(err)) != 0);
}
