#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#include "truck_dynamic_minco/common/error_code.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"

using namespace truck_dynamic_minco;

namespace {

std::string configPath(const std::string& filename) {
  return std::string(TRUCK_DYNAMIC_MINCO_SOURCE_DIR) + "/config/" + filename;
}

std::string readTextFile(const std::string& path) {
  std::ifstream ifs(path);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

}  // namespace

TEST_CASE("Schema template with REQUIRED placeholders is strictly rejected",
          "[wp0.1][params]") {
  const auto res = loadVehicleParametersFromFile(
      configPath("vehicle_parameters_schema.yaml"));
  REQUIRE_FALSE(res.ok());
  REQUIRE(res.status.code == ErrorCode::kInvalidVehicleParameter);
  REQUIRE(res.status.message.find("placeholder") != std::string::npos);
}

TEST_CASE("Provisional heavy truck reference loads cleanly with governance flags",
          "[wp0.1][params]") {
  const auto res = loadVehicleParametersFromFile(
      configPath("provisional_heavy_truck_ref.yaml"));
  REQUIRE(res.ok());

  const VehicleParameters& p = *res.value;
  REQUIRE(p.schema_version == 1);
  REQUIRE(p.vehicle_id == "provisional_6x4_semi_ref");
  REQUIRE(p.provenance.status == ParameterStatus::kProvisional);
  REQUIRE_FALSE(p.provenance.allow_for_hard_constraints);
  REQUIRE_FALSE(isEligibleForHardConstraints(p));
  REQUIRE_FALSE(p.content_checksum.empty());

  REQUIRE(p.geometry.tractor_cg_to_hitch_m == Catch::Approx(2.00));
  REQUIRE(p.geometry.trailer_cg_to_hitch_m == Catch::Approx(5.40));
  REQUIRE(p.geometry.a_f() == Catch::Approx(1.55));
  REQUIRE(p.geometry.b_r() == Catch::Approx(2.35));
  REQUIRE(p.geometry.b_t() == Catch::Approx(3.60));
  REQUIRE(p.geometry.tractor_wheelbase_m ==
          Catch::Approx(p.geometry.a_f() + p.geometry.b_r()));
}

TEST_CASE("Validator rejects inconsistent, non-finite, or unauthorized parameters",
          "[wp0.1][params]") {
  const auto base_res = loadVehicleParametersFromFile(
      configPath("provisional_heavy_truck_ref.yaml"));
  REQUIRE(base_res.ok());

  SECTION("Provisional parameters cannot claim allow_for_hard_constraints=true") {
    VehicleParameters p = *base_res.value;
    p.provenance.status = ParameterStatus::kProvisional;
    p.provenance.allow_for_hard_constraints = true;
    const Status st = validateVehicleParameters(p);
    REQUIRE_FALSE(st.ok());
    REQUIRE(st.code == ErrorCode::kInvalidVehicleParameter);
  }

  SECTION("Verified parameters with allow_for_hard_constraints=true are eligible") {
    VehicleParameters p = *base_res.value;
    p.provenance.status = ParameterStatus::kVerified;
    p.provenance.allow_for_hard_constraints = true;
    REQUIRE(validateVehicleParameters(p).ok());
    REQUIRE(isEligibleForHardConstraints(p));
  }

  SECTION("Wheelbase mismatch against front/drive axle coordinates is rejected") {
    VehicleParameters p = *base_res.value;
    p.geometry.tractor_wheelbase_m += 0.25;
    REQUIRE_FALSE(validateVehicleParameters(p).ok());
  }

  SECTION("Non-positive l_h or l_t is rejected") {
    VehicleParameters p = *base_res.value;
    p.geometry.tractor_cg_to_hitch_m = 0.0;
    REQUIRE_FALSE(validateVehicleParameters(p).ok());

    VehicleParameters p2 = *base_res.value;
    p2.geometry.trailer_cg_to_hitch_m = -1.0;
    REQUIRE_FALSE(validateVehicleParameters(p2).ok());
  }

  SECTION("NaN/Inf in mass or inertia is rejected") {
    VehicleParameters p = *base_res.value;
    p.mass_properties.tractor_yaw_inertia_kgm2 =
        std::numeric_limits<double>::quiet_NaN();
    REQUIRE_FALSE(validateVehicleParameters(p).ok());

    VehicleParameters p2 = *base_res.value;
    p2.mass_properties.trailer_mass_kg =
        std::numeric_limits<double>::infinity();
    REQUIRE_FALSE(validateVehicleParameters(p2).ok());
  }

  SECTION("Static axle load sum inconsistent with (m1+m2)*g is rejected") {
    VehicleParameters p = *base_res.value;
    p.geometry.trailer_axle_group.static_normal_load_n *= 0.5;
    REQUIRE_FALSE(validateVehicleParameters(p).ok());
  }

  SECTION("Degrees passed as steering limit (> pi/2) are rejected") {
    VehicleParameters p = *base_res.value;
    p.actuators.steering.max_steer_angle_rad = 30.0;  // accidentally in deg
    REQUIRE_FALSE(validateVehicleParameters(p).ok());
  }

  SECTION("Brake distribution not summing to 1 is rejected") {
    VehicleParameters p = *base_res.value;
    p.actuators.longitudinal.brake_dist_trailer_axle = 0.60;
    REQUIRE_FALSE(validateVehicleParameters(p).ok());
  }

  SECTION("Clockwise polygon orientation is rejected") {
    VehicleParameters p = *base_res.value;
    std::reverse(p.geometry.tractor_body_polygon.vertices_m.begin(),
                 p.geometry.tractor_body_polygon.vertices_m.end());
    REQUIRE_FALSE(validateVehicleParameters(p).ok());
  }

  SECTION("Missing YAML key is rejected without silent default") {
    std::string yaml_str =
        readTextFile(configPath("provisional_heavy_truck_ref.yaml"));
    const auto pos = yaml_str.find("tractor_cg_to_hitch_m:");
    REQUIRE(pos != std::string::npos);
    const auto eol = yaml_str.find('\n', pos);
    yaml_str.erase(pos, eol - pos + 1);
    const auto res = loadVehicleParametersFromYamlString(yaml_str);
    REQUIRE_FALSE(res.ok());
    REQUIRE(res.status.code == ErrorCode::kInvalidVehicleParameter);
  }
}

TEST_CASE("Stable error code strings match architecture specification",
          "[wp0.1][errors]") {
  REQUIRE(std::string(toString(ErrorCode::kOk)) == "OK");
  REQUIRE(std::string(toString(ErrorCode::kInvalidVehicleParameter)) ==
          "INVALID_VEHICLE_PARAMETER");
  REQUIRE(std::string(toString(ErrorCode::kHitchGeometryInconsistent)) ==
          "HITCH_GEOMETRY_INCONSISTENT");
  REQUIRE(std::string(toString(ErrorCode::kIndependentValidationFailed)) ==
          "INDEPENDENT_VALIDATION_FAILED");
}
