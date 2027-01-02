#include "truck_dynamic_minco/common/parameter_loader.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

#include "truck_dynamic_minco/common/math_utils.hpp"

namespace truck_dynamic_minco {
namespace {

constexpr double kWheelbaseConsistencyTolM = 1e-3;
constexpr double kBrakeDistSumTol = 1e-4;
constexpr double kGravityStaticLoadTolFraction = 0.05;

// Deterministic 64-bit FNV-1a checksum in hex for parameter traceability.
std::string computeContentChecksum(const std::string& content) {
  uint64_t hash = 14695981039346656037ULL;
  for (unsigned char c : content) {
    hash ^= static_cast<uint64_t>(c);
    hash *= 1099511628211ULL;
  }
  std::ostringstream oss;
  oss << "fnv1a64:" << std::hex << std::setfill('0') << std::setw(16) << hash;
  return oss.str();
}

bool isPlaceholderString(const std::string& s) {
  std::string upper = s;
  std::transform(upper.begin(), upper.end(), upper.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
  return upper == "REQUIRED" || upper == "TBD" || upper == "TODO" || upper.empty();
}

Status readRequiredNode(const YAML::Node& parent, const std::string& key,
                        const std::string& path, YAML::Node* out) {
  if (!parent || !parent.IsMap() || !parent[key]) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Missing required field: " + path);
  }
  const YAML::Node node = parent[key];
  if (node.IsNull()) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Null value for required field: " + path);
  }
  if (node.IsScalar() && isPlaceholderString(node.Scalar())) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Unpopulated placeholder value for required field: " + path);
  }
  *out = node;
  return Status::Ok();
}

Status readRequiredString(const YAML::Node& parent, const std::string& key,
                          const std::string& path, std::string* out) {
  YAML::Node node;
  Status st = readRequiredNode(parent, key, path, &node);
  if (!st.ok()) return st;
  if (!node.IsScalar()) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Expected string scalar at: " + path);
  }
  *out = node.as<std::string>();
  return Status::Ok();
}

Status readRequiredInt(const YAML::Node& parent, const std::string& key,
                       const std::string& path, int* out) {
  YAML::Node node;
  Status st = readRequiredNode(parent, key, path, &node);
  if (!st.ok()) return st;
  try {
    *out = node.as<int>();
  } catch (const YAML::Exception&) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Expected integer at: " + path);
  }
  return Status::Ok();
}

Status readRequiredBool(const YAML::Node& parent, const std::string& key,
                        const std::string& path, bool* out) {
  YAML::Node node;
  Status st = readRequiredNode(parent, key, path, &node);
  if (!st.ok()) return st;
  try {
    *out = node.as<bool>();
  } catch (const YAML::Exception&) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Expected boolean at: " + path);
  }
  return Status::Ok();
}

Status readRequiredDouble(const YAML::Node& parent, const std::string& key,
                          const std::string& path, double* out) {
  YAML::Node node;
  Status st = readRequiredNode(parent, key, path, &node);
  if (!st.ok()) return st;
  double val = 0.0;
  try {
    val = node.as<double>();
  } catch (const YAML::Exception&) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Expected finite floating-point number at: " + path);
  }
  if (!std::isfinite(val)) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Non-finite number at: " + path);
  }
  *out = val;
  return Status::Ok();
}

Status readRequiredStringList(const YAML::Node& parent, const std::string& key,
                              const std::string& path,
                              std::vector<std::string>* out) {
  YAML::Node node;
  Status st = readRequiredNode(parent, key, path, &node);
  if (!st.ok()) return st;
  if (!node.IsSequence() || node.size() == 0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Expected non-empty string list at: " + path);
  }
  out->clear();
  for (std::size_t i = 0; i < node.size(); ++i) {
    if (!node[i].IsScalar()) {
      return Status::Error(ErrorCode::kInvalidVehicleParameter,
                           "Expected string element at: " + path);
    }
    const std::string s = node[i].as<std::string>();
    if (isPlaceholderString(s)) {
      return Status::Error(ErrorCode::kInvalidVehicleParameter,
                           "Placeholder string in list at: " + path);
    }
    out->push_back(s);
  }
  return Status::Ok();
}

Status readPolygon2D(const YAML::Node& parent, const std::string& key,
                     const std::string& path, Polygon2D* out) {
  YAML::Node node;
  Status st = readRequiredNode(parent, key, path, &node);
  if (!st.ok()) return st;
  if (!node.IsSequence() || node.size() < 3) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Polygon must have at least 3 vertices at: " + path);
  }
  out->vertices_m.clear();
  out->vertices_m.reserve(node.size());
  for (std::size_t i = 0; i < node.size(); ++i) {
    const YAML::Node pt = node[i];
    if (!pt.IsSequence() || pt.size() != 2) {
      return Status::Error(ErrorCode::kInvalidVehicleParameter,
                           "Each polygon vertex must be [x, y] at: " + path);
    }
    double x = 0.0;
    double y = 0.0;
    try {
      x = pt[0].as<double>();
      y = pt[1].as<double>();
    } catch (const YAML::Exception&) {
      return Status::Error(ErrorCode::kInvalidVehicleParameter,
                           "Invalid polygon vertex coordinate at: " + path);
    }
    if (!std::isfinite(x) || !std::isfinite(y)) {
      return Status::Error(ErrorCode::kInvalidVehicleParameter,
                           "Non-finite polygon vertex at: " + path);
    }
    out->vertices_m.emplace_back(x, y);
  }
  return Status::Ok();
}

Status readAxleGroupGeometry(const YAML::Node& parent, const std::string& key,
                             const std::string& path,
                             const std::string& default_name,
                             AxleGroupGeometry* out) {
  YAML::Node node;
  Status st = readRequiredNode(parent, key, path, &node);
  if (!st.ok()) return st;
  if (!node.IsMap()) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Expected map at: " + path);
  }
  out->name = default_name;
  if (node["name"] && node["name"].IsScalar() &&
      !isPlaceholderString(node["name"].Scalar())) {
    out->name = node["name"].as<std::string>();
  }
  st = readRequiredDouble(node, "x_in_body_m", path + ".x_in_body_m",
                          &out->x_in_body_m);
  if (!st.ok()) return st;
  st = readRequiredDouble(node, "y_in_body_m", path + ".y_in_body_m",
                          &out->y_in_body_m);
  if (!st.ok()) return st;
  st = readRequiredDouble(node, "track_width_m", path + ".track_width_m",
                          &out->track_width_m);
  if (!st.ok()) return st;
  st = readRequiredDouble(node, "tire_radius_m", path + ".tire_radius_m",
                          &out->tire_radius_m);
  if (!st.ok()) return st;
  st = readRequiredDouble(node, "static_normal_load_n",
                          path + ".static_normal_load_n",
                          &out->static_normal_load_n);
  if (!st.ok()) return st;
  return Status::Ok();
}

Status readAxleTireParameters(const YAML::Node& parent, const std::string& key,
                              const std::string& path,
                              AxleTireParameters* out) {
  YAML::Node node;
  Status st = readRequiredNode(parent, key, path, &node);
  if (!st.ok()) return st;
  if (!node.IsMap()) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Expected map at: " + path);
  }
  st = readRequiredDouble(node, "cornering_stiffness_n_per_rad",
                          path + ".cornering_stiffness_n_per_rad",
                          &out->cornering_stiffness_n_per_rad);
  if (!st.ok()) return st;
  st = readRequiredDouble(node, "linear_slip_angle_limit_rad",
                          path + ".linear_slip_angle_limit_rad",
                          &out->linear_slip_angle_limit_rad);
  if (!st.ok()) return st;
  st = readRequiredDouble(node, "max_drive_force_n", path + ".max_drive_force_n",
                          &out->max_drive_force_n);
  if (!st.ok()) return st;
  st = readRequiredDouble(node, "max_brake_force_n", path + ".max_brake_force_n",
                          &out->max_brake_force_n);
  if (!st.ok()) return st;
  st = readRequiredDouble(node, "rolling_resistance_coeff",
                          path + ".rolling_resistance_coeff",
                          &out->rolling_resistance_coeff);
  if (!st.ok()) return st;
  return Status::Ok();
}

double signedPolygonArea(const Polygon2D& poly) {
  const auto& v = poly.vertices_m;
  if (v.size() < 3) return 0.0;
  double area2 = 0.0;
  for (std::size_t i = 0; i < v.size(); ++i) {
    const auto& p0 = v[i];
    const auto& p1 = v[(i + 1) % v.size()];
    area2 += p0.x() * p1.y() - p1.x() * p0.y();
  }
  return 0.5 * area2;
}

Status validateAxleGroup(const AxleGroupGeometry& axle,
                         const std::string& label) {
  if (!isFinite(axle.x_in_body_m) || !isFinite(axle.y_in_body_m) ||
      !isFinite(axle.track_width_m) || !isFinite(axle.tire_radius_m) ||
      !isFinite(axle.static_normal_load_n)) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         label + " contains non-finite values");
  }
  if (axle.track_width_m <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         label + ".track_width_m must be > 0");
  }
  if (axle.tire_radius_m <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         label + ".tire_radius_m must be > 0");
  }
  if (axle.static_normal_load_n <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         label + ".static_normal_load_n must be > 0");
  }
  return Status::Ok();
}

Status validateAxleTire(const AxleTireParameters& tire,
                        const std::string& label) {
  if (!isFinite(tire.cornering_stiffness_n_per_rad) ||
      !isFinite(tire.linear_slip_angle_limit_rad) ||
      !isFinite(tire.max_drive_force_n) ||
      !isFinite(tire.max_brake_force_n) ||
      !isFinite(tire.rolling_resistance_coeff)) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         label + " contains non-finite values");
  }
  if (tire.cornering_stiffness_n_per_rad <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         label + ".cornering_stiffness_n_per_rad must be > 0");
  }
  if (tire.linear_slip_angle_limit_rad <= 0.0 ||
      tire.linear_slip_angle_limit_rad > kPi / 4.0) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        label + ".linear_slip_angle_limit_rad must be in (0, pi/4]");
  }
  if (tire.max_drive_force_n < 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         label + ".max_drive_force_n must be >= 0");
  }
  if (tire.max_brake_force_n <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         label + ".max_brake_force_n must be > 0");
  }
  if (tire.rolling_resistance_coeff < 0.0 ||
      tire.rolling_resistance_coeff > 0.2) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        label + ".rolling_resistance_coeff must be in [0, 0.2]");
  }
  return Status::Ok();
}

}  // namespace

bool isEligibleForHardConstraints(const VehicleParameters& params) noexcept {
  return params.provenance.status == ParameterStatus::kVerified &&
         params.provenance.allow_for_hard_constraints;
}

Status validateVehicleParameters(const VehicleParameters& params) {
  if (params.schema_version != 1) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Unsupported schema_version (expected 1)");
  }
  if (isPlaceholderString(params.vehicle_id) ||
      isPlaceholderString(params.parameter_set_id) ||
      isPlaceholderString(params.valid_from) ||
      isPlaceholderString(params.source_revision)) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Header metadata contains empty or placeholder fields");
  }

  // Geometry validation.
  const auto& g = params.geometry;
  if (!isFinite(g.tractor_cg_to_hitch_m) || !isFinite(g.trailer_cg_to_hitch_m) ||
      !isFinite(g.tractor_wheelbase_m) || !isFinite(g.tractor_front_axle_x_m) ||
      !isFinite(g.tractor_drive_axle_x_m) || !isFinite(g.trailer_axle_group_x_m) ||
      !isFinite(g.tractor_width_m) || !isFinite(g.tractor_front_overhang_m) ||
      !isFinite(g.tractor_rear_overhang_m) || !isFinite(g.trailer_length_m) ||
      !isFinite(g.trailer_width_m)) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Geometry contains non-finite values");
  }
  if (g.tractor_cg_to_hitch_m <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "geometry.tractor_cg_to_hitch_m (l_h) must be > 0");
  }
  if (g.trailer_cg_to_hitch_m <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "geometry.trailer_cg_to_hitch_m (l_t) must be > 0");
  }
  if (g.tractor_front_axle_x_m <= 0.0) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "geometry.tractor_front_axle_x_m must be > 0 (forward of tractor CG)");
  }
  if (g.tractor_drive_axle_x_m >= 0.0) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "geometry.tractor_drive_axle_x_m must be < 0 (rearward of tractor CG)");
  }
  if (g.trailer_axle_group_x_m >= 0.0) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "geometry.trailer_axle_group_x_m must be < 0 (rearward of trailer CG)");
  }
  if (g.tractor_wheelbase_m <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "geometry.tractor_wheelbase_m must be > 0");
  }
  const double computed_wheelbase =
      g.tractor_front_axle_x_m - g.tractor_drive_axle_x_m;
  if (std::abs(computed_wheelbase - g.tractor_wheelbase_m) >
      kWheelbaseConsistencyTolM) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "geometry.tractor_wheelbase_m is inconsistent with "
        "(tractor_front_axle_x_m - tractor_drive_axle_x_m)");
  }
  if (g.tractor_width_m <= 0.0 || g.trailer_width_m <= 0.0 ||
      g.trailer_length_m <= 0.0 || g.tractor_front_overhang_m < 0.0 ||
      g.tractor_rear_overhang_m < 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Vehicle outer body dimensions must be positive");
  }

  // Axle group geometry checks and coordinate consistency.
  Status st = validateAxleGroup(g.tractor_front_axle,
                                "geometry.tractor_front_axle");
  if (!st.ok()) return st;
  st = validateAxleGroup(g.tractor_drive_axle_group,
                         "geometry.tractor_drive_axle_group");
  if (!st.ok()) return st;
  st = validateAxleGroup(g.trailer_axle_group, "geometry.trailer_axle_group");
  if (!st.ok()) return st;

  if (std::abs(g.tractor_front_axle.x_in_body_m - g.tractor_front_axle_x_m) >
          kWheelbaseConsistencyTolM ||
      std::abs(g.tractor_drive_axle_group.x_in_body_m -
               g.tractor_drive_axle_x_m) > kWheelbaseConsistencyTolM ||
      std::abs(g.trailer_axle_group.x_in_body_m - g.trailer_axle_group_x_m) >
          kWheelbaseConsistencyTolM) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "AxleGroupGeometry.x_in_body_m does not match scalar axle x fields");
  }

  if (g.tractor_body_polygon.vertices_m.size() < 3 ||
      signedPolygonArea(g.tractor_body_polygon) <= 0.0) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "geometry.tractor_body_polygon_m must be CCW with positive area");
  }
  if (g.trailer_body_polygon.vertices_m.size() < 3 ||
      signedPolygonArea(g.trailer_body_polygon) <= 0.0) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "geometry.trailer_body_polygon_m must be CCW with positive area");
  }

  // Mass and inertia validation.
  const auto& m = params.mass_properties;
  if (!isFinite(m.tractor_mass_kg) || !isFinite(m.trailer_mass_kg) ||
      !isFinite(m.tractor_yaw_inertia_kgm2) ||
      !isFinite(m.trailer_yaw_inertia_kgm2) ||
      !isFinite(m.tractor_cg_height_m) || !isFinite(m.trailer_cg_height_m)) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "mass_properties contains non-finite values");
  }
  if (m.tractor_mass_kg <= 0.0 || m.trailer_mass_kg <= 0.0 ||
      m.tractor_yaw_inertia_kgm2 <= 0.0 || m.trailer_yaw_inertia_kgm2 <= 0.0 ||
      m.tractor_cg_height_m <= 0.0 || m.trailer_cg_height_m <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "All mass, inertia and CG height values must be > 0");
  }

  // Static normal load sum vs total weight consistency check.
  const double total_weight_n =
      (m.tractor_mass_kg + m.trailer_mass_kg) * kStandardGravityMps2;
  const double sum_static_loads_n =
      g.tractor_front_axle.static_normal_load_n +
      g.tractor_drive_axle_group.static_normal_load_n +
      g.trailer_axle_group.static_normal_load_n;
  if (std::abs(sum_static_loads_n - total_weight_n) >
      kGravityStaticLoadTolFraction * total_weight_n) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "Sum of axle static_normal_load_n deviates >5% from (m1+m2)*g");
  }

  // Tire parameter validation.
  st = validateAxleTire(params.tires.tractor_front, "tires.tractor_front");
  if (!st.ok()) return st;
  st = validateAxleTire(params.tires.tractor_drive_group,
                        "tires.tractor_drive_group");
  if (!st.ok()) return st;
  st = validateAxleTire(params.tires.trailer_axle_group,
                        "tires.trailer_axle_group");
  if (!st.ok()) return st;
  if (!isFinite(params.tires.low_speed_vx_eps_mps) ||
      params.tires.low_speed_vx_eps_mps <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "tires.low_speed_vx_eps_mps must be > 0");
  }

  // Actuator validation.
  const auto& s = params.actuators.steering;
  if (!isFinite(s.time_constant_s) || !isFinite(s.max_steer_angle_rad) ||
      !isFinite(s.max_steer_command_rad) || !isFinite(s.max_steer_rate_radps) ||
      !isFinite(s.steering_ratio)) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "actuators.steering contains non-finite values");
  }
  if (s.time_constant_s <= 0.0 || s.max_steer_angle_rad <= 0.0 ||
      s.max_steer_command_rad <= 0.0 || s.max_steer_rate_radps <= 0.0 ||
      s.steering_ratio <= 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "All steering actuator parameters must be > 0");
  }
  if (s.max_steer_angle_rad > kPi / 2.0 || s.max_steer_command_rad > kPi / 2.0) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "Steering limits must be in radians and <= pi/2 (no degrees allowed)");
  }

  const auto& lon = params.actuators.longitudinal;
  if (!isFinite(lon.max_total_drive_force_n) ||
      !isFinite(lon.max_total_brake_force_n) ||
      !isFinite(lon.max_force_rate_nps) ||
      !isFinite(lon.brake_dist_tractor_front) ||
      !isFinite(lon.brake_dist_tractor_drive) ||
      !isFinite(lon.brake_dist_trailer_axle)) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "actuators.longitudinal contains non-finite values");
  }
  if (lon.max_total_drive_force_n <= 0.0 ||
      lon.max_total_brake_force_n <= 0.0 || lon.max_force_rate_nps <= 0.0) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "Longitudinal actuator force and rate limits must be > 0");
  }
  if (lon.brake_dist_tractor_front < 0.0 ||
      lon.brake_dist_tractor_drive < 0.0 ||
      lon.brake_dist_trailer_axle < 0.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Brake distribution fractions must be >= 0");
  }
  const double brake_sum = lon.brake_dist_tractor_front +
                           lon.brake_dist_tractor_drive +
                           lon.brake_dist_trailer_axle;
  if (std::abs(brake_sum - 1.0) > kBrakeDistSumTol) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "Brake distribution fractions must sum to 1.0");
  }

  // Road friction validation.
  const auto& r = params.road;
  if (!isFinite(r.friction_estimate) || !isFinite(r.friction_confidence) ||
      !isFinite(r.timestamp_sec)) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "road parameters contain non-finite values");
  }
  if (r.friction_estimate <= 0.0 || r.friction_estimate > 1.5) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "road.friction_estimate must be in (0, 1.5]");
  }
  if (r.friction_confidence < 0.0 || r.friction_confidence > 1.0) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "road.friction_confidence must be in [0, 1]");
  }

  // Provenance governance: provisional/unverified sets cannot authorize hard constraints.
  if (params.provenance.source_documents.empty() ||
      isPlaceholderString(params.provenance.measurement_date) ||
      isPlaceholderString(params.provenance.calibration_version)) {
    return Status::Error(ErrorCode::kInvalidVehicleParameter,
                         "provenance metadata is incomplete");
  }
  if (params.provenance.status != ParameterStatus::kVerified &&
      params.provenance.allow_for_hard_constraints) {
    return Status::Error(
        ErrorCode::kInvalidVehicleParameter,
        "Non-verified/provisional parameters cannot set "
        "allow_for_hard_constraints=true");
  }

  return Status::Ok();
}

Result<VehicleParameters> loadVehicleParametersFromYamlString(
    const std::string& yaml_content) {
  YAML::Node root;
  try {
    root = YAML::Load(yaml_content);
  } catch (const YAML::Exception& e) {
    return Result<VehicleParameters>::Error(
        ErrorCode::kInvalidVehicleParameter,
        std::string("YAML parse error: ") + e.what());
  }

  if (!root || !root.IsMap()) {
    return Result<VehicleParameters>::Error(
        ErrorCode::kInvalidVehicleParameter,
        "Top-level YAML document must be a map");
  }

  VehicleParameters params;
  params.content_checksum = computeContentChecksum(yaml_content);

  Status st = readRequiredInt(root, "schema_version", "schema_version",
                              &params.schema_version);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredString(root, "vehicle_id", "vehicle_id", &params.vehicle_id);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredString(root, "parameter_set_id", "parameter_set_id",
                          &params.parameter_set_id);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredString(root, "valid_from", "valid_from", &params.valid_from);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredString(root, "source_revision", "source_revision",
                          &params.source_revision);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredString(root, "payload_condition", "payload_condition",
                          &params.payload_condition);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  // Geometry section.
  YAML::Node geom;
  st = readRequiredNode(root, "geometry", "geometry", &geom);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  auto& g = params.geometry;
  st = readRequiredDouble(geom, "tractor_cg_to_hitch_m",
                          "geometry.tractor_cg_to_hitch_m",
                          &g.tractor_cg_to_hitch_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(geom, "trailer_cg_to_hitch_m",
                          "geometry.trailer_cg_to_hitch_m",
                          &g.trailer_cg_to_hitch_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(geom, "tractor_wheelbase_m",
                          "geometry.tractor_wheelbase_m",
                          &g.tractor_wheelbase_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(geom, "tractor_front_axle_x_m",
                          "geometry.tractor_front_axle_x_m",
                          &g.tractor_front_axle_x_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(geom, "tractor_drive_axle_x_m",
                          "geometry.tractor_drive_axle_x_m",
                          &g.tractor_drive_axle_x_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(geom, "trailer_axle_group_x_m",
                          "geometry.trailer_axle_group_x_m",
                          &g.trailer_axle_group_x_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(geom, "tractor_width_m", "geometry.tractor_width_m",
                          &g.tractor_width_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(geom, "tractor_front_overhang_m",
                          "geometry.tractor_front_overhang_m",
                          &g.tractor_front_overhang_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(geom, "tractor_rear_overhang_m",
                          "geometry.tractor_rear_overhang_m",
                          &g.tractor_rear_overhang_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(geom, "trailer_length_m", "geometry.trailer_length_m",
                          &g.trailer_length_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(geom, "trailer_width_m", "geometry.trailer_width_m",
                          &g.trailer_width_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  st = readAxleGroupGeometry(geom, "tractor_front_axle",
                             "geometry.tractor_front_axle", "tractor_front",
                             &g.tractor_front_axle);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readAxleGroupGeometry(geom, "tractor_drive_axle_group",
                             "geometry.tractor_drive_axle_group",
                             "tractor_drive_group",
                             &g.tractor_drive_axle_group);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readAxleGroupGeometry(geom, "trailer_axle_group",
                             "geometry.trailer_axle_group",
                             "trailer_axle_group", &g.trailer_axle_group);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  st = readPolygon2D(geom, "tractor_body_polygon_m",
                     "geometry.tractor_body_polygon_m",
                     &g.tractor_body_polygon);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readPolygon2D(geom, "trailer_body_polygon_m",
                     "geometry.trailer_body_polygon_m",
                     &g.trailer_body_polygon);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  // Mass properties section.
  YAML::Node mass;
  st = readRequiredNode(root, "mass_properties", "mass_properties", &mass);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  auto& m = params.mass_properties;
  st = readRequiredDouble(mass, "tractor_mass_kg",
                          "mass_properties.tractor_mass_kg",
                          &m.tractor_mass_kg);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(mass, "trailer_mass_kg",
                          "mass_properties.trailer_mass_kg",
                          &m.trailer_mass_kg);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(mass, "tractor_yaw_inertia_kgm2",
                          "mass_properties.tractor_yaw_inertia_kgm2",
                          &m.tractor_yaw_inertia_kgm2);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(mass, "trailer_yaw_inertia_kgm2",
                          "mass_properties.trailer_yaw_inertia_kgm2",
                          &m.trailer_yaw_inertia_kgm2);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(mass, "tractor_cg_height_m",
                          "mass_properties.tractor_cg_height_m",
                          &m.tractor_cg_height_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(mass, "trailer_cg_height_m",
                          "mass_properties.trailer_cg_height_m",
                          &m.trailer_cg_height_m);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  // Tires section.
  YAML::Node tires;
  st = readRequiredNode(root, "tires", "tires", &tires);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readAxleTireParameters(tires, "tractor_front", "tires.tractor_front",
                              &params.tires.tractor_front);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readAxleTireParameters(tires, "tractor_drive_group",
                              "tires.tractor_drive_group",
                              &params.tires.tractor_drive_group);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readAxleTireParameters(tires, "trailer_axle_group",
                              "tires.trailer_axle_group",
                              &params.tires.trailer_axle_group);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(tires, "low_speed_vx_eps_mps",
                          "tires.low_speed_vx_eps_mps",
                          &params.tires.low_speed_vx_eps_mps);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  // Actuators section.
  YAML::Node actuators;
  st = readRequiredNode(root, "actuators", "actuators", &actuators);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  YAML::Node steer;
  st = readRequiredNode(actuators, "steering", "actuators.steering", &steer);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  auto& sp = params.actuators.steering;
  st = readRequiredDouble(steer, "time_constant_s",
                          "actuators.steering.time_constant_s",
                          &sp.time_constant_s);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(steer, "max_steer_angle_rad",
                          "actuators.steering.max_steer_angle_rad",
                          &sp.max_steer_angle_rad);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(steer, "max_steer_command_rad",
                          "actuators.steering.max_steer_command_rad",
                          &sp.max_steer_command_rad);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(steer, "max_steer_rate_radps",
                          "actuators.steering.max_steer_rate_radps",
                          &sp.max_steer_rate_radps);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(steer, "steering_ratio",
                          "actuators.steering.steering_ratio",
                          &sp.steering_ratio);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  YAML::Node lon_node;
  st = readRequiredNode(actuators, "longitudinal", "actuators.longitudinal",
                        &lon_node);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  auto& lp = params.actuators.longitudinal;
  st = readRequiredDouble(lon_node, "max_total_drive_force_n",
                          "actuators.longitudinal.max_total_drive_force_n",
                          &lp.max_total_drive_force_n);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(lon_node, "max_total_brake_force_n",
                          "actuators.longitudinal.max_total_brake_force_n",
                          &lp.max_total_brake_force_n);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(lon_node, "max_force_rate_nps",
                          "actuators.longitudinal.max_force_rate_nps",
                          &lp.max_force_rate_nps);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(lon_node, "brake_dist_tractor_front",
                          "actuators.longitudinal.brake_dist_tractor_front",
                          &lp.brake_dist_tractor_front);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(lon_node, "brake_dist_tractor_drive",
                          "actuators.longitudinal.brake_dist_tractor_drive",
                          &lp.brake_dist_tractor_drive);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(lon_node, "brake_dist_trailer_axle",
                          "actuators.longitudinal.brake_dist_trailer_axle",
                          &lp.brake_dist_trailer_axle);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  // Road section.
  YAML::Node road;
  st = readRequiredNode(root, "road", "road", &road);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(road, "friction_estimate", "road.friction_estimate",
                          &params.road.friction_estimate);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(road, "friction_confidence",
                          "road.friction_confidence",
                          &params.road.friction_confidence);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredDouble(road, "timestamp_sec", "road.timestamp_sec",
                          &params.road.timestamp_sec);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  // Provenance section.
  YAML::Node prov;
  st = readRequiredNode(root, "provenance", "provenance", &prov);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredStringList(prov, "source_documents",
                              "provenance.source_documents",
                              &params.provenance.source_documents);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredString(prov, "measurement_date",
                          "provenance.measurement_date",
                          &params.provenance.measurement_date);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredString(prov, "calibration_version",
                          "provenance.calibration_version",
                          &params.provenance.calibration_version);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  st = readRequiredString(prov, "uncertainty", "provenance.uncertainty",
                          &params.provenance.uncertainty_summary);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  std::string status_str;
  st = readRequiredString(prov, "status", "provenance.status", &status_str);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);
  if (status_str == "verified") {
    params.provenance.status = ParameterStatus::kVerified;
  } else if (status_str == "provisional") {
    params.provenance.status = ParameterStatus::kProvisional;
  } else if (status_str == "unverified") {
    params.provenance.status = ParameterStatus::kUnverified;
  } else {
    return Result<VehicleParameters>::Error(
        ErrorCode::kInvalidVehicleParameter,
        "Unknown provenance.status: " + status_str);
  }

  st = readRequiredBool(prov, "allow_for_hard_constraints",
                        "provenance.allow_for_hard_constraints",
                        &params.provenance.allow_for_hard_constraints);
  if (!st.ok()) return Result<VehicleParameters>::Error(st.code, st.message);

  st = validateVehicleParameters(params);
  if (!st.ok()) {
    return Result<VehicleParameters>::Error(st.code, st.message);
  }
  return Result<VehicleParameters>::Ok(std::move(params));
}

Result<VehicleParameters> loadVehicleParametersFromFile(
    const std::string& yaml_path) {
  std::ifstream ifs(yaml_path);
  if (!ifs.is_open()) {
    return Result<VehicleParameters>::Error(
        ErrorCode::kInvalidVehicleParameter,
        "Unable to open vehicle parameter file: " + yaml_path);
  }
  std::ostringstream buffer;
  buffer << ifs.rdbuf();
  return loadVehicleParametersFromYamlString(buffer.str());
}

}  // namespace truck_dynamic_minco
