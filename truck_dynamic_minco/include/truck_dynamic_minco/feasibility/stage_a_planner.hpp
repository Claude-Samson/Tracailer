#pragma once

#include <vector>

#include "truck_dynamic_minco/collision/body_collision.hpp"
#include "truck_dynamic_minco/common/types.hpp"
#include "truck_dynamic_minco/feasibility/dynamic_feasibility_validator.hpp"
#include "truck_dynamic_minco/minco/single_trailer_trajectory.hpp"
#include "truck_dynamic_minco/speed_optimizer/speed_profile_optimizer.hpp"

namespace truck_dynamic_minco {

struct StageAPlanConfig {
  double path_sample_ds_m{0.5};
  int max_speed_fallback_attempts{5};
  double fallback_speed_reduction_factor{0.80};
  double fallback_local_window_half_m{25.0};
  double max_compute_time_ms{0.0};  // <= 0 disables wall-clock budget cutoff

  SpeedProfileConfig speed_config{};
  FeasibilityValidationConfig validation_config{};
};

struct StageAPlanResult {
  FeasibilityVerdict verdict{FeasibilityVerdict::kFail};
  ErrorCode error_code{ErrorCode::kOk};
  int attempts_used{0};
  double applied_global_speed_scale{1.0};
  double elapsed_ms{0.0};

  std::vector<GeometricPathSample> geometric_path{};
  SpeedProfileResult speed_profile{};
  DetailedFeasibilityReport feasibility_report{};
};

// Stage A Planner: Quintic MINCO Path + Single-Trailer Propagation + Arc-Length Speed Profile +
// Independent Dynamic Feasibility Validation with Deterministic Speed-Reduction Fallback (WP1.3-1.4).
class StageAPlanner {
 public:
  explicit StageAPlanner(const VehicleParameters& params);

  StageAPlanResult plan(const std::vector<Eigen::Vector2d>& waypoints_m,
                        double start_yaw_rad, double end_yaw_rad,
                        const ValidationInputState& initial_input,
                        const CollisionScene& scene,
                        const StageAPlanConfig& config = {}) const;

 private:
  VehicleParameters params_;
  ArticulatedCollisionChecker collision_checker_;
  SpeedProfileOptimizer speed_optimizer_;
  DynamicFeasibilityValidator validator_;
};

}  // namespace truck_dynamic_minco
