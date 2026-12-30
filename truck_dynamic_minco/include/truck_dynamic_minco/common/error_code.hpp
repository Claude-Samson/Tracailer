#pragma once

#include <optional>
#include <string>
#include <utility>

namespace truck_dynamic_minco {

// Stable error codes defined in docs/truck_dynamic_minco/03_SOFTWARE_ARCHITECTURE.md §6.
enum class ErrorCode {
  kOk = 0,
  kInvalidInputState,
  kStaleState,
  kInvalidVehicleParameter,
  kHitchGeometryInconsistent,
  kInitialStateInCollision,
  kNoGeometricPath,
  kNoDynamicFeasibleSpeedProfile,
  kNlpInfeasible,
  kSolverTimeout,
  kDynamicsResidualTooLarge,
  kTireForceLimit,
  kSteeringLimit,
  kArticulationLimit,
  kRoadBoundaryViolation,
  kTractorCollision,
  kTrailerCollision,
  kSweepCollision,
  kIndependentValidationFailed,
};

inline const char* toString(ErrorCode code) noexcept {
  switch (code) {
    case ErrorCode::kOk:
      return "OK";
    case ErrorCode::kInvalidInputState:
      return "INVALID_INPUT_STATE";
    case ErrorCode::kStaleState:
      return "STALE_STATE";
    case ErrorCode::kInvalidVehicleParameter:
      return "INVALID_VEHICLE_PARAMETER";
    case ErrorCode::kHitchGeometryInconsistent:
      return "HITCH_GEOMETRY_INCONSISTENT";
    case ErrorCode::kInitialStateInCollision:
      return "INITIAL_STATE_IN_COLLISION";
    case ErrorCode::kNoGeometricPath:
      return "NO_GEOMETRIC_PATH";
    case ErrorCode::kNoDynamicFeasibleSpeedProfile:
      return "NO_DYNAMIC_FEASIBLE_SPEED_PROFILE";
    case ErrorCode::kNlpInfeasible:
      return "NLP_INFEASIBLE";
    case ErrorCode::kSolverTimeout:
      return "SOLVER_TIMEOUT";
    case ErrorCode::kDynamicsResidualTooLarge:
      return "DYNAMICS_RESIDUAL_TOO_LARGE";
    case ErrorCode::kTireForceLimit:
      return "TIRE_FORCE_LIMIT";
    case ErrorCode::kSteeringLimit:
      return "STEERING_LIMIT";
    case ErrorCode::kArticulationLimit:
      return "ARTICULATION_LIMIT";
    case ErrorCode::kRoadBoundaryViolation:
      return "ROAD_BOUNDARY_VIOLATION";
    case ErrorCode::kTractorCollision:
      return "TRACTOR_COLLISION";
    case ErrorCode::kTrailerCollision:
      return "TRAILER_COLLISION";
    case ErrorCode::kSweepCollision:
      return "SWEEP_COLLISION";
    case ErrorCode::kIndependentValidationFailed:
      return "INDEPENDENT_VALIDATION_FAILED";
  }
  return "UNKNOWN_ERROR";
}

struct Status {
  ErrorCode code{ErrorCode::kOk};
  std::string message{};

  bool ok() const noexcept { return code == ErrorCode::kOk; }

  static Status Ok() { return Status{ErrorCode::kOk, {}}; }

  static Status Error(ErrorCode c, std::string msg) {
    return Status{c, std::move(msg)};
  }
};

template <typename T>
struct Result {
  Status status{Status::Ok()};
  std::optional<T> value{};

  bool ok() const noexcept { return status.ok() && value.has_value(); }

  static Result<T> Ok(T val) {
    Result<T> r;
    r.status = Status::Ok();
    r.value = std::move(val);
    return r;
  }

  static Result<T> Error(ErrorCode code, std::string msg) {
    Result<T> r;
    r.status = Status::Error(code, std::move(msg));
    r.value = std::nullopt;
    return r;
  }
};

}  // namespace truck_dynamic_minco
