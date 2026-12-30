#pragma once

#include <Eigen/Core>
#include <cmath>

namespace truck_dynamic_minco {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kStandardGravityMps2 = 9.80665;

inline bool isFinite(double x) noexcept { return std::isfinite(x); }

template <typename Derived>
inline bool isFiniteMatrix(const Eigen::MatrixBase<Derived>& m) noexcept {
  return m.array().isFinite().all();
}

// 2D counterclockwise rotation matrix R(psi): body frame -> world frame.
// R(psi) = [[cos(psi), -sin(psi)], [sin(psi), cos(psi)]]
inline Eigen::Matrix2d rotationMatrix2D(double psi_rad) noexcept {
  const double c = std::cos(psi_rad);
  const double s = std::sin(psi_rad);
  Eigen::Matrix2d R;
  R << c, -s, s, c;
  return R;
}

// Derivative dR(psi)/dpsi = [[-sin(psi), -cos(psi)], [cos(psi), -sin(psi)]].
inline Eigen::Matrix2d rotationMatrix2DDerivative(double psi_rad) noexcept {
  const double c = std::cos(psi_rad);
  const double s = std::sin(psi_rad);
  Eigen::Matrix2d dR;
  dR << -s, -c, c, -s;
  return dR;
}

// Unit heading vector e(psi) = [cos(psi), sin(psi)]^T.
inline Eigen::Vector2d headingUnitVector(double psi_rad) noexcept {
  return Eigen::Vector2d(std::cos(psi_rad), std::sin(psi_rad));
}

// First derivative de(psi)/dpsi = [-sin(psi), cos(psi)]^T.
inline Eigen::Vector2d headingUnitVectorDerivative(double psi_rad) noexcept {
  return Eigen::Vector2d(-std::sin(psi_rad), std::cos(psi_rad));
}

// Second derivative d^2 e(psi)/dpsi^2 = -e(psi).
inline Eigen::Vector2d headingUnitVectorSecondDerivative(
    double psi_rad) noexcept {
  return -headingUnitVector(psi_rad);
}

// Wrap angle strictly into (-pi, pi].
inline double wrapAngle(double angle_rad) noexcept {
  if (!std::isfinite(angle_rad)) {
    return angle_rad;
  }
  double wrapped = std::fmod(angle_rad + kPi, kTwoPi);
  if (wrapped <= 0.0) {
    wrapped += kTwoPi;
  }
  wrapped -= kPi;
  // Map -0.0 or exact -pi to +pi to guarantee (-pi, pi].
  if (wrapped <= -kPi) {
    wrapped = kPi;
  }
  return wrapped;
}

// Shortest signed angular difference wrap(a - b) in (-pi, pi].
inline double angleDiff(double a_rad, double b_rad) noexcept {
  return wrapAngle(a_rad - b_rad);
}

// Continuous angle unwrapping relative to a previous unwrapped reference angle.
inline double unwrapAngle(double prev_unwrapped_rad,
                          double current_wrapped_rad) noexcept {
  return prev_unwrapped_rad + angleDiff(current_wrapped_rad, prev_unwrapped_rad);
}

}  // namespace truck_dynamic_minco
