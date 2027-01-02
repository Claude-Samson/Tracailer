#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/hitch/hitch_kinematics.hpp"

// Small deterministic CLI helper used by Python/SymPy independent cross-check tests.
// Usage: hitch_eval_cli <yaml_path> X1 Y1 psi1 psi2 X1d Y1d psi1d psi2d
int main(int argc, char** argv) {
  if (argc != 10) {
    std::cerr << "Usage: hitch_eval_cli <yaml> X1 Y1 psi1 psi2 X1d Y1d psi1d psi2d\n";
    return 2;
  }
  const auto res = truck_dynamic_minco::loadVehicleParametersFromFile(argv[1]);
  if (!res.ok()) {
    std::cerr << "Failed to load params: " << res.status.message << "\n";
    return 1;
  }
  truck_dynamic_minco::HitchKinematics hitch(res.value->geometry);
  truck_dynamic_minco::GeneralizedCoordinates q(
      std::stod(argv[2]), std::stod(argv[3]), std::stod(argv[4]),
      std::stod(argv[5]));
  truck_dynamic_minco::GeneralizedVelocity qdot(
      std::stod(argv[6]), std::stod(argv[7]), std::stod(argv[8]),
      std::stod(argv[9]));

  auto printVec = [](const char* name, const Eigen::Vector2d& v) {
    std::cout << name << " " << std::setprecision(17) << v.x() << " " << v.y()
              << "\n";
  };
  auto printJac = [](const char* name,
                     const truck_dynamic_minco::Jacobian2x4& J) {
    std::cout << name;
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 4; ++c) {
        std::cout << " " << std::setprecision(17) << J(r, c);
      }
    }
    std::cout << "\n";
  };

  printVec("p_H", hitch.hitchPositionTractor(q));
  printVec("p2", hitch.trailerCgPosition(q));
  printVec("p_front", hitch.tractorFrontAxlePosition(q));
  printVec("p_drive", hitch.tractorDriveAxlePosition(q));
  printVec("p_trailer_axle", hitch.trailerAxleGroupPosition(q));
  printVec("p2_dot", hitch.trailerCgVelocity(q, qdot));
  printVec("p2_bias", hitch.trailerCgAccelerationBias(q, qdot));
  printJac("J_H", hitch.hitchPositionJacobian(q));
  printJac("J_p2", hitch.trailerCgJacobian(q));
  printJac("J_front", hitch.tractorFrontAxleJacobian(q));
  printJac("J_drive", hitch.tractorDriveAxleJacobian(q));
  printJac("J_trailer_axle", hitch.trailerAxleGroupJacobian(q));
  return 0;
}
