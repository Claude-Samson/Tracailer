#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/vehicle_model/planar_4dof_dynamics.hpp"

// Deterministic CLI evaluator used by Python SymPy & Newton-Euler cross-checks.
// Usage:
//   dynamics_eval_cli <yaml> X1 Y1 psi1 psi2 X1d Y1d psi1d psi2d
//                     delta Fx_f Fy_f Fx_d Fy_d Fx_t Fy_t tau1 tau2
int main(int argc, char** argv) {
  if (argc != 19) {
    std::cerr << "Expected 18 arguments after binary name\n";
    return 2;
  }
  const auto res = truck_dynamic_minco::loadVehicleParametersFromFile(argv[1]);
  if (!res.ok()) {
    std::cerr << "Failed to load params: " << res.status.message << "\n";
    return 1;
  }

  truck_dynamic_minco::Planar4DofDynamics dyn(*res.value);
  truck_dynamic_minco::GeneralizedCoordinates q(
      std::stod(argv[2]), std::stod(argv[3]), std::stod(argv[4]),
      std::stod(argv[5]));
  truck_dynamic_minco::GeneralizedVelocity qdot(
      std::stod(argv[6]), std::stod(argv[7]), std::stod(argv[8]),
      std::stod(argv[9]));

  truck_dynamic_minco::AxleGroupWheelForces wf;
  wf.front_steer_rad = std::stod(argv[10]);
  wf.tractor_front_wheel_n =
      Eigen::Vector2d(std::stod(argv[11]), std::stod(argv[12]));
  wf.tractor_drive_wheel_n =
      Eigen::Vector2d(std::stod(argv[13]), std::stod(argv[14]));
  wf.trailer_axle_wheel_n =
      Eigen::Vector2d(std::stod(argv[15]), std::stod(argv[16]));
  wf.tractor_yaw_moment_nm = std::stod(argv[17]);
  wf.trailer_yaw_moment_nm = std::stod(argv[18]);

  const Eigen::Matrix4d M = dyn.massMatrix(q);
  const Eigen::Vector4d h = dyn.coriolisVector(q, qdot);
  const auto eval_res = dyn.evaluateAxleForwardDynamics(q, qdot, wf);
  if (!eval_res.ok()) {
    std::cerr << "Dynamics eval failed: " << eval_res.status.message << "\n";
    return 1;
  }
  const auto& ev = *eval_res.value;

  std::cout << std::setprecision(17);
  std::cout << "M";
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) std::cout << " " << M(r, c);
  std::cout << "\n";

  std::cout << "h";
  for (int i = 0; i < 4; ++i) std::cout << " " << h(i);
  std::cout << "\n";

  std::cout << "Q";
  for (int i = 0; i < 4; ++i) std::cout << " " << ev.generalized_force_Q(i);
  std::cout << "\n";

  std::cout << "qddot";
  for (int i = 0; i < 4; ++i) std::cout << " " << ev.qddot(i);
  std::cout << "\n";

  std::cout << "F_H " << ev.hitch_force_on_trailer_world_n.x() << " "
            << ev.hitch_force_on_trailer_world_n.y() << "\n";
  std::cout << "a2 " << ev.trailer_cg_accel_world_mps2.x() << " "
            << ev.trailer_cg_accel_world_mps2.y() << "\n";
  std::cout << "T " << ev.kinetic_energy_j << "\n";
  return 0;
}
