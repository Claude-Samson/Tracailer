#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/vehicle_model/articulated_truck_model.hpp"

// Deterministic closed-loop simulation CLI for Python cross-checking.
// Usage:
//   truck_sim_cli <yaml> <linear|fiala> <vx0> <delta_cmd> <fx_cmd> <mu> <dt> <steps>
int main(int argc, char** argv) {
  if (argc != 9) {
    std::cerr << "Usage: truck_sim_cli <yaml> <linear|fiala> <vx0> <delta_cmd> "
                 "<fx_cmd> <mu> <dt> <steps>\n";
    return 2;
  }

  const auto res = truck_dynamic_minco::loadVehicleParametersFromFile(argv[1]);
  if (!res.ok()) {
    std::cerr << "Load failed: " << res.status.message << "\n";
    return 1;
  }

  truck_dynamic_minco::TruckModelOptions opts;
  const std::string mode = argv[2];
  if (mode == "linear") {
    opts.tire_model_type = truck_dynamic_minco::TireModelType::kLinear;
  } else if (mode == "fiala") {
    opts.tire_model_type = truck_dynamic_minco::TireModelType::kFialaNonlinear;
  } else {
    std::cerr << "Unknown tire mode: " << mode << "\n";
    return 2;
  }
  opts.enable_quasi_static_load_transfer = true;
  opts.enable_rolling_resistance = true;

  const double vx0 = std::stod(argv[3]);
  const double delta_cmd = std::stod(argv[4]);
  const double fx_cmd = std::stod(argv[5]);
  const double mu = std::stod(argv[6]);
  const double dt = std::stod(argv[7]);
  const int steps = std::stoi(argv[8]);

  truck_dynamic_minco::ArticulatedTruckModel model(*res.value, opts);
  truck_dynamic_minco::ExtendedTruckState s;
  s.q = truck_dynamic_minco::GeneralizedCoordinates::Zero();
  s.qdot = truck_dynamic_minco::GeneralizedVelocity(vx0, 0.0, 0.0, 0.0);

  truck_dynamic_minco::TruckControlCommand cmd;
  cmd.steering_command_rad = delta_cmd;
  cmd.longitudinal_force_command_n = fx_cmd;
  cmd.road_friction_mu_override = mu;

  for (int k = 0; k < steps; ++k) {
    const auto next = model.stepRK4(s, cmd, dt);
    if (!next.ok()) {
      std::cerr << "RK4 failed: " << next.status.message << "\n";
      return 1;
    }
    s = *next.value;
  }

  const auto snap = model.evaluate(s, cmd);
  if (!snap.ok()) {
    std::cerr << "Evaluate failed: " << snap.status.message << "\n";
    return 1;
  }

  std::cout << std::setprecision(17);
  std::cout << "q " << s.q(0) << " " << s.q(1) << " " << s.q(2) << " "
            << s.q(3) << "\n";
  std::cout << "qdot " << s.qdot(0) << " " << s.qdot(1) << " " << s.qdot(2)
            << " " << s.qdot(3) << "\n";
  std::cout << "delta " << s.steering_actual_rad << "\n";
  std::cout << "fx_actual " << s.longitudinal_force_actual_n << "\n";
  std::cout << "max_util " << snap.value->max_tire_friction_utilization << "\n";
  std::cout << "max_ltr " << snap.value->max_abs_load_transfer_ratio << "\n";
  std::cout << "F_H " << snap.value->rigid_body.hitch_force_on_trailer_world_n.x()
            << " " << snap.value->rigid_body.hitch_force_on_trailer_world_n.y()
            << "\n";
  return 0;
}
