#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "truck_dynamic_minco/common/math_utils.hpp"
#include "truck_dynamic_minco/interfaces/c_api.h"

namespace {

struct CsvRow {
  double time_sec{0.0};
  double x1_m{0.0};
  double y1_m{0.0};
  double psi1_rad{0.0};
  double psi2_rad{0.0};
  double vx1_mps{0.0};
  double vy1_mps{0.0};
  double r1_radps{0.0};
  double r2_radps{0.0};
  double delta_actual_rad{0.0};
  double delta_cmd_rad{0.0};
  double fx_cmd_n{0.0};
  double mu{0.8};
};

bool parseCsv(const std::string& path, std::vector<CsvRow>* rows) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) return false;
  std::string line;
  if (!std::getline(ifs, line)) return false;  // header
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string tok;
    std::vector<double> vals;
    while (std::getline(ss, tok, ',')) {
      try {
        vals.push_back(std::stod(tok));
      } catch (...) {
        return false;
      }
    }
    if (vals.size() < 13) return false;
    CsvRow r;
    r.time_sec = vals[0];
    r.x1_m = vals[1];
    r.y1_m = vals[2];
    r.psi1_rad = vals[3];
    r.psi2_rad = vals[4];
    r.vx1_mps = vals[5];
    r.vy1_mps = vals[6];
    r.r1_radps = vals[7];
    r.r2_radps = vals[8];
    r.delta_actual_rad = vals[9];
    r.delta_cmd_rad = vals[10];
    r.fx_cmd_n = vals[11];
    r.mu = vals[12];
    rows->push_back(r);
  }
  return !rows->empty();
}

}  // namespace

// Standalone C++ trip replay CLI for WP0.5 validation.
// Usage: replay_eval_cli <param_yaml> <linear|fiala> <input_trip.csv> <output_replay.csv>
int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "Usage: replay_eval_cli <param_yaml> <linear|fiala> "
                 "<input_trip.csv> <output_replay.csv>\n";
    return 2;
  }

  const std::string yaml_path = argv[1];
  const std::string mode_str = argv[2];
  const std::string input_csv = argv[3];
  const std::string output_csv = argv[4];

  int tire_mode = 0;
  if (mode_str == "linear") {
    tire_mode = 0;
  } else if (mode_str == "fiala") {
    tire_mode = 1;
  } else {
    std::cerr << "Invalid tire mode: " << mode_str << "\n";
    return 2;
  }

  std::vector<CsvRow> rows;
  if (!parseCsv(input_csv, &rows)) {
    std::cerr << "Failed to parse input CSV: " << input_csv << "\n";
    return 1;
  }

  const size_t n = rows.size();
  std::vector<double> t(n), d_cmd(n), fx_cmd(n), mu(n);
  for (size_t i = 0; i < n; ++i) {
    t[i] = rows[i].time_sec;
    d_cmd[i] = rows[i].delta_cmd_rad;
    fx_cmd[i] = rows[i].fx_cmd_n;
    mu[i] = rows[i].mu;
  }

  const Eigen::Vector2d v_world0 =
      truck_dynamic_minco::rotationMatrix2D(rows[0].psi1_rad) *
      Eigen::Vector2d(rows[0].vx1_mps, rows[0].vy1_mps);
  const double q0[4] = {rows[0].x1_m, rows[0].y1_m, rows[0].psi1_rad,
                        rows[0].psi2_rad};
  const double qdot0[4] = {v_world0.x(), v_world0.y(), rows[0].r1_radps,
                           rows[0].r2_radps};

  std::vector<double> x1(n), y1(n), psi1(n), psi2(n), vx1(n), vy1(n), r1(n),
      r2(n), beta(n), delta(n), max_util(n), max_ltr(n);
  TdmReplayOutput out{x1.data(),  y1.data(),   psi1.data(),    psi2.data(),
                      vx1.data(), vy1.data(),  r1.data(),      r2.data(),
                      beta.data(), delta.data(), max_util.data(), max_ltr.data()};

  char err_buf[512];
  const int rc = tdm_simulate_trip(
      yaml_path.c_str(), tire_mode, 1, 1, nullptr, q0, qdot0,
      rows[0].delta_actual_rad, rows[0].fx_cmd_n, n, t.data(), d_cmd.data(),
      fx_cmd.data(), mu.data(), 0.005, &out, err_buf, sizeof(err_buf));
  if (rc != 0) {
    std::cerr << "Replay failed: " << err_buf << "\n";
    return rc;
  }

  std::ofstream ofs(output_csv);
  if (!ofs.is_open()) {
    std::cerr << "Unable to write output CSV: " << output_csv << "\n";
    return 1;
  }
  ofs << std::setprecision(15);
  ofs << "time_sec,x1_m,y1_m,psi1_rad,psi2_rad,vx1_mps,vy1_mps,r1_radps,"
         "r2_radps,beta_rad,delta_actual_rad,max_friction_utilization,"
         "max_abs_ltr\n";
  for (size_t i = 0; i < n; ++i) {
    ofs << t[i] << "," << x1[i] << "," << y1[i] << "," << psi1[i] << ","
        << psi2[i] << "," << vx1[i] << "," << vy1[i] << "," << r1[i] << ","
        << r2[i] << "," << beta[i] << "," << delta[i] << "," << max_util[i]
        << "," << max_ltr[i] << "\n";
  }
  return 0;
}
