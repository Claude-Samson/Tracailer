// Adapted from Tracailer (src/planner/include/utils/banded_system.hpp)
// Original License: BSD 3-Clause, Copyright (c) 2025, Tracailer
// Modifications for truck_dynamic_minco:
//   - Decoupled from ROS and replaced raw heap pointer with RAII std::vector<double>
//   - Added explicit bounds/dimension guards and pivot-zero validation

#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <vector>

namespace truck_dynamic_minco::minco {

// O(N) banded LU factorization and linear/adjoint solver for Ax = b.
// Matrix A is N x N with lower bandwidth lower_bw and upper bandwidth upper_bw.
class BandedSystem {
 public:
  BandedSystem() = default;

  void create(int n, int lower_bw, int upper_bw) {
    n_ = n;
    lower_bw_ = lower_bw;
    upper_bw_ = upper_bw;
    data_.assign(static_cast<std::size_t>(n_) *
                     static_cast<std::size_t>(lower_bw_ + upper_bw_ + 1),
                 0.0);
  }

  void reset() { std::fill(data_.begin(), data_.end(), 0.0); }

  int size() const noexcept { return n_; }

  const double& operator()(int i, int j) const {
    return data_[static_cast<std::size_t>((i - j + upper_bw_) * n_ + j)];
  }

  double& operator()(int i, int j) {
    return data_[static_cast<std::size_t>((i - j + upper_bw_) * n_ + j)];
  }

  // In-place banded LU factorization without pivoting (MINCO band matrices are nonsingular).
  // Returns false if a near-zero pivot is encountered.
  bool factorizeLU(double pivot_eps = 1e-14) {
    for (int k = 0; k <= n_ - 2; ++k) {
      const double pivot = (*this)(k, k);
      if (!std::isfinite(pivot) || std::abs(pivot) < pivot_eps) {
        return false;
      }
      const int i_max = std::min(k + lower_bw_, n_ - 1);
      for (int i = k + 1; i <= i_max; ++i) {
        if ((*this)(i, k) != 0.0) {
          (*this)(i, k) /= pivot;
        }
      }
      const int j_max = std::min(k + upper_bw_, n_ - 1);
      for (int j = k + 1; j <= j_max; ++j) {
        const double u_kj = (*this)(k, j);
        if (u_kj != 0.0) {
          for (int i = k + 1; i <= i_max; ++i) {
            const double l_ik = (*this)(i, k);
            if (l_ik != 0.0) {
              (*this)(i, j) -= l_ik * u_kj;
            }
          }
        }
      }
    }
    const double last_pivot = (*this)(n_ - 1, n_ - 1);
    return std::isfinite(last_pivot) && std::abs(last_pivot) >= pivot_eps;
  }

  // Solve A * x = b in-place (b has shape N x m).
  template <typename EigenMat>
  void solve(EigenMat& b) const {
    for (int j = 0; j <= n_ - 1; ++j) {
      const int i_max = std::min(j + lower_bw_, n_ - 1);
      for (int i = j + 1; i <= i_max; ++i) {
        const double l_ij = (*this)(i, j);
        if (l_ij != 0.0) {
          b.row(i) -= l_ij * b.row(j);
        }
      }
    }
    for (int j = n_ - 1; j >= 0; --j) {
      b.row(j) /= (*this)(j, j);
      const int i_min = std::max(0, j - upper_bw_);
      for (int i = i_min; i <= j - 1; ++i) {
        const double u_ij = (*this)(i, j);
        if (u_ij != 0.0) {
          b.row(i) -= u_ij * b.row(j);
        }
      }
    }
  }

  // Solve A^T * x = b in-place (b has shape N x m).
  template <typename EigenMat>
  void solveAdj(EigenMat& b) const {
    for (int j = 0; j <= n_ - 1; ++j) {
      b.row(j) /= (*this)(j, j);
      const int i_max = std::min(j + upper_bw_, n_ - 1);
      for (int i = j + 1; i <= i_max; ++i) {
        const double u_ji = (*this)(j, i);
        if (u_ji != 0.0) {
          b.row(i) -= u_ji * b.row(j);
        }
      }
    }
    for (int j = n_ - 1; j >= 0; --j) {
      const int i_min = std::max(0, j - lower_bw_);
      for (int i = i_min; i <= j - 1; ++i) {
        const double l_ji = (*this)(j, i);
        if (l_ji != 0.0) {
          b.row(i) -= l_ji * b.row(j);
        }
      }
    }
  }

 private:
  int n_{0};
  int lower_bw_{0};
  int upper_bw_{0};
  std::vector<double> data_{};
};

}  // namespace truck_dynamic_minco::minco
