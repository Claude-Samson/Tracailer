// Adapted from Tracailer (src/planner/include/utils/minco.hpp)
// Original License: BSD 3-Clause, Copyright (c) 2025, Tracailer
// Modifications for truck_dynamic_minco:
//   - Completely decoupled from ROS (<ros/ros.h> removed) and RootFinder
//   - Extracted minimal quintic MINCO (Order=5, C^2 continuous + C^3/C^4 optimality)
//   - Added explicit Status/Result validation for segment counts, durations, and finiteness
//   - Added snap (4th derivative) evaluation and clean ascending-power internal helpers

#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <vector>

#include "truck_dynamic_minco/common/error_code.hpp"
#include "truck_dynamic_minco/common/math_utils.hpp"
#include "truck_dynamic_minco/minco/banded_system.hpp"

namespace truck_dynamic_minco::minco {

// Polynomial coefficients stored in descending powers of local time tau in [0, duration]:
//   p(tau) = cMat.col(0) * tau^Order + ... + cMat.col(Order)
template <int Dim, int Order>
using CoefficientMat = Eigen::Matrix<double, Dim, Order + 1>;

template <int Dim, int Order>
class Piece {
 public:
  using VecD = Eigen::Matrix<double, Dim, 1>;

  Piece() = default;

  Piece(double duration, const CoefficientMat<Dim, Order>& coeff_mat)
      : duration_(duration), coeff_mat_(coeff_mat) {}

  static constexpr int dim() noexcept { return Dim; }
  static constexpr int order() noexcept { return Order; }

  double duration() const noexcept { return duration_; }
  const CoefficientMat<Dim, Order>& coeffMat() const noexcept {
    return coeff_mat_;
  }

  VecD getPos(double tau) const noexcept {
    VecD val = VecD::Zero();
    double tn = 1.0;
    for (int i = Order; i >= 0; --i) {
      val += tn * coeff_mat_.col(i);
      tn *= tau;
    }
    return val;
  }

  VecD getVel(double tau) const noexcept {
    VecD val = VecD::Zero();
    double tn = 1.0;
    int n = 1;
    for (int i = Order - 1; i >= 0; --i) {
      val += static_cast<double>(n) * tn * coeff_mat_.col(i);
      tn *= tau;
      ++n;
    }
    return val;
  }

  VecD getAcc(double tau) const noexcept {
    VecD val = VecD::Zero();
    double tn = 1.0;
    int m = 1;
    int n = 2;
    for (int i = Order - 2; i >= 0; --i) {
      val += static_cast<double>(m * n) * tn * coeff_mat_.col(i);
      tn *= tau;
      ++m;
      ++n;
    }
    return val;
  }

  VecD getJer(double tau) const noexcept {
    VecD val = VecD::Zero();
    double tn = 1.0;
    int k = 1;
    int m = 2;
    int n = 3;
    for (int i = Order - 3; i >= 0; --i) {
      val += static_cast<double>(k * m * n) * tn * coeff_mat_.col(i);
      tn *= tau;
      ++k;
      ++m;
      ++n;
    }
    return val;
  }

  VecD getSnap(double tau) const noexcept {
    static_assert(Order >= 4, "Order must be >= 4 for snap evaluation");
    VecD val = VecD::Zero();
    double tn = 1.0;
    int a = 1, b = 2, c = 3, d = 4;
    for (int i = Order - 4; i >= 0; --i) {
      val += static_cast<double>(a * b * c * d) * tn * coeff_mat_.col(i);
      tn *= tau;
      ++a;
      ++b;
      ++c;
      ++d;
    }
    return val;
  }

 private:
  double duration_{0.0};
  CoefficientMat<Dim, Order> coeff_mat_{CoefficientMat<Dim, Order>::Zero()};
};

template <int Dim, int Order>
class PolyTrajectory {
 public:
  using VecD = Eigen::Matrix<double, Dim, 1>;

  PolyTrajectory() = default;

  PolyTrajectory(const std::vector<double>& durations,
                 const std::vector<CoefficientMat<Dim, Order>>& coeff_mats) {
    const std::size_t n = std::min(durations.size(), coeff_mats.size());
    pieces_.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      pieces_.emplace_back(durations[i], coeff_mats[i]);
    }
  }

  int pieceNum() const noexcept { return static_cast<int>(pieces_.size()); }
  bool empty() const noexcept { return pieces_.empty(); }

  void clear() { pieces_.clear(); }
  void reserve(int n) { pieces_.reserve(static_cast<std::size_t>(n)); }
  void emplaceBack(double dur, const CoefficientMat<Dim, Order>& c_mat) {
    pieces_.emplace_back(dur, c_mat);
  }

  const Piece<Dim, Order>& operator[](int idx) const {
    return pieces_[static_cast<std::size_t>(idx)];
  }

  Eigen::VectorXd durations() const {
    Eigen::VectorXd d(pieceNum());
    for (int i = 0; i < pieceNum(); ++i) {
      d(i) = pieces_[static_cast<std::size_t>(i)].duration();
    }
    return d;
  }

  double totalDuration() const noexcept {
    double sum = 0.0;
    for (const auto& p : pieces_) sum += p.duration();
    return sum;
  }

  // Locate segment index and convert global time t into local time tau in [0, duration].
  // Clamps out-of-range t cleanly to [0, totalDuration].
  int locatePieceIdx(double& t) const noexcept {
    const int n = pieceNum();
    if (n <= 0) return -1;
    if (t <= 0.0) {
      t = 0.0;
      return 0;
    }
    int idx = 0;
    for (; idx < n; ++idx) {
      const double dur = pieces_[static_cast<std::size_t>(idx)].duration();
      if (t <= dur) {
        return idx;
      }
      t -= dur;
    }
    idx = n - 1;
    t = pieces_[static_cast<std::size_t>(idx)].duration();
    return idx;
  }

  VecD getPos(double t) const noexcept {
    const int idx = locatePieceIdx(t);
    return pieces_[static_cast<std::size_t>(idx)].getPos(t);
  }

  VecD getVel(double t) const noexcept {
    const int idx = locatePieceIdx(t);
    return pieces_[static_cast<std::size_t>(idx)].getVel(t);
  }

  VecD getAcc(double t) const noexcept {
    const int idx = locatePieceIdx(t);
    return pieces_[static_cast<std::size_t>(idx)].getAcc(t);
  }

  VecD getJer(double t) const noexcept {
    const int idx = locatePieceIdx(t);
    return pieces_[static_cast<std::size_t>(idx)].getJer(t);
  }

  VecD getSnap(double t) const noexcept {
    const int idx = locatePieceIdx(t);
    return pieces_[static_cast<std::size_t>(idx)].getSnap(t);
  }

 private:
  std::vector<Piece<Dim, Order>> pieces_{};
};

// Minimum-jerk (quintic, Order=5) MINCO trajectory parameterization.
// Maps (headPVA, tailPVA, intermediate waypoints inPs, segment durations ts)
// linearly and in O(N) time to C^2-continuous, C^3/C^4-optimal piecewise quintic polynomials,
// and propagates gradients dK/d(C, T) -> dW/d(P, T, tailPVA) via the banded adjoint system.
template <int Dim>
class MinJerkOpt {
 public:
  using BoundaryPVA = Eigen::Matrix<double, Dim, 3>;
  using WeightVec = Eigen::Matrix<double, Dim, 1>;

  MinJerkOpt() { energy_weights_.setOnes(); }

  Status reset(int piece_num) {
    return reset(piece_num, WeightVec::Ones());
  }

  Status reset(int piece_num, const WeightVec& weights) {
    if (piece_num <= 0) {
      return Status::Error(ErrorCode::kInvalidInputState,
                           "MinJerkOpt piece_num must be >= 1");
    }
    if (!isFiniteMatrix(weights) || (weights.array() < 0.0).any()) {
      return Status::Error(ErrorCode::kInvalidInputState,
                           "MinJerkOpt energy weights must be finite and >= 0");
    }
    n_ = piece_num;
    A_.create(6 * n_, 6, 6);
    c_.resize(6 * n_, Dim);
    t1_.resize(n_);
    t2_.resize(n_);
    t3_.resize(n_);
    t4_.resize(n_);
    t5_.resize(n_);
    energy_weights_ = weights;
    generated_ = false;
    return Status::Ok();
  }

  // Solve for polynomial coefficients from boundary states, N-1 intermediate waypoints, and N durations.
  // For N == 1, in_ps must have 0 columns (or empty matrix).
  Status generate(const BoundaryPVA& head_pva, const BoundaryPVA& tail_pva,
                  const Eigen::Matrix<double, Dim, Eigen::Dynamic>& in_ps,
                  const Eigen::VectorXd& ts) {
    if (n_ <= 0) {
      return Status::Error(ErrorCode::kInvalidInputState,
                           "MinJerkOpt::reset must be called before generate");
    }
    if (ts.size() != n_) {
      return Status::Error(ErrorCode::kInvalidInputState,
                           "Segment durations size mismatch");
    }
    if (in_ps.cols() != n_ - 1) {
      return Status::Error(ErrorCode::kInvalidInputState,
                           "Intermediate waypoints must have N-1 columns");
    }
    if (!isFiniteMatrix(head_pva) || !isFiniteMatrix(tail_pva) ||
        !isFiniteMatrix(in_ps) || !isFiniteMatrix(ts) ||
        (ts.array() <= 0.0).any()) {
      return Status::Error(
          ErrorCode::kInvalidInputState,
          "Non-finite inputs or non-positive segment durations in MinJerkOpt");
    }

    t1_ = ts;
    t2_ = t1_.cwiseProduct(t1_);
    t3_ = t2_.cwiseProduct(t1_);
    t4_ = t2_.cwiseProduct(t2_);
    t5_ = t4_.cwiseProduct(t1_);

    A_.reset();
    c_.setZero();

    A_(0, 0) = 1.0;
    A_(1, 1) = 1.0;
    A_(2, 2) = 2.0;
    c_.row(0) = head_pva.col(0).transpose();
    c_.row(1) = head_pva.col(1).transpose();
    c_.row(2) = head_pva.col(2).transpose();

    for (int i = 0; i < n_ - 1; ++i) {
      A_(6 * i + 3, 6 * i + 3) = 6.0;
      A_(6 * i + 3, 6 * i + 4) = 24.0 * t1_(i);
      A_(6 * i + 3, 6 * i + 5) = 60.0 * t2_(i);
      A_(6 * i + 3, 6 * i + 9) = -6.0;

      A_(6 * i + 4, 6 * i + 4) = 24.0;
      A_(6 * i + 4, 6 * i + 5) = 120.0 * t1_(i);
      A_(6 * i + 4, 6 * i + 10) = -24.0;

      A_(6 * i + 5, 6 * i) = 1.0;
      A_(6 * i + 5, 6 * i + 1) = t1_(i);
      A_(6 * i + 5, 6 * i + 2) = t2_(i);
      A_(6 * i + 5, 6 * i + 3) = t3_(i);
      A_(6 * i + 5, 6 * i + 4) = t4_(i);
      A_(6 * i + 5, 6 * i + 5) = t5_(i);

      A_(6 * i + 6, 6 * i) = 1.0;
      A_(6 * i + 6, 6 * i + 1) = t1_(i);
      A_(6 * i + 6, 6 * i + 2) = t2_(i);
      A_(6 * i + 6, 6 * i + 3) = t3_(i);
      A_(6 * i + 6, 6 * i + 4) = t4_(i);
      A_(6 * i + 6, 6 * i + 5) = t5_(i);
      A_(6 * i + 6, 6 * i + 6) = -1.0;

      A_(6 * i + 7, 6 * i + 1) = 1.0;
      A_(6 * i + 7, 6 * i + 2) = 2.0 * t1_(i);
      A_(6 * i + 7, 6 * i + 3) = 3.0 * t2_(i);
      A_(6 * i + 7, 6 * i + 4) = 4.0 * t3_(i);
      A_(6 * i + 7, 6 * i + 5) = 5.0 * t4_(i);
      A_(6 * i + 7, 6 * i + 7) = -1.0;

      A_(6 * i + 8, 6 * i + 2) = 2.0;
      A_(6 * i + 8, 6 * i + 3) = 6.0 * t1_(i);
      A_(6 * i + 8, 6 * i + 4) = 12.0 * t2_(i);
      A_(6 * i + 8, 6 * i + 5) = 20.0 * t3_(i);
      A_(6 * i + 8, 6 * i + 8) = -2.0;

      c_.row(6 * i + 5) = in_ps.col(i).transpose();
    }

    A_(6 * n_ - 3, 6 * n_ - 6) = 1.0;
    A_(6 * n_ - 3, 6 * n_ - 5) = t1_(n_ - 1);
    A_(6 * n_ - 3, 6 * n_ - 4) = t2_(n_ - 1);
    A_(6 * n_ - 3, 6 * n_ - 3) = t3_(n_ - 1);
    A_(6 * n_ - 3, 6 * n_ - 2) = t4_(n_ - 1);
    A_(6 * n_ - 3, 6 * n_ - 1) = t5_(n_ - 1);

    A_(6 * n_ - 2, 6 * n_ - 5) = 1.0;
    A_(6 * n_ - 2, 6 * n_ - 4) = 2.0 * t1_(n_ - 1);
    A_(6 * n_ - 2, 6 * n_ - 3) = 3.0 * t2_(n_ - 1);
    A_(6 * n_ - 2, 6 * n_ - 2) = 4.0 * t3_(n_ - 1);
    A_(6 * n_ - 2, 6 * n_ - 1) = 5.0 * t4_(n_ - 1);

    A_(6 * n_ - 1, 6 * n_ - 4) = 2.0;
    A_(6 * n_ - 1, 6 * n_ - 3) = 6.0 * t1_(n_ - 1);
    A_(6 * n_ - 1, 6 * n_ - 2) = 12.0 * t2_(n_ - 1);
    A_(6 * n_ - 1, 6 * n_ - 1) = 20.0 * t3_(n_ - 1);

    c_.row(6 * n_ - 3) = tail_pva.col(0).transpose();
    c_.row(6 * n_ - 2) = tail_pva.col(1).transpose();
    c_.row(6 * n_ - 1) = tail_pva.col(2).transpose();

    if (!A_.factorizeLU()) {
      generated_ = false;
      return Status::Error(ErrorCode::kNlpInfeasible,
                           "Banded LU factorization failed in MinJerkOpt");
    }
    A_.solve(c_);
    if (!isFiniteMatrix(c_)) {
      generated_ = false;
      return Status::Error(ErrorCode::kNlpInfeasible,
                           "Non-finite polynomial coefficients in MinJerkOpt");
    }
    generated_ = true;
    return Status::Ok();
  }

  PolyTrajectory<Dim, 5> getTraj() const {
    PolyTrajectory<Dim, 5> traj;
    traj.reserve(n_);
    for (int i = 0; i < n_; ++i) {
      traj.emplaceBack(
          t1_(i), c_.template block<6, Dim>(6 * i, 0).transpose().rowwise().reverse());
    }
    return traj;
  }

  const Eigen::MatrixXd& coeffs() const noexcept { return c_; }
  int pieceNum() const noexcept { return n_; }

  // Weighted integral of squared jerk: J = sum_i int_0^{T_i} j(t)^T W j(t) dt.
  double getTrajJerkCost() const noexcept {
    const auto W = energy_weights_.asDiagonal();
    double energy = 0.0;
    for (int i = 0; i < n_; ++i) {
      energy += 36.0 * (c_.row(6 * i + 3) * W).dot(c_.row(6 * i + 3)) * t1_(i) +
                144.0 * (c_.row(6 * i + 4) * W).dot(c_.row(6 * i + 3)) * t2_(i) +
                192.0 * (c_.row(6 * i + 4) * W).dot(c_.row(6 * i + 4)) * t3_(i) +
                240.0 * (c_.row(6 * i + 5) * W).dot(c_.row(6 * i + 3)) * t3_(i) +
                720.0 * (c_.row(6 * i + 5) * W).dot(c_.row(6 * i + 4)) * t4_(i) +
                720.0 * (c_.row(6 * i + 5) * W).dot(c_.row(6 * i + 5)) * t5_(i);
    }
    return energy;
  }

  // Analytical gradients dJ/dC and dJ/dT of the jerk energy functional.
  void calJerkGradCT(Eigen::MatrixXd& gdC, Eigen::VectorXd& gdT) const {
    const auto W = energy_weights_.asDiagonal();
    gdC.resize(6 * n_, Dim);
    gdT.resize(n_);
    for (int i = 0; i < n_; ++i) {
      gdC.row(6 * i + 5) = 240.0 * c_.row(6 * i + 3) * W * t3_(i) +
                           720.0 * c_.row(6 * i + 4) * W * t4_(i) +
                           1440.0 * c_.row(6 * i + 5) * W * t5_(i);
      gdC.row(6 * i + 4) = 144.0 * c_.row(6 * i + 3) * W * t2_(i) +
                           384.0 * c_.row(6 * i + 4) * W * t3_(i) +
                           720.0 * c_.row(6 * i + 5) * W * t4_(i);
      gdC.row(6 * i + 3) = 72.0 * c_.row(6 * i + 3) * W * t1_(i) +
                           144.0 * c_.row(6 * i + 4) * W * t2_(i) +
                           240.0 * c_.row(6 * i + 5) * W * t3_(i);
      gdC.template block<3, Dim>(6 * i, 0).setZero();

      gdT(i) = 36.0 * (c_.row(6 * i + 3) * W).dot(c_.row(6 * i + 3)) +
               288.0 * (c_.row(6 * i + 4) * W).dot(c_.row(6 * i + 3)) * t1_(i) +
               576.0 * (c_.row(6 * i + 4) * W).dot(c_.row(6 * i + 4)) * t2_(i) +
               720.0 * (c_.row(6 * i + 5) * W).dot(c_.row(6 * i + 3)) * t2_(i) +
               2880.0 * (c_.row(6 * i + 5) * W).dot(c_.row(6 * i + 4)) * t3_(i) +
               3600.0 * (c_.row(6 * i + 5) * W).dot(c_.row(6 * i + 5)) * t4_(i);
    }
  }

  // Adjoint propagation: given dK/dC and partial dK/dT, compute total dW/dP, dW/dT, dW/dtailPVA.
  void calGradCTtoQT(const Eigen::MatrixXd& gdC, Eigen::VectorXd& gdT,
                     Eigen::Matrix<double, Dim, Eigen::Dynamic>& gdP,
                     BoundaryPVA& gdTail) const {
    gdP.resize(Dim, n_ - 1);
    Eigen::MatrixXd adj_grad = gdC;
    A_.solveAdj(adj_grad);

    for (int i = 0; i < n_ - 1; ++i) {
      gdP.col(i) = adj_grad.row(6 * i + 5).transpose();
    }
    gdTail = adj_grad.bottomRows(3).transpose();

    Eigen::Matrix<double, 6, Dim> B1;
    Eigen::Matrix<double, 3, Dim> B2;
    for (int i = 0; i < n_ - 1; ++i) {
      B1.row(2) = -(c_.row(i * 6 + 1) + 2.0 * t1_(i) * c_.row(i * 6 + 2) +
                    3.0 * t2_(i) * c_.row(i * 6 + 3) +
                    4.0 * t3_(i) * c_.row(i * 6 + 4) +
                    5.0 * t4_(i) * c_.row(i * 6 + 5));
      B1.row(3) = B1.row(2);
      B1.row(4) = -(2.0 * c_.row(i * 6 + 2) + 6.0 * t1_(i) * c_.row(i * 6 + 3) +
                    12.0 * t2_(i) * c_.row(i * 6 + 4) +
                    20.0 * t3_(i) * c_.row(i * 6 + 5));
      B1.row(5) = -(6.0 * c_.row(i * 6 + 3) + 24.0 * t1_(i) * c_.row(i * 6 + 4) +
                    60.0 * t2_(i) * c_.row(i * 6 + 5));
      B1.row(0) = -(24.0 * c_.row(i * 6 + 4) + 120.0 * t1_(i) * c_.row(i * 6 + 5));
      B1.row(1) = -120.0 * c_.row(i * 6 + 5);

      gdT(i) += B1.cwiseProduct(adj_grad.template block<6, Dim>(6 * i + 3, 0)).sum();
    }

    B2.row(0) = -(c_.row(6 * n_ - 5) + 2.0 * t1_(n_ - 1) * c_.row(6 * n_ - 4) +
                  3.0 * t2_(n_ - 1) * c_.row(6 * n_ - 3) +
                  4.0 * t3_(n_ - 1) * c_.row(6 * n_ - 2) +
                  5.0 * t4_(n_ - 1) * c_.row(6 * n_ - 1));
    B2.row(1) = -(2.0 * c_.row(6 * n_ - 4) + 6.0 * t1_(n_ - 1) * c_.row(6 * n_ - 3) +
                  12.0 * t2_(n_ - 1) * c_.row(6 * n_ - 2) +
                  20.0 * t3_(n_ - 1) * c_.row(6 * n_ - 1));
    B2.row(2) = -(6.0 * c_.row(6 * n_ - 3) + 24.0 * t1_(n_ - 1) * c_.row(6 * n_ - 2) +
                  60.0 * t2_(n_ - 1) * c_.row(6 * n_ - 1));

    gdT(n_ - 1) +=
        B2.cwiseProduct(adj_grad.template block<3, Dim>(6 * n_ - 3, 0)).sum();
  }

 private:
  int n_{0};
  bool generated_{false};
  BandedSystem A_{};
  Eigen::MatrixXd c_{};
  Eigen::VectorXd t1_{}, t2_{}, t3_{}, t4_{}, t5_{};
  WeightVec energy_weights_{WeightVec::Ones()};
};

}  // namespace truck_dynamic_minco::minco
