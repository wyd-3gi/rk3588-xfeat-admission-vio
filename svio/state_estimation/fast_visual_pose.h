#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Geometry>

namespace fast_visual
{
struct Pose
{
    Eigen::Quaterniond rotation; // body or camera to world
    Eigen::Vector3d position;
};

struct Match
{
    Eigen::Vector3d world;
    Eigen::Vector2d bearing; // undistorted normalized image coordinates
};

using Matches = std::vector<Match, Eigen::aligned_allocator<Match>>;

struct Quality
{
    int inliers = 0;
    double rms = 0;
};

// Fixed-landmark pose refinement with a bounded number of IRLS iterations.
inline bool solve(const Matches &matches, const Pose &initial, Pose &result, Quality &quality)
{
    if (matches.size() < 12)
        return false;
    using Matrix6 = Eigen::Matrix<double, 6, 6>;
    using Vector6 = Eigen::Matrix<double, 6, 1>;
    using Jacobian = Eigen::Matrix<double, 2, 6>;
    Eigen::Matrix3d R = initial.rotation.conjugate().toRotationMatrix();
    Eigen::Vector3d t = -(R * initial.position);
    constexpr double inlier_gate = .008;
    for (int iter = 0; iter < 6; ++iter)
    {
        Matrix6 h = Matrix6::Zero();
        Vector6 g = Vector6::Zero();
        int count = 0;
        for (const auto &match : matches)
        {
            const Eigen::Vector3d p = R * match.world + t;
            if (p.z() <= .15)
                continue;
            const double inv_z = 1 / p.z();
            const double x = p.x() * inv_z, y = p.y() * inv_z;
            const Eigen::Vector2d error = match.bearing - Eigen::Vector2d(x, y);
            const double distance = error.norm();
            if (distance > (iter < 4 ? .15 : inlier_gate))
                continue;
            const double w = distance > inlier_gate ? inlier_gate / distance : 1.0;
            Jacobian jacobian;
            jacobian << inv_z, 0, -x * inv_z, -x * y, 1 + x*x, -y,
                        0, inv_z, -y * inv_z, -1 - y*y, x * y, x;
            h.noalias() += w * jacobian.transpose() * jacobian;
            g.noalias() += w * jacobian.transpose() * error;
            ++count;
        }
        if (count < 12)
            return false;
        Eigen::LDLT<Matrix6> factor(h);
        if (factor.info() != Eigen::Success || factor.vectorD().minCoeff() < 1e-7)
            return false;
        const Vector6 step = factor.solve(g);
        if (!step.allFinite() || step.head<3>().norm() > .5 || step.tail<3>().norm() > .30)
            return false;
        const double angle = step.tail<3>().norm();
        Eigen::Matrix3d delta = Eigen::Matrix3d::Identity();
        if (angle > 1e-12)
            delta = Eigen::AngleAxisd(angle, step.tail<3>() / angle).toRotationMatrix();
        t = (delta * t + step.head<3>()).eval();
        R = (delta * R).eval();
        if (iter >= 4 && step.squaredNorm() < 1e-10)
            break;
    }

    Eigen::Vector2d lower = Eigen::Vector2d::Constant(1e6);
    Eigen::Vector2d upper = -lower;
    double squared = 0;
    for (const auto &match : matches)
    {
        const Eigen::Vector3d p = R * match.world + t;
        if (p.z() <= .15)
            continue;
        const double error = (match.bearing - p.head<2>() / p.z()).squaredNorm();
        if (error > inlier_gate * inlier_gate)
            continue;
        ++quality.inliers;
        squared += error;
        lower = lower.cwiseMin(match.bearing);
        upper = upper.cwiseMax(match.bearing);
    }
    if (quality.inliers < 12 || quality.inliers * 2 < static_cast<int>(matches.size()) ||
        (upper - lower).minCoeff() < .12)
        return false;
    quality.rms = std::sqrt(squared / quality.inliers);
    result = {Eigen::Quaterniond(R.transpose()).normalized(), -(R.transpose() * t)};
    return result.position.allFinite() &&
           (result.position - initial.position).norm() < .35 &&
           result.rotation.angularDistance(initial.rotation) < .35;
}
} // namespace fast_visual
