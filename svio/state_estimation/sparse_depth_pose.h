#pragma once

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace fast_visual {
namespace sparse_depth {
using Eigen::Matrix3f;
using Eigen::Vector3f;
constexpr float depth_gate = 0.12f;
constexpr float pose_scale = 0.03f;

struct Pose {
    Matrix3f rotation;
    Vector3f translation;
};

using DepthPixel = Eigen::Vector4f;
struct Reference {
    std::uint64_t stamp_ns = 0;
    Pose pose;
    std::vector<DepthPixel> pixels;
};

struct Query {
    std::int64_t stamp;
    Pose initial;
    std::vector<Eigen::Vector4f> points;
};

struct FrameGeometry {
    int width;
    int height;
    float fx, fy, cx, cy;
};

struct Match {
    Vector3f normal;
    float residual = 0.0f;
    bool valid = false;
};

inline Match match(const Vector3f &point, const std::vector<const Reference *> &map,
            const std::vector<Pose> &initial_to_reference, const FrameGeometry &camera) {
    Match result;
    float best = depth_gate;
    for (std::size_t i = 0; i < map.size(); ++i) {
        const Pose &relative = initial_to_reference[i];
        const Vector3f p = relative.rotation * point + relative.translation;
        if (p.z() <= 0.25f)
            continue;
        const float u = camera.fx * p.x() / p.z() + camera.cx;
        const float v = camera.fy * p.y() / p.z() + camera.cy;
        if (u < 2 || v < 2 || u >= camera.width - 2 || v >= camera.height - 2)
            continue;
        const int x = std::lrint(u);
        const int y = std::lrint(v);
        const DepthPixel &depth = map[i]->pixels[y * camera.width + x];
        const float distance = std::abs(p.z() - depth[0]);
        if (distance >= best || depth.tail<3>().squaredNorm() <= 0.25f)
            continue;
        const Vector3f target((x - camera.cx) * depth[0] / camera.fx,
                              (y - camera.cy) * depth[0] / camera.fy, depth[0]);
        best = distance;
        result = {relative.rotation.transpose() * depth.tail<3>(),
                  (p - target).dot(depth.tail<3>()), true};
    }
    return result;
}

struct Result {
    Vector3f offset = Vector3f::Zero();
    int rank = 0;
    int checks = 0;
    float gain = 0.f;
    float robust_rms = 0.f;
    bool accepted = false;
};

inline Result solve(const Query &query, const std::vector<const Reference *> &map,
             const FrameGeometry &camera) {
    Result result;
    if (query.points.size() < 50)
        return result;
    std::vector<Pose> relative;
    relative.reserve(map.size());
    for (const auto &ref : map) {
        const Matrix3f inverse = ref->pose.rotation.transpose();
        relative.push_back({inverse * query.initial.rotation,
                            inverse * (query.initial.translation - ref->pose.translation)});
    }
    for (int iteration = 0; iteration < 5; ++iteration) {
        Matrix3f information = Matrix3f::Zero();
        Vector3f gradient = Vector3f::Zero();
        int count = 0;
        for (const auto &p : query.points) {
            if (p.w() == 0.f)
                continue;
            const Match m = match(p.head<3>() + result.offset, map, relative, camera);
            if (!m.valid)
                continue;
            const Vector3f jacobian = pose_scale * m.normal;
            const float weight = (1.f / (0.012f * 0.012f)) /
                                 std::max(1.f, std::abs(m.residual) / 0.018f);
            information.noalias() += weight * jacobian * jacobian.transpose();
            gradient.noalias() += weight * m.residual * jacobian;
            ++count;
        }
        if (count < 30)
            break;
        Eigen::SelfAdjointEigenSolver<Matrix3f> eig(information);
        if (eig.info() != Eigen::Success)
            break;
        const float threshold = std::max(4.f, 0.002f * eig.eigenvalues()[2]);
        const Vector3f prior = gradient + result.offset / pose_scale;
        Vector3f step = Vector3f::Zero();
        result.rank = 0;
        for (int k = 0; k < 3; ++k) {
            if (eig.eigenvalues()[k] < threshold)
                continue;
            const auto axis = eig.eigenvectors().col(k);
            step.noalias() -= axis * (axis.dot(prior) / (eig.eigenvalues()[k] + 1.f));
            ++result.rank;
        }
        const Vector3f candidate = result.offset + pose_scale * step;
        if (step.squaredNorm() < 0.02f * 0.02f || candidate.squaredNorm() > 0.12f * 0.12f)
            break;
        result.offset = candidate;
    }
    int initial_checks = 0;
    float before = 0.f, after = 0.f, squared = 0.f;
    for (const auto &p : query.points) {
        if (p.w() != 0.f)
            continue;
        const Match prior = match(p.head<3>(), map, relative, camera);
        if (!prior.valid)
            continue;
        ++initial_checks;
        const Match updated = match(p.head<3>() + result.offset, map, relative, camera);
        if (updated.valid) {
            before += std::min(std::abs(prior.residual), 0.04f);
            const float clipped = std::min(std::abs(updated.residual), 0.04f);
            after += clipped;
            squared += clipped * clipped;
            ++result.checks;
        }
    }
    if (result.checks >= std::max(20, static_cast<int>(0.8f * initial_checks))) {
        result.gain = 1.f - after / std::max(before, 1e-8f);
        result.robust_rms = std::sqrt(squared / result.checks);
        result.accepted = result.rank > 0 && result.gain >= 0.10f;
    }
    return result;
}
} // namespace sparse_depth
} // namespace fast_visual
