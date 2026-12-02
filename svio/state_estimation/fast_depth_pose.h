#pragma once

#include "fast_visual_pose.h"
#include "sparse_depth_pose.h"
#include <opencv2/core.hpp>
#include <camodocal/camera_models/Camera.h>
#include <memory>

namespace fast_visual
{
class DepthAlignment
{
public:
    static constexpr int stride = 4;
    using Points = std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>;

    struct Reference
    {
        Points points;
        Points normals;
    };

    DepthAlignment(const camodocal::Camera &camera, double depth_scale)
        : camera_(camera), scale_(depth_scale), width_(camera.imageWidth() / stride),
          height_(camera.imageHeight() / stride), rays_(width_ * height_)
    {
        for (int y = 0; y < height_; ++y)
            for (int x = 0; x < width_; ++x)
            {
                auto &ray = rays_[index(x, y)];
                camera_.liftProjective(Eigen::Vector2d(pixel(x), pixel(y)), ray);
                ray /= ray.z();
            }
    }

    Reference makeReference(const cv::Mat &depth) const
    {
        Reference ref;
        if (!compatible(depth))
            return ref;
        ref.points.resize(rays_.size(), Eigen::Vector3d::Zero());
        ref.normals.resize(rays_.size(), Eigen::Vector3d::Zero());
        for (int y = 0; y < height_; ++y)
            for (int x = 0; x < width_; ++x)
                ref.points[index(x, y)] = load(depth, x, y);
        for (int y = 1; y + 1 < height_; ++y)
            for (int x = 1; x + 1 < width_; ++x)
            {
                const auto &p = ref.points[index(x, y)];
                const auto &l = ref.points[index(x - 1, y)];
                const auto &r = ref.points[index(x + 1, y)];
                const auto &u = ref.points[index(x, y - 1)];
                const auto &d = ref.points[index(x, y + 1)];
                if (p.z() == 0 || std::max({std::abs(l.z() - p.z()), std::abs(r.z() - p.z()),
                                           std::abs(u.z() - p.z()), std::abs(d.z() - p.z())}) > .08)
                    continue;
                const Eigen::Vector3d normal = (r - l).cross(d - u);
                if (normal.squaredNorm() > 1e-12)
                    ref.normals[index(x, y)] = normal.normalized();
            }
        return ref;
    }

    bool solve(const cv::Mat &depth, const Reference &ref, const Pose &reference_pose,
               const Pose &initial, Pose &result, Quality &quality) const
    {
        if (ref.points.empty() || !compatible(depth))
            return false;
        Points samples;
        samples.reserve((height_ / 4 + 1) * (width_ / 4 + 1));
        for (int y = 2; y < height_; y += 4)
            for (int x = 2; x < width_; x += 4)
            {
                const auto p = load(depth, x, y);
                if (p.z() > 0)
                    samples.push_back(p);
            }
        Eigen::Matrix3d R = (reference_pose.rotation.conjugate() * initial.rotation).toRotationMatrix();
        Eigen::Vector3d t = reference_pose.rotation.conjugate() * (initial.position - reference_pose.position);
        using Matrix6 = Eigen::Matrix<double, 6, 6>;
        using Vector6 = Eigen::Matrix<double, 6, 1>;
        for (int iter = 0; iter < 5; ++iter)
        {
            Matrix6 h = Matrix6::Zero();
            Vector6 g = Vector6::Zero();
            double squared = 0;
            int count = 0;
            for (const auto &sample : samples)
            {
                const Eigen::Vector3d p = R * sample + t;
                if (p.z() < .25)
                    continue;
                Eigen::Vector2d uv;
                camera_.spaceToPlane(p, uv);
                if (!uv.allFinite() || uv.x() < stride || uv.y() < stride ||
                    uv.x() >= (width_ - 1) * stride || uv.y() >= (height_ - 1) * stride)
                    continue;
                const auto cell = index(static_cast<int>(uv.x()) / stride, static_cast<int>(uv.y()) / stride);
                const auto &normal = ref.normals[cell];
                const auto &reference = ref.points[cell];
                if (normal.squaredNorm() < .5 || std::abs(reference.z() - p.z()) > .12)
                    continue;
                const double error = normal.dot(reference - p);
                const double weight = std::abs(error) > .018 ? .018 / std::abs(error) : 1.;
                Vector6 jacobian;
                jacobian << normal, p.cross(normal);
                h.noalias() += weight * jacobian * jacobian.transpose();
                g.noalias() += weight * error * jacobian;
                squared += error * error;
                ++count;
            }
            quality.inliers = count;
            quality.rms = count ? std::sqrt(squared / count) : 0.;
            if (count < 90 || count * 5 < static_cast<int>(samples.size()))
                return false;
            Eigen::LDLT<Matrix6> factor(h);
            if (factor.info() != Eigen::Success ||
                factor.vectorD().minCoeff() < 0.002 * h.diagonal().maxCoeff())
                return false;
            const Vector6 step = factor.solve(g);
            if (!step.allFinite() || step.head<3>().norm() > .15 || step.tail<3>().norm() > .12)
                return false;
            const double angle = step.tail<3>().norm();
            Eigen::Matrix3d delta = Eigen::Matrix3d::Identity();
            if (angle > 1e-12)
                delta = Eigen::AngleAxisd(angle, step.tail<3>() / angle).toRotationMatrix();
            t = (delta * t + step.head<3>()).eval();
            R = (delta * R).eval();
            if (iter >= 2 && step.squaredNorm() < 1e-7)
                break;
        }
        result = {(reference_pose.rotation * Eigen::Quaterniond(R)).normalized(),
                  reference_pose.position + reference_pose.rotation * t};
        return quality.rms < .035 && (result.position - initial.position).norm() < .2 &&
               result.rotation.angularDistance(initial.rotation) < .15;
    }

private:
    int index(int x, int y) const { return y * width_ + x; }
    static int pixel(int cell) { return cell * stride + stride / 2; }
    bool compatible(const cv::Mat &depth) const
    {
        return depth.type() == CV_16UC1 && depth.cols == camera_.imageWidth() &&
               depth.rows == camera_.imageHeight();
    }
    Eigen::Vector3d load(const cv::Mat &depth, int x, int y) const
    {
        const double z = scale_ * depth.ptr<uint16_t>(pixel(y))[pixel(x)];
        if (z < .25 || z > 5.)
            return Eigen::Vector3d::Zero();
        return rays_[index(x, y)] * z;
    }

    const camodocal::Camera &camera_;
    double scale_;
    int width_, height_;
    Points rays_;
};

class SparseDepthAlignment
{
public:
    using Reference = std::shared_ptr<const sparse_depth::Reference>;

    SparseDepthAlignment(const camodocal::Camera &camera, double depth_scale)
        : depth_scale_(depth_scale)
    {
        Eigen::Vector2d center, x, y;
        camera.spaceToPlane(Eigen::Vector3d(0, 0, 1), center);
        camera.spaceToPlane(Eigen::Vector3d(1e-3, 0, 1), x);
        camera.spaceToPlane(Eigen::Vector3d(0, 1e-3, 1), y);
        geometry_ = {camera.imageWidth(), camera.imageHeight(),
                     static_cast<float>((x.x() - center.x()) * 1e3),
                     static_cast<float>((y.y() - center.y()) * 1e3),
                     static_cast<float>(center.x()), static_cast<float>(center.y())};
        // Reject non-rectified inputs. The benchmark uses a linear pinhole projection.
        for (double u : {-0.6, 0.6})
            for (double v : {-0.45, 0.45})
            {
                Eigen::Vector2d observed;
                camera.spaceToPlane(Eigen::Vector3d(u, v, 1), observed);
                const Eigen::Vector2d expected(geometry_.fx * u + geometry_.cx,
                                               geometry_.fy * v + geometry_.cy);
                if (!observed.allFinite() || (observed - expected).norm() > 0.05)
                    return;
            }
        rectified_ = std::isfinite(depth_scale_) && depth_scale_ > 0 &&
                     geometry_.fx > 0 && geometry_.fy > 0;
    }

    bool supported() const { return rectified_; }

    Reference makeReference(const cv::Mat &depth, const Pose &camera, uint64_t stamp_ns) const
    {
        if (!compatible(depth))
            return {};
        auto reference = std::make_shared<sparse_depth::Reference>();
        reference->stamp_ns = stamp_ns;
        reference->pose = packed(camera);
        reference->pixels.resize(depth.total(), sparse_depth::DepthPixel::Zero());
        int valid = 0;
        for (int y = 1; y < depth.rows - 1; ++y)
        {
            const auto *above = depth.ptr<uint16_t>(y - 1);
            const auto *row = depth.ptr<uint16_t>(y);
            const auto *below = depth.ptr<uint16_t>(y + 1);
            for (int x = 1; x < depth.cols - 1; ++x)
            {
                const float z = depth_scale_ * row[x];
                if (z <= 0.25f || z >= 5.f)
                    continue;
                const float l = depth_scale_ * row[x - 1], r = depth_scale_ * row[x + 1];
                const float u = depth_scale_ * above[x], d = depth_scale_ * below[x];
                if (std::max({std::abs(l-z), std::abs(r-z), std::abs(u-z), std::abs(d-z)}) >= 0.08f)
                    continue;
                const Eigen::Vector3f normal =
                    (point(x + 1, y, r) - point(x - 1, y, l)).cross(
                        point(x, y + 1, d) - point(x, y - 1, u));
                if (normal.squaredNorm() <= 1e-16f)
                    continue;
                reference->pixels[y * depth.cols + x] << z, normal.normalized();
                ++valid;
            }
        }
        return valid >= 2000 ? reference : Reference{};
    }

    bool solve(const cv::Mat &depth, const std::vector<Reference> &refs,
               const Pose &initial, Pose &result, Quality &quality) const
    {
        if (!compatible(depth) || refs.empty())
            return false;
        sparse_depth::Query query{};
        query.initial = packed(initial);
        constexpr int tile = 8;
        query.points.reserve((depth.cols / tile) * (depth.rows / tile));
        for (int top = 0; top < depth.rows; top += tile)
            for (int left = 0; left < depth.cols; left += tile)
            {
                int best = tile * tile, best_x = 0, best_y = 0;
                float best_depth = 0;
                for (int y = top; y < std::min(top + tile, depth.rows); ++y)
                {
                    const auto *row = depth.ptr<uint16_t>(y);
                    for (int x = left; x < std::min(left + tile, depth.cols); ++x)
                    {
                        const float z = depth_scale_ * row[x];
                        if (z <= 0.25f || z >= 5.f)
                            continue;
                        const int dx = x - left - tile / 2, dy = y - top - tile / 2;
                        const int distance = dx * dx + dy * dy;
                        if (distance < best)
                        {
                            best = distance;
                            best_x = x;
                            best_y = y;
                            best_depth = z;
                        }
                    }
                }
                if (best_depth > 0)
                {
                    Eigen::Vector4f sample;
                    sample << point(best_x, best_y, best_depth),
                        ((left / tile + top / tile) % 2 == 0 ? 1.f : 0.f);
                    query.points.push_back(sample);
                }
            }
        std::vector<const sparse_depth::Reference *> views;
        views.reserve(refs.size());
        for (const auto &ref : refs)
            views.push_back(ref.get());
        const auto update = sparse_depth::solve(query, views, geometry_);
        if (!update.accepted)
            return false;
        result = {initial.rotation, initial.position + initial.rotation * update.offset.cast<double>()};
        quality.inliers = update.checks;
        quality.rms = update.robust_rms;
        return true;
    }

private:
    static sparse_depth::Pose packed(const Pose &pose)
    {
        return {pose.rotation.toRotationMatrix().cast<float>(), pose.position.cast<float>()};
    }

    Eigen::Vector3f point(int x, int y, float depth) const
    {
        return {depth * (x - geometry_.cx) / geometry_.fx,
                depth * (y - geometry_.cy) / geometry_.fy, depth};
    }

    bool compatible(const cv::Mat &depth) const
    {
        return rectified_ && depth.type() == CV_16UC1 &&
               depth.cols == geometry_.width && depth.rows == geometry_.height;
    }

    sparse_depth::FrameGeometry geometry_{};
    float depth_scale_;
    bool rectified_ = false;
};
} // namespace fast_visual
