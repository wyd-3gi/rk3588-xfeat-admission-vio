#pragma once

#include <cmath>
#include <cstdint>
#include <deque>
#include <mutex>

#include <Eigen/Geometry>

// The visual backend owns its state. Only completed corrections are handed over
// by value, and the IMU callback owns the incremental prediction.
class ImuPosePredictor
{
public:
    struct Sample
    {
        int64_t stamp_ns;
        Eigen::Vector3d acceleration;
        Eigen::Vector3d gyroscope;
    };

    struct State
    {
        Eigen::Vector3d position;
        Eigen::Quaterniond orientation;
        Eigen::Vector3d velocity;
        Eigen::Vector3d accel_bias;
        Eigen::Vector3d gyro_bias;
        Eigen::Vector3d gravity;
        Sample imu;
    };

    explicit ImuPosePredictor(int64_t max_age_ns) : max_age_ns_(max_age_ns) {}

    void correct(const State &correction)
    {
        std::lock_guard<std::mutex> lock(correction_mutex_);
        if (correction.imu.stamp_ns > correction_stamp_ns_)
        {
            correction_ = correction;
            correction_stamp_ns_ = correction.imu.stamp_ns;
        }
    }

    // Called by the serialized IMU subscriber, with calibrated SI units.
    bool predict(const Sample &sample, State &prediction, int64_t &correction_stamp_ns)
    {
        if ((!history_.empty() && sample.stamp_ns <= history_.back().stamp_ns) ||
            !sample.acceleration.allFinite() || !sample.gyroscope.allFinite())
            return false;
        history_.push_back(sample);
        while (history_.front().stamp_ns < sample.stamp_ns - max_age_ns_)
            history_.pop_front();

        bool refresh = false;
        {
            std::lock_guard<std::mutex> lock(correction_mutex_);
            if (correction_stamp_ns_ > active_correction_ns_ && correction_stamp_ns_ <= sample.stamp_ns)
            {
                state_ = correction_;
                active_correction_ns_ = correction_stamp_ns_;
                refresh = true;
            }
        }
        if (active_correction_ns_ == 0 || sample.stamp_ns - active_correction_ns_ > max_age_ns_)
            return false;
        if (refresh)
        {
            valid_ = state_.position.allFinite() && state_.velocity.allFinite() &&
                     state_.orientation.coeffs().allFinite() && state_.orientation.norm() > 0 &&
                     state_.accel_bias.allFinite() && state_.gyro_bias.allFinite() &&
                     state_.gravity.allFinite() && state_.imu.acceleration.allFinite() &&
                     state_.imu.gyroscope.allFinite();
            if (!valid_)
                return false;
            state_.orientation.normalize();
            for (const auto &reading : history_)
            {
                if (reading.stamp_ns > state_.imu.stamp_ns && !integrate(reading))
                    return false;
            }
        }
        else if (!valid_ || !integrate(sample))
            return false;

        prediction = state_;
        correction_stamp_ns = active_correction_ns_;
        return true;
    }

private:
    bool integrate(const Sample &sample)
    {
        const int64_t gap_ns = sample.stamp_ns - state_.imu.stamp_ns;
        // Require a new visual correction after an IMU gap.
        if (gap_ns > 50'000'000)
        {
            valid_ = false;
            return false;
        }
        const double dt = gap_ns * 1e-9;
        const Eigen::Vector3d rotation =
            (0.5 * (state_.imu.gyroscope + sample.gyroscope) - state_.gyro_bias) * dt;
        const double angle = rotation.norm();
        Eigen::Quaterniond delta(1, 0.5 * rotation.x(), 0.5 * rotation.y(), 0.5 * rotation.z());
        if (angle > 1e-8)
            delta = Eigen::Quaterniond(Eigen::AngleAxisd(angle, rotation / angle));
        const Eigen::Vector3d a0 = state_.orientation *
            (state_.imu.acceleration - state_.accel_bias) - state_.gravity;
        state_.orientation = (state_.orientation * delta).normalized();
        const Eigen::Vector3d a1 = state_.orientation *
            (sample.acceleration - state_.accel_bias) - state_.gravity;
        const Eigen::Vector3d acceleration = 0.5 * (a0 + a1);
        state_.position += dt * state_.velocity + (0.5 * dt * dt) * acceleration;
        state_.velocity += dt * acceleration;
        state_.imu = sample;
        return true;
    }

    const int64_t max_age_ns_;
    std::mutex correction_mutex_;
    int64_t correction_stamp_ns_ = 0;
    State correction_;
    int64_t active_correction_ns_ = 0;
    bool valid_ = false;
    State state_;
    std::deque<Sample, Eigen::aligned_allocator<Sample>> history_;
};
