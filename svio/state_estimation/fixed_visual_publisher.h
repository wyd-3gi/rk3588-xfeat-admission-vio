#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <thread>

#include <geometry_msgs/PoseStamped.h>
#include <ros/ros.h>

namespace fast_visual
{
class FixedVisualPublisher
{
public:
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    static constexpr int64_t periodNs() { return 50000000; }

    FixedVisualPublisher(const ros::Publisher &publisher, const char *timing_path)
        : publisher_(publisher)
    {
        if (timing_path)
        {
            timing_.open(timing_path);
            if (timing_)
                timing_ << "tick_ns,publish_ns,stamp_ns,rgb_received_ns,ready_ns,status\n";
            else
                ROS_ERROR("Cannot write fixed visual timing CSV: %s", timing_path);
        }
        worker_ = std::thread(&FixedVisualPublisher::run, this);
    }

    ~FixedVisualPublisher()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        condition_.notify_one();
        worker_.join();
    }

    void offer(const geometry_msgs::PoseStamped &pose, Time received)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto ready = Clock::now();
        const auto stamp = pose.header.stamp.toNSec();
        if (stamp <= latest_stamp_ || ready > received + std::chrono::nanoseconds(periodNs()))
            return;
        latest_stamp_ = stamp;
        if (pending_.empty() && !started_)
        {
            origin_ = received;
            cutoff_ = ready + std::chrono::seconds(8);
            started_ = true;
        }
        pending_.push_back({pose, received, ready});
        condition_.notify_one();
    }

private:
    struct Candidate
    {
        geometry_msgs::PoseStamped pose;
        Time received;
        Time ready;
    };

    static int64_t ns(Time value)
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch()).count();
    }

    Time chooseFirstTick() const
    {
        constexpr auto guard = std::chrono::milliseconds(6);
        constexpr auto period = std::chrono::nanoseconds(periodNs());
        constexpr int count = 500;
        constexpr auto step = std::chrono::nanoseconds(periodNs() / count);
        std::array<int, count> misses{};
        std::array<int, count> covered{};
        for (int phase = 0; phase < count; ++phase)
        {
            auto candidate = pending_.begin();
            for (auto tick = origin_ + phase * step; tick < cutoff_; tick += period)
            {
                while (candidate != pending_.end() && candidate->received + period - guard < tick)
                    ++candidate;
                if (candidate != pending_.end() && candidate->ready + guard <= tick)
                    ++covered[phase];
                else
                    ++misses[phase];
            }
        }

        // Center the widest band with the same best prefix coverage.
        int best = 0, width = 0;
        for (int start = 0; start < count;)
        {
            int end = start + 1;
            while (end < count && misses[end] == misses[start] && covered[end] == covered[start])
                ++end;
            if (misses[start] < misses[best] ||
                (misses[start] == misses[best] && (covered[start] > covered[best] ||
                 (covered[start] == covered[best] && end - start > width))))
            {
                width = end - start;
                best = start + (width - 1) / 2;
            }
            start = end;
        }
        auto tick = origin_ + best * step;
        while (tick < cutoff_)
            tick += period;
        return tick;
    }

    void run()
    {
        constexpr auto period = std::chrono::nanoseconds(periodNs());
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this] { return stop_ || started_; });
        if (stop_ || condition_.wait_until(lock, cutoff_, [this] { return stop_; }))
            return;
        for (auto tick = chooseFirstTick(); !stop_; tick += period)
        {
            if (condition_.wait_until(lock, tick, [this] { return stop_; }))
                break;
            // Only data already ready at this tick may fill it. Drop expired data,
            // and retire earlier poses when a more recent pose is dispatched.
            const auto now = Clock::now();
            Candidate selected{};
            bool ready = false;
            while (!pending_.empty() && pending_.front().ready <= tick)
            {
                auto candidate = std::move(pending_.front());
                pending_.pop_front();
                if (candidate.received + period >= now && now < tick + period)
                {
                    selected = std::move(candidate);
                    ready = true;
                }
            }
            lock.unlock();
            const auto dispatch = Clock::now();
            if (ready && dispatch <= selected.received + period && dispatch < tick + period)
            {
                publisher_.publish(selected.pose);
                if (timing_)
                    timing_ << ns(tick) << ',' << ns(dispatch) << ',' << selected.pose.header.stamp.toNSec()
                            << ',' << ns(selected.received) << ',' << ns(selected.ready) << ",published\n";
            }
            else if (timing_)
            {
                timing_ << ns(tick) << ",0,0,0,0,missed\n";
            }
            lock.lock();
        }
    }

    ros::Publisher publisher_;
    std::ofstream timing_;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::deque<Candidate> pending_;
    Time origin_{}, cutoff_{};
    uint64_t latest_stamp_ = 0;
    bool started_ = false, stop_ = false;
    std::thread worker_;
};
} // namespace fast_visual
