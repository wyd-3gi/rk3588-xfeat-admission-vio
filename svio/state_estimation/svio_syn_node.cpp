#include <stdio.h>
#include <cmath>
#include <atomic>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <memory>
#include <unordered_map>
#include <queue>
#include <map>
#include <thread>
#include <mutex>
#include <numeric>
#include <condition_variable>
#include <chrono>
#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <opencv2/line_descriptor/descriptor.hpp>

#include "svio.h"
#include "parameters.h"
#include "../utility/visualization.h"
#include "../plane_tools/PlaneExtractor.h"
#include "../line_tracking/line_tracker.h"
#include "../feature_tracking/feature_tracker.h"
#include "frontend.h"
#include "imu_pose_predictor.h"
#include "fast_visual_pose.h"
#include "fast_depth_pose.h"
#include "fixed_visual_publisher.h"


#define R2D(r) ((r)*180./M_PI)


// topic
std::string COLOR_TOPIC;
std::string DPT_TOPIC;
std::string IMU_TOPIC;

// mea. 
SVIO svio;
using SteadyClock = std::chrono::steady_clock;
std::unique_ptr<ImuPosePredictor> imu_pose_predictor;
ros::Publisher pub_predicted_pose;
std::ofstream prediction_timing;
bool enable_fast_visual = false;
ros::Publisher pub_fast_visual;
std::unique_ptr<fast_visual::FixedVisualPublisher> fixed_visual;
std::ofstream fast_visual_timing;
std::ofstream fast_visual_sparse_tracks;
std::unique_ptr<fast_visual::DepthAlignment> fast_depth_alignment;
std::unique_ptr<fast_visual::SparseDepthAlignment> sparse_depth_alignment;

struct LocalMapSnapshot
{
    uint64_t stamp_ns;
    fast_visual::Pose body;
    Eigen::Quaterniond camera_to_body;
    Eigen::Vector3d camera_in_body;
    std::unordered_map<int, Eigen::Vector3d> points;
    fast_visual::DepthAlignment::Reference depth;
    std::vector<fast_visual::SparseDepthAlignment::Reference> sparse_depth;
};

std::shared_ptr<const LocalMapSnapshot> fast_visual_map;
std::mutex visual_imu_mutex;
std::deque<std::pair<int64_t, fast_visual::Pose>,
           Eigen::aligned_allocator<std::pair<int64_t, fast_visual::Pose>>> visual_imu_poses;

int64_t steadyNs(SteadyClock::time_point value)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch()).count();
}

struct TimedMeasurement
{
    Meas measurement;
    uint64_t stamp_ns = 0;
    SteadyClock::time_point rgb_received;
    SteadyClock::time_point enqueued;
    cv::Mat depth;
};

struct ReceivedColor
{
    sensor_msgs::Image::ConstPtr image;
    SteadyClock::time_point received;
};

double current_time = -1;

std::mutex m_m_buf;
std::condition_variable con_m_buf;
bool stop_backend = false; // guarded by m_m_buf
queue<sensor_msgs::ImuConstPtr> imu_buf;
queue<TimedMeasurement> mea_buf;
int drop_frame_cnt = 0;

int sum_of_wait = 0;


std::mutex m_state;
std::mutex i_buf;
std::mutex m_estimator;

std::mutex m_img_buf; 
std::condition_variable con_img_buf;
bool stop_frontend = false; // guarded by m_img_buf
queue<sensor_msgs::Image::ConstPtr> dpt_img_buf;
queue<ReceivedColor> color_img_buf;
bool publish_debug = true;  // read before starting the workers

std::vector<double> track_point_times, track_line_times, track_plane_times;
std::vector<double> frontend_time;
std::vector<double> vio_times;

double latest_time;
Eigen::Vector3d tmp_P;
Eigen::Quaterniond tmp_Q;
Eigen::Vector3d tmp_V;
Eigen::Vector3d tmp_Ba;
Eigen::Vector3d tmp_Bg;
Eigen::Vector3d acc_0;
Eigen::Vector3d gyr_0;
bool init_feature = 0;
bool init_imu = 1;
double last_imu_t = 0;

PlaneDetection plane_detector;
FeatureTracker feature_tracker;
LineTracker line_tracker;


// load parameters
void readRGBDParameters(ros::NodeHandle &n)
{
    std::string config_file("some_rubbish_data.yaml");
    n.param("config_file", config_file, config_file);
    
    cv::FileStorage fsSettings(config_file, cv::FileStorage::READ);
    if(!fsSettings.isOpened())
    {
        std::cerr << "svio_syn_node.cpp: Wrong path to settings, config_file = " << config_file << std::endl;
        exit(1);
    }
    else
    {
        ROS_DEBUG("svio_syn_node.cpp: succeed to load config_file: %s", config_file.c_str());
    }

    fsSettings["dpt_img_topic"] >> DPT_TOPIC;
    fsSettings["imu_topic"] >> IMU_TOPIC;
    fsSettings["image_topic"] >> COLOR_TOPIC; 
}

// callback
void dpt_callback(const sensor_msgs::Image::ConstPtr& dpt_img)
{
    m_img_buf.lock(); 
    dpt_img_buf.push(dpt_img);
    m_img_buf.unlock();
    con_img_buf.notify_one();
}

void color_img_callback(const sensor_msgs::Image::ConstPtr& color_img)
{
    const auto received = SteadyClock::now();
    m_img_buf.lock(); 
    color_img_buf.push({color_img, received});
    m_img_buf.unlock();
    con_img_buf.notify_one();
}

void imu_callback(const sensor_msgs::ImuConstPtr &imu_msg)
{
    const auto received = SteadyClock::now();
    if (imu_msg->header.stamp.toSec() <= last_imu_t)
    {
        ROS_WARN("imu message in disorder!");
        return;
    }
    last_imu_t = imu_msg->header.stamp.toSec();

    m_m_buf.lock();
    imu_buf.push(imu_msg);
    m_m_buf.unlock();
    con_m_buf.notify_one();

    if (imu_pose_predictor)
    {
        const auto &acc = imu_msg->linear_acceleration;
        const auto &gyro = imu_msg->angular_velocity;
        const auto stamp_ns = static_cast<int64_t>(imu_msg->header.stamp.toNSec());
        const ImuPosePredictor::Sample sample{
            stamp_ns, ACC_MULT * Eigen::Vector3d(acc.x, acc.y, acc.z),
            Eigen::Vector3d(gyro.x, gyro.y, gyro.z)};
        ImuPosePredictor::State prediction;
        int64_t correction_stamp_ns;
        if (imu_pose_predictor->predict(sample, prediction, correction_stamp_ns))
        {
            if (enable_fast_visual)
            {
                std::lock_guard<std::mutex> lock(visual_imu_mutex);
                visual_imu_poses.emplace_back(stamp_ns, fast_visual::Pose{
                    prediction.orientation, prediction.position});
                if (visual_imu_poses.size() > 64)
                    visual_imu_poses.pop_front();
            }
            if (!pub_predicted_pose)
                return;
            geometry_msgs::PoseStamped message;
            message.header = imu_msg->header;
            message.header.frame_id = "world";
            message.pose.position.x = prediction.position.x();
            message.pose.position.y = prediction.position.y();
            message.pose.position.z = prediction.position.z();
            message.pose.orientation.x = prediction.orientation.x();
            message.pose.orientation.y = prediction.orientation.y();
            message.pose.orientation.z = prediction.orientation.z();
            message.pose.orientation.w = prediction.orientation.w();
            pub_predicted_pose.publish(message);
            if (prediction_timing)
                prediction_timing << stamp_ns << ',' << correction_stamp_ns << ','
                                  << steadyNs(received) << ',' << steadyNs(SteadyClock::now()) << '\n';
        }
    }
}

void publishFastVisual(uint64_t stamp_ns, SteadyClock::time_point received, const cv::Mat &depth)
{
    const auto started = SteadyClock::now();
    const auto map = std::atomic_load(&fast_visual_map);
    fast_visual::Quality quality;
    fast_visual::Matches matches;
    const char *status = "no_map";
    const char *source = "";
    if (map && stamp_ns > map->stamp_ns && stamp_ns - map->stamp_ns <= 350000000)
    {
        auto initial = map->body;
        {
            std::lock_guard<std::mutex> lock(visual_imu_mutex);
            for (auto it = visual_imu_poses.rbegin(); it != visual_imu_poses.rend(); ++it)
            {
                if (it->first <= static_cast<int64_t>(stamp_ns))
                {
                    if (stamp_ns - it->first <= 30000000)
                        initial = it->second;
                    break;
                }
            }
        }
        const fast_visual::Pose camera_initial{
            initial.rotation * map->camera_to_body,
            initial.position + initial.rotation * map->camera_in_body};
        matches.reserve(feature_tracker.ids.size());
        const auto tracks = std::min(feature_tracker.ids.size(), feature_tracker.cur_un_pts.size());
        for (size_t i = 0; i < tracks; ++i)
        {
            const auto match = map->points.find(feature_tracker.ids[i]);
            const auto &uv = feature_tracker.cur_un_pts[i];
            if (match != map->points.end() && std::isfinite(uv.x) && std::isfinite(uv.y))
                matches.push_back({match->second, Eigen::Vector2d(uv.x, uv.y)});
        }
        fast_visual::Pose camera;
        status = matches.size() < 12 ? "few_points" : "rejected";
        if (fast_visual::solve(matches, camera_initial, camera, quality))
            source = "points";
        else if (fast_depth_alignment)
        {
            const fast_visual::Pose reference_camera{
                map->body.rotation * map->camera_to_body,
                map->body.position + map->body.rotation * map->camera_in_body};
            if (fast_depth_alignment->solve(depth, map->depth, reference_camera,
                                            camera_initial, camera, quality))
                source = "depth";
        }
        if (!*source && sparse_depth_alignment &&
            sparse_depth_alignment->solve(depth, map->sparse_depth, camera_initial, camera, quality))
            source = "sparse_depth";
        if (fast_visual_sparse_tracks.is_open() && matches.size() < 12)
        {
            const auto &p = camera_initial.position;
            const auto &q = camera_initial.rotation;
            for (const auto &match : matches)
                fast_visual_sparse_tracks << stamp_ns << ',' << map->stamp_ns << ',' << source << ','
                    << p.x() << ',' << p.y() << ',' << p.z() << ','
                    << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << ','
                    << match.world.x() << ',' << match.world.y() << ',' << match.world.z() << ','
                    << match.bearing.x() << ',' << match.bearing.y() << '\n';
        }
        if (*source)
        {
            const Eigen::Quaterniond rotation = camera.rotation * map->camera_to_body.conjugate();
            const Eigen::Vector3d position = camera.position - rotation * map->camera_in_body;
            geometry_msgs::PoseStamped msg;
            msg.header.stamp.fromNSec(stamp_ns);
            msg.header.frame_id = "world";
            msg.pose.position.x = position.x();
            msg.pose.position.y = position.y();
            msg.pose.position.z = position.z();
            msg.pose.orientation.x = rotation.x();
            msg.pose.orientation.y = rotation.y();
            msg.pose.orientation.z = rotation.z();
            msg.pose.orientation.w = rotation.w();
            pub_fast_visual.publish(msg);
            if (fixed_visual)
                fixed_visual->offer(msg, received);
            status = "published";
        }
    }
    else if (map)
        status = "stale_map";
    if (fast_visual_timing.is_open())
        fast_visual_timing << stamp_ns << ',' << status << ',' << steadyNs(received) << ','
                           << steadyNs(started) << ',' << steadyNs(SteadyClock::now()) << ','
                           << (map ? map->stamp_ns : 0) << ',' << matches.size() << ','
                           << quality.inliers << ',' << quality.rms << ',' << source << '\n';
}

void updateFastVisualMap(uint64_t stamp_ns, const cv::Mat &depth)
{
    auto map = std::make_shared<LocalMapSnapshot>();
    map->stamp_ns = stamp_ns;
    map->body = {Eigen::Quaterniond(svio.Rs[WINDOW_SIZE]), svio.Ps[WINDOW_SIZE]};
    map->camera_to_body = Eigen::Quaterniond(svio.ric[0]).normalized();
    map->camera_in_body = svio.tic[0];
    if (fast_depth_alignment)
        map->depth = fast_depth_alignment->makeReference(depth);
    if (sparse_depth_alignment)
    {
        const auto previous = std::atomic_load(&fast_visual_map);
        if (previous)
            for (const auto &ref : previous->sparse_depth)
                if (stamp_ns > ref->stamp_ns && stamp_ns - ref->stamp_ns <= 900000000)
                    map->sparse_depth.push_back(ref);
        const fast_visual::Pose camera{
            map->body.rotation * map->camera_to_body,
            map->body.position + map->body.rotation * map->camera_in_body};
        auto ref = sparse_depth_alignment->makeReference(depth, camera, stamp_ns);
        if (ref)
        {
            if (map->sparse_depth.size() >= 4)
                map->sparse_depth.erase(map->sparse_depth.begin());
            map->sparse_depth.push_back(std::move(ref));
        }
    }
    map->points.reserve(svio.f_manager.feature.size());
    for (const auto &feature : svio.f_manager.feature)
    {
        const int shift = feature.depth_shift;
        const int frame = feature.start_frame + shift;
        if (feature.solve_flag == 2 || !(feature.estimated_depth > .15 && feature.estimated_depth < 20) ||
            shift < 0 || static_cast<size_t>(shift) >= feature.feature_per_frame.size() ||
            frame < 0 || frame > WINDOW_SIZE)
            continue;
        const Eigen::Vector3d camera_point = feature.feature_per_frame[shift].pt * feature.estimated_depth;
        const Eigen::Vector3d body_point = svio.ric[0] * camera_point + svio.tic[0];
        const Eigen::Vector3d world_point = svio.Rs[frame] * body_point + svio.Ps[frame];
        if (world_point.allFinite())
            map->points.emplace(feature.feature_id, world_point);
    }
    std::shared_ptr<const LocalMapSnapshot> immutable = std::move(map);
    std::atomic_store(&fast_visual_map, immutable);
}

// thread: frontend for visual-inertial odometry
void trackPoints(const cv::Mat& mono_img, const cv::Mat& dpt_img, double cur_time, bool associate_depth,
                 uint64_t stamp_ns, SteadyClock::time_point received)
{
    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

    feature_tracker.trackImage(mono_img, cur_time);
    if (enable_fast_visual)
        publishFastVisual(stamp_ns, received, dpt_img);
    if (!associate_depth)
    {
        // tracked-only frame under the back-end cadence: depth is consumed only
        // by measurements, and this frame produces none
    }
    else if (USE_GMM)
    {
        feature_tracker.associateDepthGMM(dpt_img, USE_GMM_EXT);
        PHASE2_COUNTERS.gmm_depth_calls.fetch_add(1, std::memory_order_relaxed);
    }
    else
    {
        feature_tracker.associateDepthSimple(dpt_img);
        PHASE2_COUNTERS.simple_depth_calls.fetch_add(1, std::memory_order_relaxed);
    }

    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    double tf = std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
    track_point_times.push_back(tf*1000);
}

void trackLines(const cv::Mat& mono_img)
{
    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

    line_tracker.trackImage(mono_img);

    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    double tf = std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
    track_line_times.push_back(tf*1000);
}

void detectPlanes(const cv::Mat& dpt_img)
{
    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

    plane_detector.readDepthImage(dpt_img);
    plane_detector.runPlaneDetection();
    plane_detector.buildColorBook();
    plane_detector.buildMeasurement();
    PHASE2_COUNTERS.plane_detect_calls.fetch_add(1, std::memory_order_relaxed);

    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    double tf = std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
    track_plane_times.push_back(tf*1000);
}

void frontend_sync()
{
    std::ofstream frame_timing;
    if (const char *path = std::getenv("SVIO_FRONTEND_TIMING_CSV"))
    {
        frame_timing.open(path);
        if (!frame_timing)
            ROS_ERROR("Cannot write frontend timing CSV: %s", path);
        else
            frame_timing << "stamp_ns,feeds_backend,tracking_ms,frontend_service_ms\n";
    }
    while (true)
    {
        cv::Mat dpt_img, color_img, mono_img;
        sensor_msgs::Image::ConstPtr color_message, depth_message;
        double time;
        uint64_t stamp_ns = 0;
        SteadyClock::time_point rgb_received;
        bool feed_backend = true;

        // 1. sync depth & rgb
        std::unique_lock<std::mutex> lk(m_img_buf);
        con_img_buf.wait(lk, [&]
                {
            return stop_frontend || (!dpt_img_buf.empty() && !color_img_buf.empty());
                });
        if (stop_frontend)
            return;
        const auto frame_start = std::chrono::steady_clock::now();

        {
            double time_dpt = dpt_img_buf.front()->header.stamp.toSec();
            const auto &color = color_img_buf.front();
            double time_color = color.image->header.stamp.toSec();

            // 0.003s sync tolerance
            if(time_dpt < time_color - 0.003)
            {
                dpt_img_buf.pop();
                ROS_WARN("throw depth image");
            }
            else if(time_dpt > time_color + 0.003)
            {
                color_img_buf.pop();
                ROS_WARN("throw rgb image");
            }
            else
            {
                time = time_color;

                const bool pass_drop_gate = drop_frame_cnt == DROP_FRAME;
                if (pass_drop_gate)
                    drop_frame_cnt = 0;
                else
                    drop_frame_cnt++;

                const bool frame_admitted = pass_drop_gate && shouldProcessFrameByFrequency(time);
                if (frame_admitted && ENABLE_BACKEND_FREQ_GATE)
                    feed_backend = frequencyGateAdmits(time);
                if (frame_admitted)
                {
                    rgb_received = color.received;
                    stamp_ns = color.image->header.stamp.toNSec();
                    color_message = color.image;
                    depth_message = dpt_img_buf.front();
                }
                color_img_buf.pop();
                dpt_img_buf.pop();
            }
        }

        lk.unlock();

        if (color_message)
        {
            const auto copy_as = [](const sensor_msgs::Image::ConstPtr &message,
                                    const char *raw_type, const char *legacy_encoding) {
                if (message->encoding == raw_type || message->encoding == legacy_encoding)
                    return cv_bridge::toCvCopy(message)->image;
                // Preserve the original byte layout convention for older bags.
                sensor_msgs::Image legacy = *message;
                legacy.encoding = legacy_encoding;
                return cv_bridge::toCvCopy(legacy)->image;
            };
            color_img = copy_as(color_message, "8UC3", "bgr8");
            dpt_img = copy_as(depth_message, "16UC1", "mono16");
            cv::cvtColor(color_img, mono_img, cv::COLOR_BGR2GRAY);
            color_message.reset();
            depth_message.reset();
        }

        // 2. frontend processing
        if (!dpt_img.empty() && !color_img.empty())
        {
            PHASE2_COUNTERS.processed_frames.fetch_add(1, std::memory_order_relaxed);
            std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

            // Under the back-end cadence a tracked-only frame keeps every point
            // track alive (KLT, outlier rejection, starvation gate, learned
            // admission) but detects no new corners, runs no line or plane
            // front end, and produces no measurement.
            feature_tracker.setDetectNewFeatures(feed_backend);
            std::thread thread_points{trackPoints, mono_img, dpt_img, time, feed_backend,
                                      stamp_ns, rgb_received};
            std::thread thread_lines;
            std::thread thread_planes;
            if (feed_backend && ENABLE_LINE)
                thread_lines = std::thread(trackLines, mono_img);
            if (feed_backend && ENABLE_PLANE)
                thread_planes = std::thread(detectPlanes, dpt_img);
            thread_points.join();
            if (thread_lines.joinable())
                thread_lines.join();
            if (thread_planes.joinable())
                thread_planes.join();

            std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
            double tf = std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
            frontend_time.push_back(tf*1000);
            const auto log_frame = [&]()
            {
                if (frame_timing.is_open())
                {
                    const auto elapsed = std::chrono::steady_clock::now() - frame_start;
                    const double service_ms = std::chrono::duration<double, std::milli>(elapsed).count();
                    frame_timing << std::llround(time * 1e9) << ',' << feed_backend << ','
                                 << tf * 1000 << ',' << service_ms << std::endl;
                }
            };
            ROS_DEBUG("frontend costs %f ms", tf*1000);
            if (!feed_backend)
            {
                PHASE2_COUNTERS.tracked_only_frames.fetch_add(1, std::memory_order_relaxed);
                log_frame();
                continue;
            }

            // associate points and lines with planes
            if (ENABLE_PLANE)
            {
                feature_tracker.associatePlane(plane_detector);
                PHASE2_COUNTERS.plane_associate_calls.fetch_add(1, std::memory_order_relaxed);
            }
            if (ENABLE_LINE && ENABLE_PLANE)
                line_tracker.associatePlane(plane_detector);

            if (ENABLE_LINE)
                line_tracker.recordStats();

            // publish frontend results
            if (publish_debug)
            {
                pubPointImage(feature_tracker.drawImTrack(color_img), time);
                if (ENABLE_LINE)
                    pubLineImg(line_tracker.drawImTrack(color_img), time);
                if (ENABLE_PLANE)
                    pubPlaneSegmentation(plane_detector.drawImDetect(color_img), time);
            }

            // send measurements to backend
            m_m_buf.lock();
            Meas cur_meas;
            cur_meas.time = time;
            cur_meas.FillMeas(feature_tracker, line_tracker, plane_detector, ENABLE_LINE, ENABLE_PLANE);
            cur_meas.imColor = color_img;
            mea_buf.push({cur_meas, stamp_ns, rgb_received, SteadyClock::now(),
                          fast_depth_alignment || sparse_depth_alignment ? dpt_img : cv::Mat()});
            const uint64_t enqueued = PHASE2_COUNTERS.enqueued_frames.fetch_add(1, std::memory_order_relaxed) + 1;
            m_m_buf.unlock();
            con_m_buf.notify_one();
            log_frame();
            if (enqueued % 100 == 0)
                logPhase2Counters(false);
        }
    }
}


// thread: backend for visual-inertial odometry
void backend_sync()
{
    std::ofstream frame_timing;
    std::ofstream pose_latency;
    if (const char *path = std::getenv("SVIO_POSE_LATENCY_CSV"))
    {
        pose_latency.open(path);
        if (!pose_latency)
            ROS_ERROR("Cannot write pose latency CSV: %s", path);
        else
            pose_latency << "stamp_ns,status,rgb_received_ns,enqueued_ns,backend_start_ns,published_ns\n";
    }
    const auto ns = [](SteadyClock::time_point value) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch()).count();
    };
    if (const char *path = std::getenv("SVIO_BACKEND_TIMING_CSV"))
    {
        frame_timing.open(path);
        if (!frame_timing)
            ROS_ERROR("Cannot write backend timing CSV: %s", path);
        else
            frame_timing << "stamp_ns,sliding_window_ms\n";
    }
    while (true)
    {
        std::vector<sensor_msgs::ImuConstPtr> IMUs;
        TimedMeasurement timed;
        Meas &vision_meas = timed.measurement;
        
        // 1. sync imu & frontend measurement
        std::unique_lock<std::mutex> lk(m_m_buf);
        con_m_buf.wait(lk, [&]
                {
            return stop_backend || (!imu_buf.empty() && !mea_buf.empty() &&
                                    imu_buf.back()->header.stamp.toSec() > mea_buf.front().measurement.time);
                });
        if (stop_backend)
            return;
        {
            const double measurement_time = mea_buf.front().measurement.time;
            if (!(imu_buf.front()->header.stamp.toSec() < measurement_time))
            {
                ROS_WARN("throw vision measurements, only should happen at the beginning");
                if (pose_latency)
                {
                    const auto &skipped = mea_buf.front();
                    pose_latency << skipped.stamp_ns << ",missing_imu," << ns(skipped.rgb_received)
                                 << ',' << ns(skipped.enqueued) << ",,\n";
                }
                mea_buf.pop();
            }
            else
            {
                while (imu_buf.front()->header.stamp.toSec() < measurement_time)
                {
                    IMUs.emplace_back(imu_buf.front());
                    imu_buf.pop();
                }
                IMUs.emplace_back(imu_buf.front());

                timed = mea_buf.front();
                mea_buf.pop();
            }
        }
        lk.unlock();

        // 2. backend processing
        if (!IMUs.empty())
        {
            m_estimator.lock();
            const auto backend_start = SteadyClock::now();

            // process imu 
            double dx = 0, dy = 0, dz = 0, rx = 0, ry = 0, rz = 0;
            for (auto &imu_msg : IMUs)
            {
                double t = imu_msg->header.stamp.toSec();
                double img_t = vision_meas.time;
                if (t <= img_t)
                { 
                    if (current_time < 0)
                        current_time = t;
                    double dt = t - current_time;
                    ROS_ASSERT(dt >= 0);
                    current_time = t;
                    dx = imu_msg->linear_acceleration.x*ACC_MULT;
                    dy = imu_msg->linear_acceleration.y*ACC_MULT;
                    dz = imu_msg->linear_acceleration.z*ACC_MULT;
                    rx = imu_msg->angular_velocity.x;
                    ry = imu_msg->angular_velocity.y;
                    rz = imu_msg->angular_velocity.z;
                    Vector3d acc(dx, dy, dz);
                    Vector3d gyo(rx, ry, rz); 
                    svio.processIMU(dt, acc, gyo);
                    //printf("imu: dt:%f a: %f %f %f w: %f %f %f\n",dt, dx, dy, dz, rx, ry, rz);
                }
                else
                {
                    double dt_1 = img_t - current_time;
                    double dt_2 = t - img_t;
                    current_time = img_t;
                    ROS_ASSERT(dt_1 >= 0);
                    ROS_ASSERT(dt_2 >= 0);
                    ROS_ASSERT(dt_1 + dt_2 > 0);
                    double w1 = dt_2 / (dt_1 + dt_2);
                    double w2 = dt_1 / (dt_1 + dt_2);
                    dx = w1 * dx + w2 * imu_msg->linear_acceleration.x*ACC_MULT;
                    dy = w1 * dy + w2 * imu_msg->linear_acceleration.y*ACC_MULT;
                    dz = w1 * dz + w2 * imu_msg->linear_acceleration.z*ACC_MULT;
                    rx = w1 * rx + w2 * imu_msg->angular_velocity.x;
                    ry = w1 * ry + w2 * imu_msg->angular_velocity.y;
                    rz = w1 * rz + w2 * imu_msg->angular_velocity.z;
                    Vector3d acc(dx, dy, dz);
                    Vector3d gyo(rx, ry, rz); 
                    svio.processIMU(dt_1, acc, gyo);
                    //printf("imu: dt:%f a: %f %f %f w: %f %f %f\n",dt_1, dx, dy, dz, rx, ry, rz);
                }
            }

            // process image    
            std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
            svio.processImage_Init(vision_meas);
            std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
            double tvio = std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
            vio_times.push_back(tvio*1000);
            if (frame_timing.is_open())
                frame_timing << std::llround(vision_meas.time * 1e9) << ','
                             << tvio * 1000 << std::endl;
            ROS_DEBUG("VIO costs %f ms", tvio*1000);

            if (imu_pose_predictor && svio.solver_flag != INITIAL)
            {
                constexpr int j = WINDOW_SIZE;
                imu_pose_predictor->correct({
                    svio.Ps[j], Eigen::Quaterniond(svio.Rs[j]), svio.Vs[j],
                    svio.Bas[j], svio.Bgs[j], svio.mg,
                    {static_cast<int64_t>(timed.stamp_ns), svio.acc_0, svio.gyr_0}});
            }

            if (publish_debug && ENABLE_LINE && svio.solver_flag != INITIAL)
            {
                cv::Mat imCluster = svio.l_manager.drawImCluster(vision_meas.imColor, svio.a_map, svio.frame_count-1);
                pubLineClusterImg(imCluster, vision_meas.time);
            }

            // if (svio.l_manager.vanish_l.size() > 0 && svio.l_manager.vanish_l.back().hvps.size() > 0)
            //     exit(1);

            // publish backend result
            SteadyClock::time_point published_at;
            pubOdometry(svio, vision_meas.time, publish_debug, pose_latency ? &published_at : nullptr);
            if (enable_fast_visual && svio.solver_flag != INITIAL)
                updateFastVisualMap(timed.stamp_ns, timed.depth);
            if (pose_latency)
            {
                const bool published = published_at != SteadyClock::time_point{};
                pose_latency << timed.stamp_ns << (published ? ",published," : ",initializing,")
                             << ns(timed.rgb_received) << ',' << ns(timed.enqueued)
                             << ',' << ns(backend_start) << ',';
                if (published)
                    pose_latency << ns(published_at);
                pose_latency << '\n';
            }
            if (publish_debug)
            {
                pubKeyPoses(svio, vision_meas.time);
                pubCameraPose(svio, vision_meas.time);
                pubPointCloud(svio, vision_meas.time);
                if (ENABLE_PLANE)
                    pubPlanePointCloud(svio, vision_meas.time, true, true);
                if (ENABLE_LINE)
                    pubLineCloud(svio, vision_meas.time);
            }
            pubTF(svio, vision_meas.time);
            pubKeyframe(svio, vision_meas.time);

            m_estimator.unlock();
        }
    }
}

template<typename T>
void calstats(std::vector<T> vec, double& mean, double& var, double& size)
{
    double sum = std::accumulate(vec.begin(), vec.end(), 0.0);
    mean = sum / vec.size();
    var = 0.0;
    for(int i = 0; i < vec.size(); i++)
        var += pow(vec[i]-mean, 2);
    var /= vec.size();
    var = sqrt(var);
    size = vec.size();   
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "svio_estimator");
    ros::NodeHandle n("~");
    n.param("publish_debug", publish_debug, true);
    ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME,
                                  publish_debug ? ros::console::levels::Debug : ros::console::levels::Info);
    readParameters(n);
    registerPub(n);

    bool publish_predicted_pose = false;
    n.param("publish_predicted_pose", publish_predicted_pose, false);
    n.param("publish_fast_visual", enable_fast_visual, false);
    if (publish_predicted_pose || enable_fast_visual)
    {
        int max_age_ms = 250;
        n.param("prediction_max_correction_age_ms", max_age_ms, max_age_ms);
        if (max_age_ms <= 0 || max_age_ms > 1000)
        {
            ROS_FATAL("prediction_max_correction_age_ms must be in [1, 1000]");
            return 1;
        }
        imu_pose_predictor.reset(new ImuPosePredictor(int64_t{max_age_ms} * 1000000));
    }
    if (publish_predicted_pose)
    {
        pub_predicted_pose = n.advertise<geometry_msgs::PoseStamped>("predicted_pose", 2);
        if (const char *path = std::getenv("SVIO_PREDICTION_TIMING_CSV"))
        {
            prediction_timing.open(path);
            if (!prediction_timing)
                ROS_ERROR("Cannot write prediction timing CSV: %s", path);
            else
                prediction_timing << "stamp_ns,correction_stamp_ns,imu_received_ns,published_ns\n";
        }
    }
    if (enable_fast_visual)
    {
        pub_fast_visual = n.advertise<geometry_msgs::PoseStamped>("fast_visual_pose", 2);
        const char *fixed_timing_path = std::getenv("SVIO_FIXED_VISUAL_TIMING_CSV");
        bool enable_fixed_visual = false;
        n.param("publish_fixed_visual", enable_fixed_visual, false);
        if (enable_fixed_visual || fixed_timing_path)
            fixed_visual.reset(new fast_visual::FixedVisualPublisher(
                n.advertise<geometry_msgs::PoseStamped>("fixed_visual_pose", 2), fixed_timing_path));
        if (const char *path = std::getenv("SVIO_FAST_VISUAL_SPARSE_TRACKS_CSV"))
        {
            fast_visual_sparse_tracks.open(path);
            if (fast_visual_sparse_tracks)
            {
                fast_visual_sparse_tracks.precision(17);
                fast_visual_sparse_tracks << "stamp_ns,map_stamp_ns,source,px,py,pz,qx,qy,qz,qw,x,y,z,u,v\n";
            }
            else
                ROS_ERROR("Cannot write sparse visual tracks CSV: %s", path);
        }
        if (const char *path = std::getenv("SVIO_FAST_VISUAL_TIMING_CSV"))
        {
            fast_visual_timing.open(path);
            if (fast_visual_timing.is_open())
                fast_visual_timing << "stamp_ns,status,rgb_received_ns,solver_start_ns,finished_ns,"
                                      "map_stamp_ns,matches,inliers,rms,source\n";
        }
    }
    
    ROS_WARN("waiting for image and imu...");

    readRGBDParameters(n);

    svio.setParameter(CAM_NAMES);
    feature_tracker.readIntrinsicParameter(CAM_NAMES);
    bool enable_fast_depth = true;
    n.param("fast_visual_depth_fallback", enable_fast_depth, true);
    if (enable_fast_visual && enable_fast_depth)
        fast_depth_alignment.reset(new fast_visual::DepthAlignment(*feature_tracker.camera,
                                                                  feature_tracker.depthMapFactor));
    bool enable_sparse_depth = false;
    n.param("fast_visual_sparse_depth_fallback", enable_sparse_depth, false);
    const char *sparse_depth_env = std::getenv("SVIO_FAST_VISUAL_SPARSE_DEPTH");
    if (enable_fast_visual && (enable_sparse_depth ||
        (sparse_depth_env && std::string(sparse_depth_env) == "1")))
    {
        auto candidate = std::make_unique<fast_visual::SparseDepthAlignment>(
            *feature_tracker.camera, feature_tracker.depthMapFactor);
        if (candidate->supported())
            sparse_depth_alignment = std::move(candidate);
        else
            ROS_WARN("Sparse depth fallback requires rectified pinhole RGB-D");
    }
    if (ENABLE_LINE)
        line_tracker.setParameters(CAM_NAMES);
    if (ENABLE_PLANE)
        plane_detector.setParameters(CAM_NAMES);

    ros::Subscriber sub_imu = n.subscribe(IMU_TOPIC, 2000, imu_callback, ros::TransportHints().tcpNoDelay());
    ros::Subscriber sub_color = n.subscribe(COLOR_TOPIC, 2000, color_img_callback, ros::TransportHints().tcpNoDelay());
    ros::Subscriber sub_dpt = n.subscribe(DPT_TOPIC, 2000, dpt_callback, ros::TransportHints().tcpNoDelay());

    std::thread frontend_process{frontend_sync};
    std::thread backend_process{backend_sync};
    ros::spin();

    // Stop the workers before reading their timing vectors. The replay runner
    // drains buffered measurements before sending SIGINT.
    {
        std::lock_guard<std::mutex> lock(m_img_buf);
        stop_frontend = true;
    }
    con_img_buf.notify_all();
    frontend_process.join();
    fixed_visual.reset();
    {
        std::lock_guard<std::mutex> lock(m_m_buf);
        stop_backend = true;
    }
    con_m_buf.notify_all();
    backend_process.join();

    logPhase2Counters(true);
    if (ENABLE_LINE)
        line_tracker.printStats();
    
    std::ofstream foutA(VINS_STATS_PATH, std::ios::out);

    double mean = 0.0, var = 0.0, size = 0.0;
    calstats(track_point_times, mean, var, size);
    foutA << "track_point_time " << mean << " " << var << " " << size << endl;

    calstats(track_line_times, mean, var, size);
    foutA << "track_line_time " << mean << " " << var << " " << size << endl;

    calstats(track_plane_times, mean, var, size);
    foutA << "track_plane_time " << mean << " " << var << " " << size << endl;

    calstats(svio.marginalization_times, mean, var, size);
    foutA << "marginalization_time " << mean << " " << var << " " << size << endl;

    calstats(svio.structural_times, mean, var, size);
    foutA << "structural_time " << mean << " " << var << " " << size << endl;

    double sum_frontend_time = std::accumulate(frontend_time.begin(), frontend_time.end(), 0.0);
    double mean_frontend_time = sum_frontend_time / frontend_time.size();
    double var_frontend_time = 0.0;
    for(int i = 0; i < frontend_time.size(); i++)
        var_frontend_time += pow(frontend_time[i]-mean_frontend_time, 2);
    var_frontend_time /= frontend_time.size();
    var_frontend_time = sqrt(var_frontend_time);
    foutA << "frontend_time " << mean_frontend_time << " " << var_frontend_time << " " << frontend_time.size() << endl;
    printf("time for frontend: %fms(mean), %fms(variance)\n", mean_frontend_time, var_frontend_time); 
        
    double sum_vio_time = std::accumulate(vio_times.begin(), vio_times.end(), 0.0);
    double mean_vio_time = sum_vio_time / vio_times.size();
    double var_vio_time = 0.0;
    for(int i = 0; i < vio_times.size(); i++)
        var_vio_time += pow(vio_times[i]-mean_vio_time, 2);
    var_vio_time /= vio_times.size();
    var_vio_time = sqrt(var_vio_time);
    foutA << "swo_time " << mean_vio_time << " " << var_vio_time << " " << vio_times.size() << endl;
    printf("time for sliding-window optimization: %fms(mean), %fms(variance)\n", mean_vio_time, var_vio_time);

    double sum_ceres_time = std::accumulate(svio.ceres_times.begin(), svio.ceres_times.end(), 0.0);
    double mean_ceres_time = sum_ceres_time / svio.ceres_times.size();
    double var_ceres_time = 0.0;
    for(int i = 0; i < svio.ceres_times.size(); i++)
        var_ceres_time += pow(svio.ceres_times[i]-mean_ceres_time, 2);
    var_ceres_time /= svio.ceres_times.size();
    var_ceres_time = sqrt(var_ceres_time);
    foutA << "ceres_time " << mean_ceres_time << " " << var_ceres_time << " " << svio.ceres_times.size() << endl;
    printf("time for ceres-solver: %fms(mean), %fms(std)\n", mean_ceres_time, var_ceres_time);

    vector<double>& opt_res_cnts = svio.opt_res_cnts, &opt_var_cnts = svio.opt_var_cnts, &opt_dims = svio.opt_dims;
    double mean_opt_res_cnt = (std::accumulate(opt_res_cnts.begin(), opt_res_cnts.end(), 0.0)) / opt_res_cnts.size(), var_opt_res_cnt = 0.0;
    double mean_opt_var_cnt = (std::accumulate(opt_var_cnts.begin(), opt_var_cnts.end(), 0.0)) / opt_var_cnts.size(), var_opt_var_cnt = 0.0;
    double mean_opt_dim = (std::accumulate(opt_dims.begin(), opt_dims.end(), 0.0)) / opt_dims.size(), var_opt_dim = 0.0;
    for (int i = 0; i < opt_res_cnts.size(); i++)
    {
        var_opt_res_cnt += pow(opt_res_cnts[i]-mean_opt_res_cnt, 2);
        var_opt_var_cnt += pow(opt_var_cnts[i]-mean_opt_var_cnt, 2);
        var_opt_dim += pow(opt_dims[i]-mean_opt_dim, 2);
    }
    var_opt_var_cnt = sqrt(var_opt_var_cnt/opt_var_cnts.size());
    var_opt_res_cnt = sqrt(var_opt_res_cnt/opt_res_cnts.size());
    var_opt_dim = sqrt(var_opt_dim/opt_dims.size());
    foutA << "opt_dim " << mean_opt_dim << " " << var_opt_dim << " " << mean_opt_res_cnt << " " << var_opt_res_cnt << " "
        << mean_opt_var_cnt << " " << var_opt_var_cnt << endl;
    printf("In sliding-window-based optimization, residuals count %f(mean)/%f(std)", mean_opt_res_cnt, var_opt_res_cnt);
    printf(", variables count %f(mean)/%f(std)", mean_opt_var_cnt, var_opt_var_cnt);
    printf(", variables' dimension is %f(mean)/%f(std)\n", mean_opt_dim, var_opt_dim); 

    cout << "end" << endl;
    foutA.close();

    return 0;
}
