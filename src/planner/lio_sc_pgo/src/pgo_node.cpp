#include "lio_sc_pgo/scancontext/Scancontext.h"

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>

#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/registration/icp.h>
#include <pcl_conversions/pcl_conversions.h>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam_unstable/nonlinear/IncrementalFixedLagSmoother.h>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/u_int64.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <Eigen/Geometry>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace lio_sc_pgo
{
namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr std::size_t kFactorSlotCompactionMultiplier = 4;

using PointCloud = pcl::PointCloud<SCPointType>;
using ApproximateTimePolicy =
  message_filters::sync_policies::ApproximateTime<
  nav_msgs::msg::Odometry, sensor_msgs::msg::PointCloud2>;
using IncrementalFixedLagSmoother = gtsam::IncrementalFixedLagSmoother;
using KeyTimestampMap = gtsam::FixedLagSmoother::KeyTimestampMap;

struct PoseDelta
{
  double translation{0.0};
  double rotation{0.0};
};

struct Keyframe
{
  std::size_t index{0};
  double stamp_sec{0.0};
  gtsam::Pose3 raw_pose;
  PointCloud::Ptr cloud;
};

struct LoopRecord
{
  std::size_t from{0};
  std::size_t to{0};
  double yaw_radians{0.0};
  double icp_fitness{0.0};
};

struct PendingLoopFactor
{
  std::size_t from{0};
  std::size_t to{0};
  double yaw_radians{0.0};
  double icp_fitness{0.0};
  gtsam::Pose3 relative_pose;
};

double steadySeconds()
{
  return std::chrono::duration<double>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}

double stampSeconds(const builtin_interfaces::msg::Time & stamp)
{
  return static_cast<double>(stamp.sec) +
         static_cast<double>(stamp.nanosec) * 1e-9;
}

bool poseFromOdometry(
  const nav_msgs::msg::Odometry & message,
  gtsam::Pose3 & pose)
{
  const auto & position = message.pose.pose.position;
  const auto & orientation = message.pose.pose.orientation;
  if (!std::isfinite(position.x) || !std::isfinite(position.y) ||
    !std::isfinite(position.z) || !std::isfinite(orientation.x) ||
    !std::isfinite(orientation.y) || !std::isfinite(orientation.z) ||
    !std::isfinite(orientation.w))
  {
    return false;
  }

  Eigen::Quaterniond rotation(
    orientation.w, orientation.x, orientation.y, orientation.z);
  if (!rotation.coeffs().allFinite() || rotation.norm() < 1e-9) {
    return false;
  }
  rotation.normalize();

  pose = gtsam::Pose3(
    gtsam::Rot3::Quaternion(
      rotation.w(), rotation.x(), rotation.y(), rotation.z()),
    gtsam::Point3(position.x, position.y, position.z));
  return pose.translation().array().isFinite().all();
}

void writePose(
  const gtsam::Pose3 & pose,
  geometry_msgs::msg::Pose & output)
{
  const gtsam::Point3 & translation = pose.translation();
  output.position.x = translation.x();
  output.position.y = translation.y();
  output.position.z = translation.z();

  const auto quaternion = pose.rotation().toQuaternion();
  output.orientation.x = quaternion.x();
  output.orientation.y = quaternion.y();
  output.orientation.z = quaternion.z();
  output.orientation.w = quaternion.w();
}

PoseDelta poseDelta(
  const gtsam::Pose3 & before,
  const gtsam::Pose3 & after)
{
  const gtsam::Pose3 delta = before.between(after);
  const gtsam::Vector3 rotation =
    gtsam::Rot3::Logmap(delta.rotation());
  return PoseDelta{delta.translation().norm(), rotation.norm()};
}

gtsam::Pose3 poseFromMatrix(const Eigen::Matrix4f & transform)
{
  const Eigen::Matrix4d matrix = transform.cast<double>();
  return gtsam::Pose3(
    gtsam::Rot3(matrix.block<3, 3>(0, 0)),
    gtsam::Point3(
      matrix(0, 3), matrix(1, 3), matrix(2, 3)));
}

PointCloud::Ptr transformCloud(
  const PointCloud & cloud,
  const gtsam::Pose3 & pose)
{
  PointCloud::Ptr transformed(new PointCloud);
  const Eigen::Matrix4f transform = pose.matrix().cast<float>();
  pcl::transformPointCloud(cloud, *transformed, transform);
  return transformed;
}

PointCloud::Ptr voxelFilter(
  const PointCloud & cloud,
  double leaf_size)
{
  PointCloud::Ptr output(new PointCloud);
  if (leaf_size <= 0.0 || cloud.empty()) {
    *output = cloud;
    return output;
  }

  pcl::VoxelGrid<SCPointType> filter;
  filter.setLeafSize(
    static_cast<float>(leaf_size),
    static_cast<float>(leaf_size),
    static_cast<float>(leaf_size));
  filter.setInputCloud(cloud.makeShared());
  filter.filter(*output);
  return output;
}

PointCloud::Ptr cropRange(
  const PointCloud & cloud,
  double max_range)
{
  PointCloud::Ptr output(new PointCloud);
  output->points.reserve(cloud.points.size());
  const double max_range_squared = max_range * max_range;
  for (const auto & point : cloud.points) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
      !std::isfinite(point.z))
    {
      continue;
    }
    const double range_squared =
      point.x * point.x + point.y * point.y + point.z * point.z;
    if (range_squared <= max_range_squared) {
      output->points.push_back(point);
    }
  }
  output->width = static_cast<std::uint32_t>(output->points.size());
  output->height = 1;
  output->is_dense = true;
  return output;
}

}  // namespace

class LioScPgoNode : public rclcpp::Node
{
public:
  LioScPgoNode()
  : Node("lio_sc_pgo")
  {
    loadParameters();
    validateParameters();
    initializeNoiseModels();
    initializeGraph();
    initializeRosInterfaces();
    initializeWorkers();

    RCLCPP_INFO(
      get_logger(),
      "SC-PGO ready: keyframe %.2f m / %.1f deg, voxel %.2f m, "
      "SC threshold %.3f, exclude_recent %d, GTSAM ISAM2",
      keyframe_distance_, keyframe_angle_deg_, keyframe_voxel_size_,
      scan_context_distance_threshold_, scan_context_exclude_recent_);
  }

  ~LioScPgoNode() override
  {
    stop_.store(true, std::memory_order_release);
    loop_wake_cv_.notify_all();
    optimization_cv_.notify_all();
    if (loop_thread_.joinable()) {
      loop_thread_.join();
    }
    if (optimization_thread_.joinable()) {
      optimization_thread_.join();
    }
  }

private:
  void loadParameters()
  {
    input_odom_topic_ = declare_parameter<std::string>(
      "input_odom_topic", "/Odometry");
    input_cloud_topic_ = declare_parameter<std::string>(
      "input_cloud_topic", "/cloud_registered_body");
    input_health_topic_ = declare_parameter<std::string>(
      "input_health_topic", "/fastlio/valid");
    output_odom_topic_ = declare_parameter<std::string>(
      "output_odom_topic", "/LIO/pgo/odom");
    reset_epoch_topic_ = declare_parameter<std::string>(
      "reset_epoch_topic", "/LIO/pgo/pose_reset_epoch");
    health_topic_ = declare_parameter<std::string>(
      "health_topic", "/LIO/pgo/health");
    status_topic_ = declare_parameter<std::string>(
      "status_topic", "/LIO/pgo/status");
    loop_marker_topic_ = declare_parameter<std::string>(
      "loop_marker_topic", "/LIO/pgo/loop_markers");
    map_frame_ = declare_parameter<std::string>(
      "map_frame", "camera_init");
    output_child_frame_ = declare_parameter<std::string>(
      "output_child_frame", "body");

    keyframe_distance_ = declare_parameter<double>(
      "keyframe_distance", 0.5);
    keyframe_angle_deg_ = declare_parameter<double>(
      "keyframe_angle_deg", 10.0);
    keyframe_voxel_size_ = declare_parameter<double>(
      "keyframe_voxel_size", 0.4);
    max_cloud_range_ = declare_parameter<double>(
      "max_cloud_range", 25.0);
    const int max_keyframes = declare_parameter<int>(
      "max_keyframes", 500);
    max_keyframes_ = max_keyframes > 0
      ? static_cast<std::size_t>(max_keyframes)
      : 0;

    scan_context_lidar_height_ = declare_parameter<double>(
      "scan_context_lidar_height", 0.22);
    scan_context_max_radius_ = declare_parameter<double>(
      "scan_context_max_radius", 25.0);
    scan_context_distance_threshold_ = declare_parameter<double>(
      "scan_context_distance_threshold", 0.30);
    scan_context_exclude_recent_ = declare_parameter<int>(
      "scan_context_exclude_recent", 30);

    loop_history_search_radius_ = declare_parameter<int>(
      "loop_history_search_radius", 25);
    icp_voxel_size_ = declare_parameter<double>(
      "icp_voxel_size", 0.4);
    icp_max_correspondence_distance_ = declare_parameter<double>(
      "icp_max_correspondence_distance", 150.0);
    icp_max_iterations_ = declare_parameter<int>(
      "icp_max_iterations", 100);
    icp_transformation_epsilon_ = declare_parameter<double>(
      "icp_transformation_epsilon", 1e-6);
    icp_euclidean_fitness_epsilon_ = declare_parameter<double>(
      "icp_euclidean_fitness_epsilon", 1e-6);
    loop_fitness_score_threshold_ = declare_parameter<double>(
      "loop_fitness_score_threshold", 0.3);
    loop_detection_period_sec_ = declare_parameter<double>(
      "loop_detection_period_sec", 1.0);

    prior_variance_ = declare_parameter<double>(
      "prior_variance", 1e-12);
    odom_translation_variance_ = declare_parameter<double>(
      "odom_translation_variance", 1e-6);
    odom_rotation_variance_ = declare_parameter<double>(
      "odom_rotation_variance", 1e-4);
    loop_noise_variance_ = declare_parameter<double>(
      "loop_noise_variance", 0.5);
    loop_cauchy_scale_ = declare_parameter<double>(
      "loop_cauchy_scale", 1.0);

    input_timeout_sec_ = declare_parameter<double>(
      "input_timeout_sec", 0.6);
    max_input_position_m_ = declare_parameter<double>(
      "max_input_position_m", 1000.0);
    max_input_step_m_ = declare_parameter<double>(
      "max_input_step_m", 3.0);
    max_input_gap_sec_ = declare_parameter<double>(
      "max_input_gap_sec", 2.0);

    pose_reset_translation_m_ = declare_parameter<double>(
      "pose_reset_translation_m", 0.25);
    pose_reset_rotation_deg_ = declare_parameter<double>(
      "pose_reset_rotation_deg", 5.0);
  }

  void validateParameters() const
  {
    if (keyframe_distance_ <= 0.0 || keyframe_angle_deg_ <= 0.0 ||
      keyframe_voxel_size_ <= 0.0 || max_cloud_range_ <= 0.0)
    {
      throw std::invalid_argument("invalid keyframe or cloud parameters");
    }
    if (max_keyframes_ == 0 ||
      max_keyframes_ <
      static_cast<std::size_t>(scan_context_exclude_recent_ + 2))
    {
      throw std::invalid_argument(
        "max_keyframes must exceed scan_context_exclude_recent");
    }
    if (!std::isfinite(scan_context_lidar_height_) ||
      scan_context_max_radius_ <= 0.0 ||
      scan_context_distance_threshold_ < 0.0 ||
      scan_context_exclude_recent_ < 1)
    {
      throw std::invalid_argument("invalid Scan Context parameters");
    }
    if (loop_history_search_radius_ < 0 || icp_voxel_size_ <= 0.0 ||
      icp_max_correspondence_distance_ <= 0.0 ||
      icp_max_iterations_ <= 0 || icp_transformation_epsilon_ <= 0.0 ||
      icp_euclidean_fitness_epsilon_ <= 0.0 ||
      loop_fitness_score_threshold_ <= 0.0 ||
      loop_detection_period_sec_ <= 0.0)
    {
      throw std::invalid_argument("invalid ICP or loop parameters");
    }
    if (prior_variance_ <= 0.0 || odom_translation_variance_ <= 0.0 ||
      odom_rotation_variance_ <= 0.0 || loop_noise_variance_ <= 0.0 ||
      loop_cauchy_scale_ <= 0.0)
    {
      throw std::invalid_argument("invalid GTSAM noise parameters");
    }
    if (input_timeout_sec_ <= 0.0 || max_input_position_m_ <= 0.0 ||
      max_input_step_m_ <= 0.0 || max_input_gap_sec_ <= 0.0)
    {
      throw std::invalid_argument("invalid input health parameters");
    }
    if (pose_reset_translation_m_ <= 0.0 ||
      pose_reset_rotation_deg_ <= 0.0)
    {
      throw std::invalid_argument("invalid pose reset parameters");
    }
  }

  void initializeNoiseModels()
  {
    const gtsam::Vector prior =
      gtsam::Vector::Constant(6, prior_variance_);
    prior_noise_ = gtsam::noiseModel::Diagonal::Variances(prior);

    gtsam::Vector odom(6);
    odom <<
      odom_translation_variance_,
      odom_translation_variance_,
      odom_translation_variance_,
      odom_rotation_variance_,
      odom_rotation_variance_,
      odom_rotation_variance_;
    odom_noise_ = gtsam::noiseModel::Diagonal::Variances(odom);

    const gtsam::Vector loop =
      gtsam::Vector::Constant(6, loop_noise_variance_);
    loop_noise_ = gtsam::noiseModel::Robust::Create(
      gtsam::noiseModel::mEstimator::Cauchy::Create(loop_cauchy_scale_),
      gtsam::noiseModel::Diagonal::Variances(loop));
  }

  void initializeGraph()
  {
    smoother_ = createSmoother();
    sc_manager_ = std::make_unique<SCManager>(
      scan_context_lidar_height_,
      scan_context_max_radius_,
      scan_context_distance_threshold_,
      scan_context_exclude_recent_);
  }

  void initializeRosInterfaces()
  {
    const auto odom_input_qos =
      rclcpp::QoS(rclcpp::KeepLast(20)).best_effort();
    const auto cloud_input_qos =
      rclcpp::QoS(rclcpp::KeepLast(20)).best_effort();

    odom_sub_.subscribe(
      this, input_odom_topic_, odom_input_qos.get_rmw_qos_profile());
    cloud_sub_.subscribe(
      this, input_cloud_topic_, cloud_input_qos.get_rmw_qos_profile());
    synchronizer_ = std::make_shared<
      message_filters::Synchronizer<ApproximateTimePolicy>>(
      ApproximateTimePolicy(20), odom_sub_, cloud_sub_);
    synchronizer_->setAgePenalty(0.1);
    synchronizer_->registerCallback(
      std::bind(
        &LioScPgoNode::synchronizedCallback, this,
        std::placeholders::_1, std::placeholders::_2));

    if (!input_health_topic_.empty()) {
      input_health_sub_ = create_subscription<std_msgs::msg::Bool>(
        input_health_topic_,
        rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::Bool::ConstSharedPtr message) {
          onFastlioHealth(message);
        });
    }

    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(
      output_odom_topic_, rclcpp::QoS(20).reliable());
    reset_epoch_pub_ = create_publisher<std_msgs::msg::UInt64>(
      reset_epoch_topic_, rclcpp::QoS(1).reliable().transient_local());
    health_pub_ = create_publisher<std_msgs::msg::Bool>(
      health_topic_, rclcpp::QoS(1).reliable().transient_local());
    status_pub_ = create_publisher<std_msgs::msg::String>(
      status_topic_, rclcpp::QoS(5).reliable());
    loop_marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      loop_marker_topic_, rclcpp::QoS(5).reliable());

    publishHealth(false);
    publishResetEpoch();

    health_timer_ = create_wall_timer(
      std::chrono::milliseconds(100),
      [this]() { healthTimerCallback(); });
    status_timer_ = create_wall_timer(
      std::chrono::seconds(1),
      [this]() { statusTimerCallback(); });
  }

  void initializeWorkers()
  {
    loop_thread_ = std::thread(&LioScPgoNode::loopWorker, this);
    optimization_thread_ =
      std::thread(&LioScPgoNode::optimizationWorker, this);
  }

  PointCloud::Ptr prepareKeyframeCloud(const PointCloud & cloud) const
  {
    const PointCloud::Ptr range_filtered =
      cropRange(cloud, max_cloud_range_);
    return voxelFilter(*range_filtered, keyframe_voxel_size_);
  }

  std::unique_ptr<IncrementalFixedLagSmoother> createSmoother() const
  {
    gtsam::ISAM2Params parameters;
    parameters.relinearizeThreshold = 0.01;
    parameters.relinearizeSkip = 1;
    return std::make_unique<IncrementalFixedLagSmoother>(
      static_cast<double>(max_keyframes_ - 1), parameters);
  }

  std::size_t activeFactorCountLocked() const
  {
    if (!smoother_) {
      return 0;
    }
    std::size_t count = 0;
    for (const auto & factor : smoother_->getFactors()) {
      if (factor) {
        ++count;
      }
    }
    return count;
  }

  void compactSmootherLocked()
  {
    if (!smoother_ || keyframes_.empty()) {
      return;
    }

    gtsam::NonlinearFactorGraph compact_graph;
    compact_graph.reserve(activeFactorCountLocked());
    for (const auto & factor : smoother_->getFactors()) {
      if (factor) {
        compact_graph.push_back(factor);
      }
    }

    const gtsam::Values compact_initial =
      smoother_->getLinearizationPoint();
    KeyTimestampMap timestamps;
    for (const auto & keyframe : keyframes_) {
      timestamps[static_cast<gtsam::Key>(keyframe.index)] =
        static_cast<double>(keyframe.index);
    }

    std::unique_ptr<IncrementalFixedLagSmoother> compacted = createSmoother();
    compacted->update(compact_graph, compact_initial, timestamps);
    smoother_ = std::move(compacted);
  }

  bool keyframeOffsetLocked(
    std::size_t keyframe_index,
    std::size_t & offset) const
  {
    if (keyframes_.empty() || keyframe_index < keyframes_.front().index) {
      return false;
    }
    offset = keyframe_index - keyframes_.front().index;
    return offset < keyframes_.size() && offset < optimized_poses_.size();
  }

  void pruneOldestKeyframesLocked(std::size_t requested_count)
  {
    const std::size_t drop_count =
      std::min(requested_count, keyframes_.size());
    if (drop_count == 0) {
      return;
    }

    keyframes_.erase(
      keyframes_.begin(),
      keyframes_.begin() + static_cast<std::ptrdiff_t>(drop_count));
    const std::size_t pose_drop_count =
      std::min(drop_count, optimized_poses_.size());
    optimized_poses_.erase(
      optimized_poses_.begin(),
      optimized_poses_.begin() +
      static_cast<std::ptrdiff_t>(pose_drop_count));

    {
      std::lock_guard<std::mutex> scan_lock(scan_context_mutex_);
      sc_manager_->popOldest(drop_count);
    }

    if (keyframes_.empty()) {
      accepted_loop_pairs_.clear();
      loop_records_.clear();
      pending_loops_.clear();
      return;
    }

    const std::size_t oldest_index = keyframes_.front().index;
    pending_loops_.erase(
      std::remove_if(
        pending_loops_.begin(), pending_loops_.end(),
        [oldest_index](const PendingLoopFactor & loop) {
          return loop.from < oldest_index || loop.to < oldest_index;
        }),
      pending_loops_.end());
    for (auto it = accepted_loop_pairs_.begin();
      it != accepted_loop_pairs_.end();)
    {
      if (it->first < oldest_index || it->second < oldest_index) {
        it = accepted_loop_pairs_.erase(it);
      } else {
        ++it;
      }
    }
    loop_records_.erase(
      std::remove_if(
        loop_records_.begin(), loop_records_.end(),
        [oldest_index](const LoopRecord & record) {
          return record.from < oldest_index || record.to < oldest_index;
        }),
      loop_records_.end());
  }

  bool addKeyframeLocked(
    const gtsam::Pose3 & raw_pose,
    double stamp_sec,
    const PointCloud::Ptr & cloud)
  {
    if (!cloud || cloud->empty()) {
      return false;
    }

    const std::size_t index = next_keyframe_index_++;
    {
      std::lock_guard<std::mutex> scan_lock(scan_context_mutex_);
      sc_manager_->makeAndSaveScancontextAndKeys(*cloud);
    }

    Keyframe keyframe;
    keyframe.index = index;
    keyframe.stamp_sec = stamp_sec;
    keyframe.raw_pose = raw_pose;
    keyframe.cloud = cloud;

    if (index == 0) {
      pending_factors_.add(
        gtsam::PriorFactor<gtsam::Pose3>(
          0, raw_pose, prior_noise_));
      pending_initial_.insert(0, raw_pose);
      optimized_poses_.push_back(raw_pose);
    } else {
      const gtsam::Pose3 relative =
        keyframes_.back().raw_pose.between(raw_pose);
      const gtsam::Pose3 initial_pose =
        optimized_poses_.back() * relative;
      pending_factors_.add(
        gtsam::BetweenFactor<gtsam::Pose3>(
          index - 1, index, relative, odom_noise_));
      pending_initial_.insert(index, initial_pose);
      optimized_poses_.push_back(initial_pose);
    }
    pending_timestamps_[static_cast<gtsam::Key>(index)] =
      static_cast<double>(index);

    keyframes_.push_back(keyframe);
    if (keyframes_.size() > max_keyframes_) {
      pruneOldestKeyframesLocked(keyframes_.size() - max_keyframes_);
    }
    correction_ =
      optimized_poses_.back() * keyframes_.back().raw_pose.inverse();
    have_correction_ = true;
    return true;
  }

  void resetGraphLocked(const std::string & reason)
  {
    ++graph_generation_;
    keyframes_.clear();
    optimized_poses_.clear();
    pending_factors_ = gtsam::NonlinearFactorGraph();
    pending_initial_.clear();
    pending_timestamps_.clear();
    pending_loops_.clear();
    current_estimate_.clear();
    accepted_loop_pairs_.clear();
    accepted_loops_total_ = 0;
    next_keyframe_index_ = 0;
    loop_records_.clear();

    smoother_ = createSmoother();

    {
      std::lock_guard<std::mutex> scan_lock(scan_context_mutex_);
      sc_manager_ = std::make_unique<SCManager>(
        scan_context_lidar_height_,
        scan_context_max_radius_,
        scan_context_distance_threshold_,
        scan_context_exclude_recent_);
    }

    have_correction_ = false;
    correction_ = gtsam::Pose3();
    accumulated_translation_ = 0.0;
    accumulated_rotation_ = 0.0;
    have_last_raw_pose_ = false;
    RCLCPP_WARN(get_logger(), "Reset SC-PGO graph: %s", reason.c_str());
  }

  void bumpResetEpochLocked()
  {
    ++reset_epoch_;
    publishResetEpoch();
  }

  void publishResetEpoch()
  {
    std_msgs::msg::UInt64 message;
    message.data = reset_epoch_;
    reset_epoch_pub_->publish(message);
  }

  void publishHealth(bool healthy)
  {
    std_msgs::msg::Bool message;
    message.data = healthy;
    health_pub_->publish(message);
  }

  bool inputFreshLocked(double now_sec) const
  {
    return input_seen_ && last_sync_receive_sec_ > 0.0 &&
           now_sec - last_sync_receive_sec_ <= input_timeout_sec_;
  }

  bool inputHealthyLocked(double now_sec) const
  {
    return inputFreshLocked(now_sec) &&
           (!fastlio_health_seen_ || fastlio_valid_);
  }

  void synchronizedCallback(
    const nav_msgs::msg::Odometry::ConstSharedPtr & odom_message,
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr & cloud_message)
  {
    const double stamp_sec = stampSeconds(odom_message->header.stamp);
    gtsam::Pose3 raw_pose;
    if (!poseFromOdometry(*odom_message, raw_pose) ||
      raw_pose.translation().norm() > max_input_position_m_)
    {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "Ignoring invalid FAST-LIO odometry");
      return;
    }

    pcl::PointCloud<pcl::PointXYZ> parsed_xyz;
    try {
      pcl::fromROSMsg(*cloud_message, parsed_xyz);
    } catch (const std::exception & error) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "Ignoring unreadable point cloud: %s", error.what());
      return;
    }
    PointCloud::Ptr parsed(new PointCloud);
    parsed->points.reserve(parsed_xyz.points.size());
    for (const auto & point : parsed_xyz.points) {
      SCPointType converted;
      converted.x = point.x;
      converted.y = point.y;
      converted.z = point.z;
      converted.intensity = 0.0f;
      parsed->points.push_back(converted);
    }
    parsed->width = static_cast<std::uint32_t>(parsed->points.size());
    parsed->height = 1;
    parsed->is_dense = parsed_xyz.is_dense;

    bool keyframe_added = false;
    bool have_correction = false;
    gtsam::Pose3 correction;
    nav_msgs::msg::Odometry output = *odom_message;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (fastlio_health_seen_ && !fastlio_valid_) {
        return;
      }

      last_sync_receive_sec_ = steadySeconds();
      input_seen_ = true;

      if (resume_after_gap_) {
        const bool had_graph = !keyframes_.empty();
        resetGraphLocked("LIO input resumed after a health gap");
        resume_after_gap_ = false;
        if (had_graph) {
          bumpResetEpochLocked();
        }
      }

      if (have_last_raw_pose_) {
        const double dt = stamp_sec - last_raw_stamp_sec_;
        const PoseDelta step = poseDelta(last_raw_pose_, raw_pose);
        const bool timestamp_gap =
          dt < 0.0 || dt > max_input_gap_sec_;
        const bool pose_jump =
          step.translation > max_input_step_m_;
        if (timestamp_gap || pose_jump) {
          resetGraphLocked(
            "FAST-LIO input discontinuity of " +
            std::to_string(step.translation) + " m");
          bumpResetEpochLocked();
        }
      }

      bool should_make_keyframe = keyframes_.empty();
      if (!should_make_keyframe && have_last_raw_pose_) {
        const PoseDelta increment =
          poseDelta(last_raw_pose_, raw_pose);
        accumulated_translation_ += increment.translation;
        accumulated_rotation_ += increment.rotation;
        should_make_keyframe =
          accumulated_translation_ >= keyframe_distance_ ||
          accumulated_rotation_ >=
          keyframe_angle_deg_ * kPi / 180.0;
      }

      if (should_make_keyframe) {
        const PointCloud::Ptr keyframe_cloud =
          prepareKeyframeCloud(*parsed);
        keyframe_added = addKeyframeLocked(
          raw_pose, stamp_sec, keyframe_cloud);
        if (keyframe_added) {
          accumulated_translation_ = 0.0;
          accumulated_rotation_ = 0.0;
        }
      }

      last_raw_pose_ = raw_pose;
      last_raw_stamp_sec_ = stamp_sec;
      have_last_raw_pose_ = true;

      have_correction = have_correction_;
      correction = correction_;
    }

    if (keyframe_added) {
      requestOptimization();
      wakeLoopWorker();
    }

    const gtsam::Pose3 output_pose =
      have_correction ? correction * raw_pose : raw_pose;
    output.header.frame_id = map_frame_;
    output.child_frame_id = output_child_frame_;
    writePose(output_pose, output.pose.pose);

    publishHealth(true);
    odom_pub_->publish(output);
  }

  void onFastlioHealth(const std_msgs::msg::Bool::ConstSharedPtr & message)
  {
    bool healthy = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      fastlio_health_seen_ = true;
      fastlio_valid_ = message->data;
      if (!fastlio_valid_) {
        resume_after_gap_ = true;
      }
      healthy = inputHealthyLocked(steadySeconds());
    }
    publishHealth(healthy);
    if (!message->data) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "FAST-LIO reported invalid localization; SC-PGO health is paused");
    }
  }

  void healthTimerCallback()
  {
    bool healthy = false;
    bool timed_out = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      const double now_sec = steadySeconds();
      if (input_seen_ && !inputFreshLocked(now_sec) &&
        !resume_after_gap_)
      {
        resume_after_gap_ = true;
        timed_out = true;
      }
      healthy = inputHealthyLocked(now_sec);
      if (healthy != last_reported_health_) {
        last_reported_health_ = healthy;
        RCLCPP_INFO(
          get_logger(), "SC-PGO health is %s",
          healthy ? "healthy" : "paused");
      }
    }
    if (timed_out) {
      RCLCPP_WARN(
        get_logger(),
        "No synchronized LIO input for %.2f s; SC-PGO output paused",
        input_timeout_sec_);
    }
    publishHealth(healthy);
  }

  void statusTimerCallback()
  {
    std::ostringstream payload;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      const bool healthy =
        inputHealthyLocked(steadySeconds());
      payload << std::setprecision(6)
              << "{\"healthy\":" << (healthy ? "true" : "false")
              << ",\"keyframes\":" << keyframes_.size()
              << ",\"max_keyframes\":" << max_keyframes_
              << ",\"keyframes_total\":" << next_keyframe_index_
              << ",\"graph_variables\":" << current_estimate_.size()
              << ",\"graph_factors\":" << activeFactorCountLocked()
              << ",\"graph_factor_slots\":"
              << (smoother_ ? smoother_->getFactors().size() : 0)
              << ",\"accepted_loops\":" << accepted_loops_total_
              << ",\"active_loop_records\":" << loop_records_.size()
              << ",\"reset_epoch\":" << reset_epoch_
              << ",\"sc_candidates\":" << scan_context_candidates_
              << ",\"icp_attempts\":" << icp_attempts_
              << ",\"icp_accepted\":" << accepted_loops_total_
              << ",\"last_sc_candidate\":"
              << last_scan_candidate_
              << ",\"last_sc_yaw_deg\":"
              << last_scan_yaw_deg_
              << ",\"last_icp_fitness\":"
              << last_loop_fitness_
              << ",\"last_loop_decision\":\""
              << last_loop_decision_
              << "\""
              << ",\"last_loop_yaw_deg\":"
              << last_loop_yaw_deg_
              << "}";
    }
    std_msgs::msg::String message;
    message.data = payload.str();
    status_pub_->publish(message);
  }

  void wakeLoopWorker()
  {
    {
      std::lock_guard<std::mutex> lock(loop_wake_mutex_);
      ++keyframe_serial_;
    }
    loop_wake_cv_.notify_one();
  }

  void requestOptimization()
  {
    {
      std::lock_guard<std::mutex> lock(optimization_mutex_);
      graph_dirty_ = true;
    }
    optimization_cv_.notify_one();
  }

  void loopWorker()
  {
    std::chrono::steady_clock::time_point next_detection =
      std::chrono::steady_clock::now();
    while (!stop_.load(std::memory_order_acquire)) {
      {
        std::unique_lock<std::mutex> lock(loop_wake_mutex_);
        loop_wake_cv_.wait(
          lock,
          [this]() {
            return stop_.load(std::memory_order_acquire) ||
                   keyframe_serial_ > processed_keyframe_serial_;
          });
        if (stop_.load(std::memory_order_acquire)) {
          return;
        }

        const auto now = std::chrono::steady_clock::now();
        if (next_detection > now) {
          loop_wake_cv_.wait_until(
            lock, next_detection,
            [this]() { return stop_.load(std::memory_order_acquire); });
          if (stop_.load(std::memory_order_acquire)) {
            return;
          }
        }
        processed_keyframe_serial_ = keyframe_serial_;
      }

      next_detection = std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(loop_detection_period_sec_));
      try {
        detectAndAddLoop();
      } catch (const std::exception & error) {
        RCLCPP_ERROR(
          get_logger(), "SC-PGO loop worker failed: %s", error.what());
      }
    }
  }

  void detectAndAddLoop()
  {
    std::size_t candidate_index = 0;
    std::size_t query_index = 0;
    std::uint64_t generation = 0;
    double yaw_radians = 0.0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (keyframes_.empty()) {
        return;
      }

      query_index = keyframes_.back().index;
      generation = graph_generation_;
      std::pair<int, float> scan_result{-1, 0.0f};
      {
        std::lock_guard<std::mutex> scan_lock(scan_context_mutex_);
        if (sc_manager_->size() != keyframes_.size()) {
          RCLCPP_ERROR(
            get_logger(),
            "Scan Context history %zu does not match keyframe window %zu",
            sc_manager_->size(), keyframes_.size());
          return;
        }
        scan_result =
          sc_manager_->detectLoopClosureID(keyframes_.size() - 1);
      }
      if (scan_result.first < 0) {
        last_scan_candidate_ = -1;
        last_loop_decision_ = "scan-not-found";
        return;
      }

      const std::size_t candidate_offset =
        static_cast<std::size_t>(scan_result.first);
      if (candidate_offset >= keyframes_.size() - 1) {
        return;
      }
      candidate_index = keyframes_.front().index + candidate_offset;
      yaw_radians = static_cast<double>(scan_result.second);
      ++scan_context_candidates_;
      last_scan_candidate_ =
        static_cast<std::int64_t>(candidate_index);
      last_scan_yaw_deg_ =
        yaw_radians * 180.0 / kPi;
      last_loop_decision_ = "icp-pending";
    }
    verifyAndAddLoop(
      generation, candidate_index, query_index, yaw_radians);
  }

  bool snapshotLoopClouds(
    std::uint64_t generation,
    std::size_t candidate_index,
    std::size_t query_index,
    gtsam::Pose3 & predicted_relative,
    PointCloud::Ptr & source,
    PointCloud::Ptr & target)
  {
    const auto loop_pair =
      std::make_pair(candidate_index, query_index);
    std::vector<std::pair<PointCloud::Ptr, gtsam::Pose3>> submap;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      std::size_t candidate_offset = 0;
      std::size_t query_offset = 0;
      if (generation != graph_generation_ ||
        !keyframeOffsetLocked(candidate_index, candidate_offset) ||
        !keyframeOffsetLocked(query_index, query_offset))
      {
        return false;
      }
      if (accepted_loop_pairs_.count(loop_pair) != 0) {
        return false;
      }

      predicted_relative =
        optimized_poses_[candidate_offset].between(
        optimized_poses_[query_offset]);
      source = keyframes_[query_offset].cloud;

      const int begin = std::max(
        0, static_cast<int>(candidate_offset) -
        loop_history_search_radius_);
      const int end = std::min(
        static_cast<int>(keyframes_.size()) - 1,
        static_cast<int>(candidate_offset) +
        loop_history_search_radius_);
      submap.reserve(static_cast<std::size_t>(end - begin + 1));
      for (int offset = begin; offset <= end; ++offset) {
        const std::size_t keyframe_offset =
          static_cast<std::size_t>(offset);
        if (keyframe_offset == query_offset) {
          continue;
        }
        submap.emplace_back(
          keyframes_[keyframe_offset].cloud,
          optimized_poses_[candidate_offset].between(
            optimized_poses_[keyframe_offset]));
      }
    }

    PointCloud::Ptr combined(new PointCloud);
    for (const auto & item : submap) {
      const PointCloud::Ptr transformed =
        transformCloud(*item.first, item.second);
      *combined += *transformed;
    }

    source = voxelFilter(*source, icp_voxel_size_);
    target = voxelFilter(*combined, icp_voxel_size_);
    return !source->empty() && !target->empty();
  }

  void verifyAndAddLoop(
    std::uint64_t generation,
    std::size_t candidate_index,
    std::size_t query_index,
    double yaw_radians)
  {
    gtsam::Pose3 predicted_relative;
    PointCloud::Ptr source;
    PointCloud::Ptr target;
    if (!snapshotLoopClouds(
        generation, candidate_index, query_index,
        predicted_relative, source, target))
    {
      return;
    }

    pcl::IterativeClosestPoint<SCPointType, SCPointType> icp;
    icp.setMaxCorrespondenceDistance(
      icp_max_correspondence_distance_);
    icp.setMaximumIterations(icp_max_iterations_);
    icp.setTransformationEpsilon(
      icp_transformation_epsilon_);
    icp.setEuclideanFitnessEpsilon(
      icp_euclidean_fitness_epsilon_);
    icp.setRANSACIterations(0);
    icp.setInputSource(source);
    icp.setInputTarget(target);

    PointCloud aligned;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      ++icp_attempts_;
    }
    icp.align(
      aligned,
      predicted_relative.matrix().cast<float>());
    if (!icp.hasConverged()) {
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        last_loop_decision_ = "icp-not-converged";
      }
      RCLCPP_DEBUG(
        get_logger(),
        "Rejected SC loop %zu <-> %zu: ICP did not converge",
        candidate_index, query_index);
      return;
    }

    const double fitness = icp.getFitnessScore();
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      last_loop_fitness_ = fitness;
    }
    if (!std::isfinite(fitness) ||
      fitness > loop_fitness_score_threshold_)
    {
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        last_loop_decision_ = "icp-fitness-rejected";
      }
      RCLCPP_DEBUG(
        get_logger(),
        "Rejected SC loop %zu <-> %zu: ICP fitness %.4f > %.4f",
        candidate_index, query_index,
        fitness, loop_fitness_score_threshold_);
      return;
    }

    const Eigen::Matrix4f final_transform =
      icp.getFinalTransformation();
    if (!final_transform.allFinite()) {
      return;
    }
    const gtsam::Pose3 relative_pose =
      poseFromMatrix(final_transform);
    const auto loop_pair =
      std::make_pair(candidate_index, query_index);

    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      std::size_t candidate_offset = 0;
      std::size_t query_offset = 0;
      if (generation != graph_generation_ ||
        !keyframeOffsetLocked(candidate_index, candidate_offset) ||
        !keyframeOffsetLocked(query_index, query_offset) ||
        accepted_loop_pairs_.count(loop_pair) != 0)
      {
        return;
      }

      pending_loops_.push_back(PendingLoopFactor{
        candidate_index,
        query_index,
        yaw_radians,
        fitness,
        relative_pose});
      accepted_loop_pairs_.insert(loop_pair);
      ++accepted_loops_total_;
      last_loop_yaw_deg_ = yaw_radians * 180.0 / kPi;
      last_loop_fitness_ = fitness;
      last_loop_decision_ = "accepted";
    }

    RCLCPP_INFO(
      get_logger(),
      "Accepted SC loop %zu <-> %zu: yaw shift %.1f deg, "
      "ICP fitness %.4f",
      candidate_index, query_index,
      yaw_radians * 180.0 / kPi, fitness);
    requestOptimization();
  }

  void optimizationWorker()
  {
    while (!stop_.load(std::memory_order_acquire)) {
      {
        std::unique_lock<std::mutex> lock(optimization_mutex_);
        optimization_cv_.wait(
          lock,
          [this]() {
            return stop_.load(std::memory_order_acquire) || graph_dirty_;
          });
        if (stop_.load(std::memory_order_acquire)) {
          return;
        }
        graph_dirty_ = false;
      }

      try {
        runOptimization();
      } catch (const std::exception & error) {
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          resetGraphLocked(
            std::string("GTSAM fixed-lag update failed: ") + error.what());
          bumpResetEpochLocked();
        }
        RCLCPP_ERROR(
          get_logger(), "GTSAM fixed-lag update failed: %s", error.what());
      }
    }
  }

  void runOptimization()
  {
    bool correction_changed = false;
    std::uint64_t published_reset_epoch = 0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      const bool has_odometry_update =
        !pending_factors_.empty() || !pending_initial_.empty() ||
        !pending_timestamps_.empty();
      if (!has_odometry_update && pending_loops_.empty()) {
        return;
      }

      if (pending_initial_.size() > max_keyframes_) {
        resetGraphLocked(
          "pending keyframes exceeded the fixed-lag window");
        bumpResetEpochLocked();
        return;
      }

      if (has_odometry_update) {
        smoother_->update(
          pending_factors_, pending_initial_, pending_timestamps_);
        pending_factors_.resize(0);
        pending_initial_.clear();
        pending_timestamps_.clear();
        current_estimate_ = smoother_->calculateEstimate();
      }

      std::size_t missing_prefix = 0;
      while (missing_prefix < keyframes_.size() &&
        !current_estimate_.exists(
          static_cast<gtsam::Key>(
            keyframes_[missing_prefix].index)))
      {
        ++missing_prefix;
      }
      if (missing_prefix > 0) {
        pruneOldestKeyframesLocked(missing_prefix);
      }

      bool missing_active_keyframe = false;
      for (const auto & keyframe : keyframes_) {
        if (!current_estimate_.exists(
            static_cast<gtsam::Key>(keyframe.index)))
        {
          missing_active_keyframe = true;
          break;
        }
      }
      if (missing_active_keyframe) {
        resetGraphLocked(
          "smoother estimate is missing an active keyframe");
        bumpResetEpochLocked();
        return;
      }

      gtsam::NonlinearFactorGraph loop_factors;
      std::vector<LoopRecord> applied_loops;
      if (!pending_loops_.empty()) {
        applied_loops.reserve(pending_loops_.size());
        for (const auto & loop : pending_loops_) {
          const gtsam::Key from = static_cast<gtsam::Key>(loop.from);
          const gtsam::Key to = static_cast<gtsam::Key>(loop.to);
          if (!current_estimate_.exists(from) ||
            !current_estimate_.exists(to))
          {
            continue;
          }
          loop_factors.add(
            gtsam::BetweenFactor<gtsam::Pose3>(
              from, to, loop.relative_pose, loop_noise_));
          applied_loops.push_back(LoopRecord{
            loop.from,
            loop.to,
            loop.yaw_radians,
            loop.icp_fitness});
        }
        pending_loops_.clear();
      }

      if (!loop_factors.empty()) {
        smoother_->update(loop_factors);
        current_estimate_ = smoother_->calculateEstimate();
        loop_records_.insert(
          loop_records_.end(),
          applied_loops.begin(), applied_loops.end());
      }

      if (!current_estimate_.exists(
          static_cast<gtsam::Key>(keyframes_.back().index)))
      {
        resetGraphLocked(
          "smoother estimate lost the newest keyframe");
        bumpResetEpochLocked();
        return;
      }

      if (smoother_->getFactors().size() >
        max_keyframes_ * kFactorSlotCompactionMultiplier)
      {
        compactSmootherLocked();
        current_estimate_ = smoother_->calculateEstimate();
        for (const auto & keyframe : keyframes_) {
          if (!current_estimate_.exists(
              static_cast<gtsam::Key>(keyframe.index)))
          {
            missing_active_keyframe = true;
            break;
          }
        }
      }
      if (missing_active_keyframe) {
        resetGraphLocked(
          "smoother estimate is missing an active keyframe");
        bumpResetEpochLocked();
        return;
      }
      for (std::size_t i = 0; i < keyframes_.size(); ++i) {
        optimized_poses_[i] =
          current_estimate_.at<gtsam::Pose3>(
            static_cast<gtsam::Key>(keyframes_[i].index));
      }

      if (keyframes_.empty()) {
        return;
      }
      const gtsam::Pose3 new_correction =
        optimized_poses_.back() *
        keyframes_.back().raw_pose.inverse();
      if (have_correction_) {
        const PoseDelta change =
          poseDelta(correction_, new_correction);
        correction_changed =
          change.translation >= pose_reset_translation_m_ ||
          change.rotation >= pose_reset_rotation_deg_ * kPi / 180.0;
        correction_ = new_correction;
        if (correction_changed) {
          bumpResetEpochLocked();
          published_reset_epoch = reset_epoch_;
        }
      } else {
        correction_ = new_correction;
        have_correction_ = true;
      }

      if (!loop_records_.empty()) {
        publishLoopMarkersLocked();
      }
    }

    if (correction_changed) {
      RCLCPP_INFO(
        get_logger(),
        "SC-PGO correction exceeded reset gate; published reset epoch %llu",
        static_cast<unsigned long long>(published_reset_epoch));
    }
  }

  void publishLoopMarkersLocked()
  {
    visualization_msgs::msg::MarkerArray markers;
    visualization_msgs::msg::Marker clear;
    clear.header.stamp = now();
    clear.header.frame_id = map_frame_;
    clear.ns = "sc_pgo_loops";
    clear.id = 0;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    markers.markers.push_back(clear);

    visualization_msgs::msg::Marker lines;
    lines.header.stamp = clear.header.stamp;
    lines.header.frame_id = map_frame_;
    lines.ns = "sc_pgo_loops";
    lines.id = 0;
    lines.type = visualization_msgs::msg::Marker::LINE_LIST;
    lines.action = visualization_msgs::msg::Marker::ADD;
    lines.pose.orientation.w = 1.0;
    lines.scale.x = 0.04;
    lines.color.r = 0.1f;
    lines.color.g = 0.9f;
    lines.color.b = 0.2f;
    lines.color.a = 0.9f;

    for (const auto & record : loop_records_) {
      std::size_t from_offset = 0;
      std::size_t to_offset = 0;
      if (!keyframeOffsetLocked(record.from, from_offset) ||
        !keyframeOffsetLocked(record.to, to_offset))
      {
        continue;
      }
      const gtsam::Point3 & from =
        optimized_poses_[from_offset].translation();
      const gtsam::Point3 & to =
        optimized_poses_[to_offset].translation();
      geometry_msgs::msg::Point first;
      first.x = from.x();
      first.y = from.y();
      first.z = from.z() + 0.8;
      geometry_msgs::msg::Point second;
      second.x = to.x();
      second.y = to.y();
      second.z = to.z() + 0.8;
      lines.points.push_back(first);
      lines.points.push_back(second);
    }
    if (!lines.points.empty()) {
      markers.markers.push_back(lines);
    }
    loop_marker_pub_->publish(markers);
  }

  std::string input_odom_topic_;
  std::string input_cloud_topic_;
  std::string input_health_topic_;
  std::string output_odom_topic_;
  std::string reset_epoch_topic_;
  std::string health_topic_;
  std::string status_topic_;
  std::string loop_marker_topic_;
  std::string map_frame_;
  std::string output_child_frame_;

  double keyframe_distance_{0.5};
  double keyframe_angle_deg_{10.0};
  double keyframe_voxel_size_{0.4};
  double max_cloud_range_{25.0};
  std::size_t max_keyframes_{500};

  double scan_context_lidar_height_{0.22};
  double scan_context_max_radius_{25.0};
  double scan_context_distance_threshold_{0.30};
  int scan_context_exclude_recent_{30};

  int loop_history_search_radius_{25};
  double icp_voxel_size_{0.4};
  double icp_max_correspondence_distance_{150.0};
  int icp_max_iterations_{100};
  double icp_transformation_epsilon_{1e-6};
  double icp_euclidean_fitness_epsilon_{1e-6};
  double loop_fitness_score_threshold_{0.3};
  double loop_detection_period_sec_{1.0};

  double prior_variance_{1e-12};
  double odom_translation_variance_{1e-6};
  double odom_rotation_variance_{1e-4};
  double loop_noise_variance_{0.5};
  double loop_cauchy_scale_{1.0};

  double input_timeout_sec_{0.6};
  double max_input_position_m_{1000.0};
  double max_input_step_m_{3.0};
  double max_input_gap_sec_{2.0};
  double pose_reset_translation_m_{0.25};
  double pose_reset_rotation_deg_{5.0};

  gtsam::SharedNoiseModel prior_noise_;
  gtsam::SharedNoiseModel odom_noise_;
  gtsam::SharedNoiseModel loop_noise_;

  std::atomic<bool> stop_{false};
  mutable std::mutex state_mutex_;
  std::mutex scan_context_mutex_;
  std::mutex loop_wake_mutex_;
  std::mutex optimization_mutex_;
  std::condition_variable loop_wake_cv_;
  std::condition_variable optimization_cv_;

  bool graph_dirty_{false};
  std::uint64_t keyframe_serial_{0};
  std::uint64_t processed_keyframe_serial_{0};

  std::unique_ptr<SCManager> sc_manager_;
  std::unique_ptr<IncrementalFixedLagSmoother> smoother_;
  gtsam::NonlinearFactorGraph pending_factors_;
  gtsam::Values pending_initial_;
  KeyTimestampMap pending_timestamps_;
  std::vector<PendingLoopFactor> pending_loops_;
  gtsam::Values current_estimate_;

  std::deque<Keyframe> keyframes_;
  std::deque<gtsam::Pose3> optimized_poses_;
  std::set<std::pair<std::size_t, std::size_t>> accepted_loop_pairs_;
  std::vector<LoopRecord> loop_records_;
  std::size_t next_keyframe_index_{0};
  std::size_t accepted_loops_total_{0};
  std::uint64_t graph_generation_{0};

  bool have_correction_{false};
  gtsam::Pose3 correction_;
  bool have_last_raw_pose_{false};
  gtsam::Pose3 last_raw_pose_;
  double last_raw_stamp_sec_{0.0};
  double accumulated_translation_{0.0};
  double accumulated_rotation_{0.0};

  bool input_seen_{false};
  double last_sync_receive_sec_{0.0};
  bool fastlio_health_seen_{false};
  bool fastlio_valid_{true};
  bool resume_after_gap_{false};
  bool last_reported_health_{false};
  std::uint64_t reset_epoch_{0};
  std::size_t scan_context_candidates_{0};
  std::size_t icp_attempts_{0};
  std::int64_t last_scan_candidate_{-1};
  double last_scan_yaw_deg_{0.0};
  double last_loop_yaw_deg_{0.0};
  double last_loop_fitness_{0.0};
  std::string last_loop_decision_{"waiting"};

  message_filters::Subscriber<nav_msgs::msg::Odometry> odom_sub_;
  message_filters::Subscriber<sensor_msgs::msg::PointCloud2> cloud_sub_;
  std::shared_ptr<
    message_filters::Synchronizer<ApproximateTimePolicy>> synchronizer_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr input_health_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<std_msgs::msg::UInt64>::SharedPtr reset_epoch_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr health_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
    loop_marker_pub_;
  rclcpp::TimerBase::SharedPtr health_timer_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  std::thread loop_thread_;
  std::thread optimization_thread_;
};

}  // namespace lio_sc_pgo

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<lio_sc_pgo::LioScPgoNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
