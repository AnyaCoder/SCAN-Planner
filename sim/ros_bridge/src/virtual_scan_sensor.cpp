#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <tf2_ros/transform_broadcaster.h>

namespace
{
constexpr uint32_t kRequestMagic = 0x434C4753U;
constexpr uint32_t kResponseMagic = 0x534C4753U;
constexpr uint16_t kProtocolVersion = 2;
constexpr uint32_t kMaxPointCount = 20000000U;
constexpr uint32_t kPoseStateMagic = 0x45534F50U;
constexpr uint16_t kPoseStateVersion = 1;

using Quaternion = std::array<double, 4>;

// Inverse of fastlio_bridge.yaml imu_to_base: the real base -> body
// mounting rotation used by /LIO/odom_imu and the base -> body TF.
constexpr Quaternion kBaseFromBodyQuaternion{
    -0.0142282559, 0.1237686620, -0.0013017932, 0.9922082344};

#pragma pack(push, 1)
struct CloudRequest
{
  uint32_t magic;
  uint16_t version;
  uint16_t reserved;  // Wire-format padding; keep pose_xyzw 4-byte aligned.
  float pose_xyzw[7];
  float primary_min_range_m;
  float secondary_min_range_m;
  float max_range_m;
  float planner_max_range_m;
};

struct CloudResponseHeader
{
  uint32_t magic;
  uint16_t version;
  uint16_t status;
  uint32_t point_count;
  uint32_t reserved;  // Wire-format padding for future response flags.
};

struct PoseStateSnapshot
{
  uint64_t sequence;
  uint32_t magic;
  uint16_t version;
  uint16_t size;
  int64_t wall_time_ns;
  double x;
  double y;
  double z;
  double yaw;
};
#pragma pack(pop)

static_assert(sizeof(CloudRequest) == 52, "unexpected GPU cloud request size");
static_assert(sizeof(CloudResponseHeader) == 16, "unexpected GPU cloud response size");
static_assert(sizeof(PoseStateSnapshot) == 56, "unexpected pose state size");

class PoseStateWriter
{
public:
  PoseStateWriter() = default;
  PoseStateWriter(const PoseStateWriter &) = delete;
  PoseStateWriter &operator=(const PoseStateWriter &) = delete;

  ~PoseStateWriter()
  {
    if (snapshot_ != nullptr)
    {
      munmap(snapshot_, sizeof(PoseStateSnapshot));
    }
  }

  bool open(const std::string &path, std::string &error)
  {
    const int descriptor = ::open(
        path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (descriptor < 0)
    {
      error = "cannot open " + path + ": " + std::strerror(errno);
      return false;
    }
    if (ftruncate(descriptor, static_cast<off_t>(sizeof(PoseStateSnapshot))) != 0)
    {
      error = "cannot size " + path + ": " + std::strerror(errno);
      close(descriptor);
      return false;
    }
    void *mapping = mmap(
        nullptr,
        sizeof(PoseStateSnapshot),
        PROT_READ | PROT_WRITE,
        MAP_SHARED,
        descriptor,
        0);
    const int saved_errno = errno;
    close(descriptor);
    if (mapping == MAP_FAILED)
    {
      error = "cannot map " + path + ": " + std::strerror(saved_errno);
      return false;
    }
    snapshot_ = static_cast<PoseStateSnapshot *>(mapping);
    __atomic_store_n(&snapshot_->sequence, 1U, __ATOMIC_RELEASE);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *snapshot_ = {};
    snapshot_->magic = kPoseStateMagic;
    snapshot_->version = kPoseStateVersion;
    snapshot_->size = static_cast<uint16_t>(sizeof(PoseStateSnapshot));
    std::atomic_thread_fence(std::memory_order_release);
    __atomic_store_n(&snapshot_->sequence, 0U, __ATOMIC_RELEASE);
    return true;
  }

  void write(
      const std::array<double, 3> &position,
      double yaw)
  {
    if (snapshot_ == nullptr)
    {
      return;
    }
    const uint64_t sequence =
        __atomic_load_n(&snapshot_->sequence, __ATOMIC_ACQUIRE);
    __atomic_store_n(
        &snapshot_->sequence, sequence + 1U, __ATOMIC_RELEASE);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    snapshot_->wall_time_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    snapshot_->x = position[0];
    snapshot_->y = position[1];
    snapshot_->z = position[2];
    snapshot_->yaw = yaw;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    __atomic_store_n(
        &snapshot_->sequence, sequence + 2U, __ATOMIC_RELEASE);
  }

private:
  PoseStateSnapshot *snapshot_{nullptr};
};

Quaternion normalizedQuaternion(const geometry_msgs::msg::Quaternion &message)
{
  Quaternion quaternion{
      message.x, message.y, message.z, message.w};
  const double length = std::sqrt(
      quaternion[0] * quaternion[0] + quaternion[1] * quaternion[1] +
      quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3]);
  if (!std::isfinite(length) || length <= 1.0e-9)
  {
    return {0.0, 0.0, 0.0, 1.0};
  }
  for (double &component : quaternion)
  {
    component /= length;
  }
  return quaternion;
}

std::array<double, 3> rotateVector(
    const Quaternion &quaternion,
    const std::array<double, 3> &value)
{
  const double x = quaternion[0];
  const double y = quaternion[1];
  const double z = quaternion[2];
  const double w = quaternion[3];
  const std::array<double, 3> cross{
      y * value[2] - z * value[1],
      z * value[0] - x * value[2],
      x * value[1] - y * value[0]};
  const std::array<double, 3> cross_twice{
      y * cross[2] - z * cross[1],
      z * cross[0] - x * cross[2],
      x * cross[1] - y * cross[0]};
  return {
      value[0] + 2.0 * (w * cross[0] + cross_twice[0]),
      value[1] + 2.0 * (w * cross[1] + cross_twice[1]),
      value[2] + 2.0 * (w * cross[2] + cross_twice[2])};
}

std::array<double, 3> inverseRotateVector(
    const Quaternion &quaternion,
    const std::array<double, 3> &value)
{
  const Quaternion inverse{-quaternion[0], -quaternion[1], -quaternion[2], quaternion[3]};
  return rotateVector(inverse, value);
}

Quaternion multiplyQuaternions(
    const Quaternion &left,
    const Quaternion &right)
{
  return {
      left[3] * right[0] + left[0] * right[3] +
          left[1] * right[2] - left[2] * right[1],
      left[3] * right[1] - left[0] * right[2] +
          left[1] * right[3] + left[2] * right[0],
      left[3] * right[2] + left[0] * right[1] -
          left[1] * right[0] + left[2] * right[3],
      left[3] * right[3] - left[0] * right[0] -
          left[1] * right[1] - left[2] * right[2]};
}

class UnixCloudClient
{
public:
  explicit UnixCloudClient(std::string socket_path)
      : socket_path_(std::move(socket_path))
  {
  }

  ~UnixCloudClient()
  {
    disconnect();
  }

  bool request(
      const CloudRequest &request,
      std::vector<float> &world_xyz,
      std::string &error)
  {
    world_xyz.clear();
    if (!ensureConnected(error))
    {
      return false;
    }
    if (!sendAll(&request, sizeof(request)))
    {
      error = "send failed: " + std::string(std::strerror(errno));
      disconnect();
      return false;
    }

    CloudResponseHeader header{};
    if (!receiveAll(&header, sizeof(header)))
    {
      error = "response read failed: " + std::string(std::strerror(errno));
      disconnect();
      return false;
    }
    if (header.magic != kResponseMagic || header.version != kProtocolVersion)
    {
      error = "invalid GPU cloud response header";
      disconnect();
      return false;
    }
    if (header.status != 0)
    {
      error = "GPU cloud renderer rejected request";
      return true;
    }
    if (header.point_count > kMaxPointCount)
    {
      error = "GPU cloud response is too large";
      disconnect();
      return false;
    }

    world_xyz.resize(static_cast<size_t>(header.point_count) * 3U);
    if (!world_xyz.empty() &&
        !receiveAll(world_xyz.data(), world_xyz.size() * sizeof(float)))
    {
      error = "point payload read failed: " + std::string(std::strerror(errno));
      world_xyz.clear();
      disconnect();
      return false;
    }
    return true;
  }

private:
  bool ensureConnected(std::string &error)
  {
    if (socket_fd_ >= 0)
    {
      return true;
    }
    if (socket_path_.size() >= sizeof(sockaddr_un::sun_path))
    {
      error = "GPU cloud socket path is too long";
      return false;
    }

    socket_fd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (socket_fd_ < 0)
    {
      error = "socket() failed: " + std::string(std::strerror(errno));
      return false;
    }

    timeval timeout{};
    timeout.tv_sec = 2;
    timeout.tv_usec = 0;
    setsockopt(socket_fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    setsockopt(socket_fd_, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));

    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    std::memcpy(address.sun_path, socket_path_.c_str(), socket_path_.size() + 1);
    if (connect(socket_fd_, reinterpret_cast<const sockaddr *>(&address), sizeof(address)) != 0)
    {
      error = "connect(" + socket_path_ + ") failed: " + std::string(std::strerror(errno));
      disconnect();
      return false;
    }
    return true;
  }

  bool sendAll(const void *buffer, size_t size)
  {
    const auto *bytes = static_cast<const uint8_t *>(buffer);
    while (size > 0)
    {
      const ssize_t count = send(socket_fd_, bytes, size, MSG_NOSIGNAL);
      if (count < 0 && errno == EINTR)
      {
        continue;
      }
      if (count <= 0)
      {
        return false;
      }
      bytes += count;
      size -= static_cast<size_t>(count);
    }
    return true;
  }

  bool receiveAll(void *buffer, size_t size)
  {
    auto *bytes = static_cast<uint8_t *>(buffer);
    while (size > 0)
    {
      const ssize_t count = recv(socket_fd_, bytes, size, 0);
      if (count < 0 && errno == EINTR)
      {
        continue;
      }
      if (count <= 0)
      {
        return false;
      }
      bytes += count;
      size -= static_cast<size_t>(count);
    }
    return true;
  }

  void disconnect()
  {
    if (socket_fd_ >= 0)
    {
      close(socket_fd_);
      socket_fd_ = -1;
    }
  }

  std::string socket_path_;
  int socket_fd_{-1};
};

struct PoseState
{
  bool valid{false};
  rclcpp::Time stamp{0, 0, RCL_ROS_TIME};
  std::array<double, 3> position{};
  Quaternion orientation{0.0, 0.0, 0.0, 1.0};
  Quaternion body_orientation{0.0, 0.0, 0.0, 1.0};
  std::array<double, 3> body_linear_velocity{};
  double body_angular_velocity_z{0.0};
};

class VirtualScanSensor : public rclcpp::Node
{
public:
  VirtualScanSensor()
      : Node("virtual_scan_sensor"),
        cloud_topic_(declare_parameter<std::string>(
            "cloud_topic", "/LIO/clouds_lidar")),
        vehicle_odom_topic_(declare_parameter<std::string>(
            "vehicle_odom_topic", "/LIO/odom_vehicle")),
        sensor_odom_topic_(declare_parameter<std::string>(
            "sensor_odom_topic", "/LIO/odom_imu")),
        input_pose_topic_(declare_parameter<std::string>(
            "input_pose_topic", "/quad_0/body_pose")),
        world_frame_(declare_parameter<std::string>(
            "world_frame", "world")),
        base_frame_(declare_parameter<std::string>(
            "base_frame", "base")),
        sensor_frame_(declare_parameter<std::string>(
            "sensor_frame", "body")),
        socket_path_(declare_parameter<std::string>(
            "gpu_socket", "/workspace/sim/run/gpu_cloud.sock")),
        pose_state_path_(declare_parameter<std::string>(
            "pose_state_path", "/workspace/sim/run/agent_pose.bin")),
        cloud_client_(socket_path_)
  {
    primary_min_range_m_ = declare_parameter<double>("primary_min_range_m", 0.5);
    secondary_min_range_m_ = declare_parameter<double>("secondary_min_range_m", 0.05);
    max_range_m_ = declare_parameter<double>("max_range_m", 10.0);
    planner_max_range_m_ = declare_parameter<double>("planner_max_range_m", 10.0);
    cloud_min_z_m_ = declare_parameter<double>(
        "cloud_min_z_m", -std::numeric_limits<double>::infinity());
    cloud_max_z_m_ = declare_parameter<double>(
        "cloud_max_z_m", std::numeric_limits<double>::infinity());
    intensity_ = static_cast<float>(declare_parameter<double>("intensity", 128.0));
    const double scan_rate_hz = declare_parameter<double>("scan_rate_hz", 5.0);
    const double odom_rate_hz = declare_parameter<double>("odom_rate_hz", 50.0);

    if (!(scan_rate_hz > 0.0) || !(odom_rate_hz > 0.0))
    {
      throw std::runtime_error("scan and odometry rates must be positive");
    }
    if (!(primary_min_range_m_ >= 0.0) ||
        !(secondary_min_range_m_ >= 0.0) ||
        !(max_range_m_ > primary_min_range_m_) ||
        !(max_range_m_ > secondary_min_range_m_) ||
        !(planner_max_range_m_ > 0.0))
    {
      throw std::runtime_error("invalid point-cloud range parameters");
    }
    if (!(cloud_min_z_m_ < cloud_max_z_m_))
    {
      throw std::runtime_error("cloud_min_z_m must be smaller than cloud_max_z_m");
    }

    pose_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
        input_pose_topic_,
        rclcpp::SensorDataQoS(),
        std::bind(&VirtualScanSensor::onPose, this, std::placeholders::_1));

    const auto odom_qos = rclcpp::QoS(rclcpp::KeepLast(20)).best_effort();
    const auto cloud_qos = rclcpp::QoS(rclcpp::KeepLast(5)).best_effort();
    vehicle_odom_publisher_ = create_publisher<nav_msgs::msg::Odometry>(
        vehicle_odom_topic_, odom_qos);
    sensor_odom_publisher_ = create_publisher<nav_msgs::msg::Odometry>(
        sensor_odom_topic_, odom_qos);
    cloud_publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        cloud_topic_, cloud_qos);
    transform_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    std::string pose_state_error;
    if (!pose_state_writer_.open(pose_state_path_, pose_state_error))
    {
      RCLCPP_WARN(
          get_logger(), "Live pose state is unavailable: %s",
          pose_state_error.c_str());
    }

    odom_timer_ = create_wall_timer(
        std::chrono::duration<double>(1.0 / odom_rate_hz),
        std::bind(&VirtualScanSensor::publishOdometry, this));
    scan_timer_ = create_wall_timer(
        std::chrono::duration<double>(1.0 / scan_rate_hz),
        std::bind(&VirtualScanSensor::publishCloud, this));

    RCLCPP_INFO(
        get_logger(),
        "Virtual LiDAR ready: input=%s output=%s socket=%s pose_state=%s",
        input_pose_topic_.c_str(),
        cloud_topic_.c_str(),
        socket_path_.c_str(),
        pose_state_path_.c_str());
  }

private:
  void onPose(nav_msgs::msg::Odometry::ConstSharedPtr message)
  {
    const Quaternion quaternion = normalizedQuaternion(message->pose.pose.orientation);
    const Quaternion body_orientation =
        multiplyQuaternions(quaternion, kBaseFromBodyQuaternion);
    rclcpp::Time stamp(message->header.stamp, RCL_ROS_TIME);
    if (stamp.nanoseconds() == 0)
    {
      stamp = now();
    }

    const std::array<double, 3> position{
        message->pose.pose.position.x,
        message->pose.pose.position.y,
        message->pose.pose.position.z};
    std::array<double, 3> body_velocity{};
    if (pose_state_.valid)
    {
      const double dt = (stamp - pose_state_.stamp).seconds();
      if (dt > 1.0e-4 && dt < 0.2)
      {
        const std::array<double, 3> world_velocity{
            (position[0] - pose_state_.position[0]) / dt,
            (position[1] - pose_state_.position[1]) / dt,
            (position[2] - pose_state_.position[2]) / dt};
        body_velocity = inverseRotateVector(quaternion, world_velocity);
      }
    }

    pose_state_.valid = true;
    pose_state_.stamp = stamp;
    pose_state_.position = position;
    pose_state_.orientation = quaternion;
    pose_state_.body_orientation = body_orientation;
    pose_state_.body_linear_velocity = body_velocity;
    pose_state_.body_angular_velocity_z = message->twist.twist.angular.z;
    const double yaw = std::atan2(
        2.0 * (quaternion[3] * quaternion[2] +
               quaternion[0] * quaternion[1]),
        1.0 - 2.0 * (quaternion[1] * quaternion[1] +
                     quaternion[2] * quaternion[2]));
    pose_state_writer_.write(position, yaw);
  }

  void publishOdometry()
  {
    if (!pose_state_.valid)
    {
      return;
    }

    nav_msgs::msg::Odometry vehicle;
    vehicle.header.stamp = pose_state_.stamp;
    vehicle.header.frame_id = world_frame_;
    vehicle.child_frame_id = base_frame_;
    vehicle.pose.pose.position.x = pose_state_.position[0];
    vehicle.pose.pose.position.y = pose_state_.position[1];
    vehicle.pose.pose.position.z = pose_state_.position[2];
    vehicle.pose.pose.orientation.x = pose_state_.orientation[0];
    vehicle.pose.pose.orientation.y = pose_state_.orientation[1];
    vehicle.pose.pose.orientation.z = pose_state_.orientation[2];
    vehicle.pose.pose.orientation.w = pose_state_.orientation[3];
    vehicle.twist.twist.linear.x = pose_state_.body_linear_velocity[0];
    vehicle.twist.twist.linear.y = pose_state_.body_linear_velocity[1];
    vehicle.twist.twist.linear.z = pose_state_.body_linear_velocity[2];
    vehicle.twist.twist.angular.z = pose_state_.body_angular_velocity_z;
    vehicle_odom_publisher_->publish(vehicle);

    nav_msgs::msg::Odometry sensor = vehicle;
    sensor.child_frame_id = sensor_frame_;
    sensor.pose.pose.orientation.x = pose_state_.body_orientation[0];
    sensor.pose.pose.orientation.y = pose_state_.body_orientation[1];
    sensor.pose.pose.orientation.z = pose_state_.body_orientation[2];
    sensor.pose.pose.orientation.w = pose_state_.body_orientation[3];
    sensor_odom_publisher_->publish(sensor);

    geometry_msgs::msg::TransformStamped base_to_body;
    base_to_body.header.stamp = pose_state_.stamp;
    base_to_body.header.frame_id = base_frame_;
    base_to_body.child_frame_id = sensor_frame_;
    base_to_body.transform.rotation.x = kBaseFromBodyQuaternion[0];
    base_to_body.transform.rotation.y = kBaseFromBodyQuaternion[1];
    base_to_body.transform.rotation.z = kBaseFromBodyQuaternion[2];
    base_to_body.transform.rotation.w = kBaseFromBodyQuaternion[3];
    transform_broadcaster_->sendTransform(base_to_body);
  }

  void publishCloud()
  {
    if (!pose_state_.valid)
    {
      return;
    }

    CloudRequest request{};
    request.magic = kRequestMagic;
    request.version = kProtocolVersion;
    request.pose_xyzw[0] = static_cast<float>(pose_state_.position[0]);
    request.pose_xyzw[1] = static_cast<float>(pose_state_.position[1]);
    request.pose_xyzw[2] = static_cast<float>(pose_state_.position[2]);
    request.pose_xyzw[3] = static_cast<float>(pose_state_.body_orientation[0]);
    request.pose_xyzw[4] = static_cast<float>(pose_state_.body_orientation[1]);
    request.pose_xyzw[5] = static_cast<float>(pose_state_.body_orientation[2]);
    request.pose_xyzw[6] = static_cast<float>(pose_state_.body_orientation[3]);
    request.primary_min_range_m = static_cast<float>(primary_min_range_m_);
    request.secondary_min_range_m = static_cast<float>(secondary_min_range_m_);
    request.max_range_m = static_cast<float>(max_range_m_);
    request.planner_max_range_m = static_cast<float>(planner_max_range_m_);

    std::vector<float> world_xyz;
    std::string error;
    if (!cloud_client_.request(request, world_xyz, error))
    {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "Waiting for host GPU cloud renderer: %s", error.c_str());
      return;
    }
    if (!error.empty())
    {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "Host GPU cloud renderer error: %s", error.c_str());
      return;
    }

    std::vector<float> body_points;
    body_points.reserve(world_xyz.size());
    for (size_t index = 0; index < world_xyz.size() / 3U; ++index)
    {
      const std::array<double, 3> world_point{
          world_xyz[index * 3U],
          world_xyz[index * 3U + 1U],
          world_xyz[index * 3U + 2U]};
      const std::array<double, 3> relative{
          world_point[0] - pose_state_.position[0],
          world_point[1] - pose_state_.position[1],
          world_point[2] - pose_state_.position[2]};
      const std::array<double, 3> body_point =
          inverseRotateVector(pose_state_.body_orientation, relative);
      if (!std::isfinite(body_point[0]) ||
          !std::isfinite(body_point[1]) ||
          !std::isfinite(body_point[2]) ||
          body_point[2] < cloud_min_z_m_ ||
          body_point[2] > cloud_max_z_m_)
      {
        continue;
      }
      body_points.push_back(static_cast<float>(body_point[0]));
      body_points.push_back(static_cast<float>(body_point[1]));
      body_points.push_back(static_cast<float>(body_point[2]));
      body_points.push_back(intensity_);
    }

    const size_t point_count = body_points.size() / 4U;
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header.stamp = pose_state_.stamp;
    cloud.header.frame_id = sensor_frame_;
    cloud.height = 1;
    cloud.width = static_cast<uint32_t>(point_count);
    cloud.is_bigendian = false;
    cloud.point_step = 16;
    cloud.row_step = cloud.point_step * cloud.width;
    cloud.is_dense = true;
    cloud.fields.resize(4);
    cloud.fields[0] = makeField("x", 0);
    cloud.fields[1] = makeField("y", 4);
    cloud.fields[2] = makeField("z", 8);
    cloud.fields[3] = makeField("intensity", 12);
    cloud.data.resize(point_count * cloud.point_step);
    if (!body_points.empty())
    {
      std::memcpy(cloud.data.data(), body_points.data(), body_points.size() * sizeof(float));
    }
    cloud_publisher_->publish(cloud);
  }

  static sensor_msgs::msg::PointField makeField(const std::string &name, uint32_t offset)
  {
    sensor_msgs::msg::PointField field;
    field.name = name;
    field.offset = offset;
    field.datatype = sensor_msgs::msg::PointField::FLOAT32;
    field.count = 1;
    return field;
  }

  std::string cloud_topic_;
  std::string vehicle_odom_topic_;
  std::string sensor_odom_topic_;
  std::string input_pose_topic_;
  std::string world_frame_;
  std::string base_frame_;
  std::string sensor_frame_;
  std::string socket_path_;
  std::string pose_state_path_;
  double primary_min_range_m_{0.5};
  double secondary_min_range_m_{0.05};
  double max_range_m_{10.0};
  double planner_max_range_m_{10.0};
  double cloud_min_z_m_{-std::numeric_limits<double>::infinity()};
  double cloud_max_z_m_{std::numeric_limits<double>::infinity()};
  float intensity_{128.0F};
  PoseState pose_state_;
  UnixCloudClient cloud_client_;
  PoseStateWriter pose_state_writer_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr pose_subscription_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr vehicle_odom_publisher_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr sensor_odom_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_publisher_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> transform_broadcaster_;
  rclcpp::TimerBase::SharedPtr odom_timer_;
  rclcpp::TimerBase::SharedPtr scan_timer_;
};
}  // namespace

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<VirtualScanSensor>());
  rclcpp::shutdown();
  return 0;
}
