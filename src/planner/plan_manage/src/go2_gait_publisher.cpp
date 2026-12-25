#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

namespace scan_planner
{
class Go2GaitPublisher : public rclcpp::Node
{
public:
  Go2GaitPublisher() : Node("go2_gait_publisher")
  {
    rate_ = declare_parameter<double>("rate", rate_);
    gait_frequency_ = declare_parameter<double>("gait_frequency", 2.2);
    min_walk_speed_ = declare_parameter<double>("min_walk_speed", 0.05);
    max_walk_speed_ = declare_parameter<double>("max_walk_speed", 1.0);
    always_trot_ = declare_parameter<bool>("always_trot", false);
    stride_m_ = declare_parameter<double>("stride_m", stride_m_);
    lift_m_ = declare_parameter<double>("lift_m", lift_m_);
    stand_height_ = declare_parameter<double>(
        "stand_height", stand_height_);
    if (!std::isfinite(rate_) || rate_ <= 0.0 ||
        !std::isfinite(gait_frequency_) || gait_frequency_ <= 0.0 ||
        !std::isfinite(stride_m_) || stride_m_ < 0.0 ||
        !std::isfinite(lift_m_) || lift_m_ < 0.0 ||
        !std::isfinite(stand_height_) ||
        stand_height_ <= kFootRadiusM)
    {
      throw std::invalid_argument("Invalid Go2 gait parameters");
    }

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "body_pose", rclcpp::SensorDataQoS(),
        std::bind(&Go2GaitPublisher::odomCallback, this, std::placeholders::_1));
    joint_pub_ = create_publisher<sensor_msgs::msg::JointState>("joint_states", 10);
    timer_ = create_wall_timer(
        std::chrono::duration<double>(1.0 / rate_),
        std::bind(&Go2GaitPublisher::timerCallback, this));

    joint_msg_.name = {
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"};
    joint_msg_.position.resize(joint_msg_.name.size(), 0.0);
    joint_msg_.velocity.resize(joint_msg_.name.size(), 0.0);
  }

private:
  static constexpr double kPi = 3.14159265358979323846;
  // Must match the Go2 URDF: trunk -> thigh and thigh -> foot.
  static constexpr double kHipOffsetX = 0.1934;
  static constexpr double kLinkLengthM = 0.213;
  static constexpr double kFootRadiusM = 0.01;

  void odomCallback(const nav_msgs::msg::Odometry::ConstSharedPtr odom)
  {
    const double vx = odom->twist.twist.linear.x;
    const double vy = odom->twist.twist.linear.y;
    const double twist_speed = std::hypot(vx, vy);
    rclcpp::Time stamp(odom->header.stamp);
    if (stamp.nanoseconds() == 0) stamp = now();
    const double x = odom->pose.pose.position.x;
    const double y = odom->pose.pose.position.y;
    double pose_speed = 0.0;
    if (has_prev_pose_)
    {
      const double dt = (stamp - last_odom_time_).seconds();
      if (dt > 1e-4) pose_speed = std::hypot(x - last_odom_x_, y - last_odom_y_) / dt;
    }
    horizontal_speed_ = twist_speed > min_walk_speed_ ? twist_speed : pose_speed;
    last_odom_x_ = x;
    last_odom_y_ = y;
    last_odom_time_ = stamp;
    has_prev_pose_ = true;
    has_odom_ = true;
  }

  void timerCallback()
  {
    const auto stamp = now();
    if (!has_odom_)
    {
      publishStance(stamp);
      return;
    }
    const double ratio = always_trot_ ? 0.45 : std::clamp(
        (horizontal_speed_ - min_walk_speed_) / std::max(1e-3, max_walk_speed_ - min_walk_speed_),
        0.0, 1.0);
    if (ratio <= 1e-3)
    {
      publishStance(stamp);
      return;
    }
    const double phase = 2.0 * kPi * gait_frequency_ * stamp.seconds();
    fillLeg(0, phase, ratio, false);
    fillLeg(3, phase + kPi, ratio, false);
    fillLeg(6, phase + kPi, ratio, true);
    fillLeg(9, phase, ratio, true);
    publish(stamp);
  }

  void publishStance(const rclcpp::Time &stamp)
  {
    fillLeg(0, 0.0, 0.0, false);
    fillLeg(3, 0.0, 0.0, false);
    fillLeg(6, 0.0, 0.0, true);
    fillLeg(9, 0.0, 0.0, true);
    publish(stamp, true);
  }

  void fillLeg(size_t offset, double phase, double ratio, bool rear)
  {
    const double sine = std::sin(phase);
    const double contact_z = -(stand_height_ - kFootRadiusM);
    const double foot_x =
        (rear ? -kHipOffsetX : kHipOffsetX)
        - stride_m_ * ratio * std::cos(phase);
    const double foot_z =
        contact_z + lift_m_ * ratio * std::max(0.0, sine);

    const double x = foot_x - (rear ? -kHipOffsetX : kHipOffsetX);
    const double down = -foot_z;
    const double distance = std::hypot(x, down);
    const double reach = std::clamp(
        distance, 0.02, 2.0 * kLinkLengthM - 1e-6);
    const double scale = reach / std::max(distance, 1e-9);
    const double solved_x = x * scale;
    const double solved_down = down * scale;
    const double cosine =
        (reach * reach - 2.0 * kLinkLengthM * kLinkLengthM)
        / (2.0 * kLinkLengthM * kLinkLengthM);
    const double calf = -std::acos(std::clamp(cosine, -1.0, 1.0));
    const double thigh =
        std::atan2(-solved_x, solved_down) - 0.5 * calf;

    // Hip roll is fixed at zero so all four foot centers remain in their
    // planted support columns; the vertical clearance is enforced by IK.
    joint_msg_.position[offset] = 0.0;
    joint_msg_.position[offset + 1] =
        std::clamp(thigh, -1.2, 3.0);
    joint_msg_.position[offset + 2] =
        std::clamp(calf, -2.6, -0.30);
  }

  void publish(const rclcpp::Time &stamp, bool zero_velocity = false)
  {
    if (zero_velocity)
    {
      std::fill(
          joint_msg_.velocity.begin(), joint_msg_.velocity.end(), 0.0);
    }
    else
    {
      const double dt = (stamp - previous_stamp_).seconds();
      const bool valid = has_previous_ && dt > 1e-4 && dt < 0.2;
      for (size_t i = 0; i < joint_msg_.position.size(); ++i)
      {
        joint_msg_.velocity[i] = valid ?
            (joint_msg_.position[i] - previous_positions_[i]) / dt : 0.0;
      }
    }
    joint_msg_.header.stamp = stamp;
    joint_pub_->publish(joint_msg_);
    previous_positions_ = joint_msg_.position;
    previous_stamp_ = stamp;
    has_previous_ = true;
  }

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
  sensor_msgs::msg::JointState joint_msg_;
  rclcpp::Time last_odom_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time previous_stamp_{0, 0, RCL_ROS_TIME};
  std::vector<double> previous_positions_;
  double horizontal_speed_{0.0}, last_odom_x_{0.0}, last_odom_y_{0.0};
  double gait_frequency_{2.2}, min_walk_speed_{0.05}, max_walk_speed_{1.0};
  double rate_{60.0};
  double stride_m_{0.05};
  double lift_m_{0.06};
  double stand_height_{0.40};
  bool always_trot_{false}, has_odom_{false}, has_prev_pose_{false};
  bool has_previous_{false};
};
}  // namespace scan_planner

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<scan_planner::Go2GaitPublisher>());
  rclcpp::shutdown();
  return 0;
}
