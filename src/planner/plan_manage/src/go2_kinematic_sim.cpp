#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64.hpp>
#include <tf2/LinearMath/Quaternion.h>
#if __has_include(<tf2_geometry_msgs/tf2_geometry_msgs.hpp>)
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#else
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#endif
#include <tf2_ros/transform_broadcaster.h>
#include "go2_collision.hpp"
#include "height_follower.hpp"

namespace scan_planner
{
class Go2KinematicSim : public rclcpp::Node
{
public:
  Go2KinematicSim() : Node("go2_kinematic_sim")
  {
    x_ = declare_parameter<double>("init_x", 0.0);
    y_ = declare_parameter<double>("init_y", 0.0);
    z_ = declare_parameter<double>("init_z", 0.3);
    yaw_ = declare_parameter<double>("init_yaw", 0.0);
    max_vx_ = declare_parameter<double>("max_vx", 0.75);
    max_vy_ = declare_parameter<double>("max_vy", 0.35);
    max_vyaw_ = std::min(declare_parameter<double>("max_vyaw", 1.0), kMaxVYawLimit);
    max_vertical_speed_ =
        declare_parameter<double>("max_vertical_speed", max_vertical_speed_);
    if (!std::isfinite(max_vertical_speed_) || max_vertical_speed_ <= 0.0)
      throw std::invalid_argument("max_vertical_speed must be positive");
    desired_base_height_timeout_ =
        declare_parameter<double>(
            "desired_base_height_timeout", desired_base_height_timeout_);
    if (!std::isfinite(desired_base_height_timeout_) ||
        desired_base_height_timeout_ <= 0.0)
      throw std::invalid_argument("desired_base_height_timeout must be positive");
    cmd_timeout_ = declare_parameter<double>("cmd_timeout", 0.3);
    const double sim_rate = declare_parameter<double>("sim_rate", 100.0);
    publish_tf_ = declare_parameter<bool>("publish_tf", false);
    frame_id_ = declare_parameter<std::string>("frame_id", "world");
    child_frame_id_ = declare_parameter<std::string>("child_frame_id", "base");
    collision_step_height_ = declare_parameter<double>(
        "collision_step_height", collision_step_height_);
    if (!std::isfinite(collision_step_height_) ||
        collision_step_height_ < 0.0)
      throw std::invalid_argument("collision_step_height must be non-negative");
    collision_escape_distance_ = declare_parameter<double>(
        "collision_escape_distance", collision_escape_distance_);
    if (!std::isfinite(collision_escape_distance_) ||
        collision_escape_distance_ <= 0.0)
      throw std::invalid_argument(
          "collision_escape_distance must be positive");
    collision_escape_margin_ = declare_parameter<double>(
        "collision_escape_margin", collision_escape_margin_);
    if (!std::isfinite(collision_escape_margin_) ||
        collision_escape_margin_ < 0.0)
      throw std::invalid_argument(
          "collision_escape_margin must be non-negative");
    const auto path = declare_parameter<std::string>("collision_scene", "");
    if (!path.empty())
    {
      collision_ = std::make_unique<Go2Collision>(
          z_, declare_parameter<double>("collision_radius", 0.215),
          declare_parameter<double>("collision_offset", 0.20),
          declare_parameter<double>("collision_down", 0.4),
          declare_parameter<double>("collision_up", 0.1),
          declare_parameter<double>("collision_shift", -0.035),
          declare_parameter<double>("collision_height", 0.4),
          collision_step_height_);
      collision_->load(path, declare_parameter<std::vector<double>>(
          "collision_transform", std::vector<double>{}));
      if (collision_->collides(x_, y_, yaw_))
        RCLCPP_WARN(get_logger(),
                    "Go2 start pose intersects the collision scene; recovery motion is enabled");
      RCLCPP_INFO(get_logger(), "Go2 collision scene loaded: %s", path.c_str());
    }

    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("body_pose", 100);
    cmd_sub_ = create_subscription<geometry_msgs::msg::Twist>(
        "cmd_vel", 20, std::bind(&Go2KinematicSim::cmdCallback, this, std::placeholders::_1));
    desired_base_height_sub_ = create_subscription<std_msgs::msg::Float64>(
        "planning/desired_base_height", 10,
        std::bind(&Go2KinematicSim::desiredBaseHeightCallback, this,
                  std::placeholders::_1));
    last_cmd_time_ = now();
    last_sim_time_ = now();
    timer_ = create_wall_timer(
        std::chrono::duration<double>(1.0 / std::max(1.0, sim_rate)),
        std::bind(&Go2KinematicSim::simCallback, this));
    RCLCPP_INFO(get_logger(), "Go2 kinematic simulator ready");
  }

private:
  static constexpr double kMaxVYawLimit = 1.0;

  static double normalizeAngle(double angle)
  {
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
  }

  void cmdCallback(const geometry_msgs::msg::Twist::ConstSharedPtr msg)
  {
    vx_cmd_ = std::clamp(msg->linear.x, -max_vx_, max_vx_);
    vy_cmd_ = std::clamp(msg->linear.y, -max_vy_, max_vy_);
    vyaw_cmd_ = std::clamp(msg->angular.z, -max_vyaw_, max_vyaw_);
    last_cmd_time_ = now();
  }

  void desiredBaseHeightCallback(
      const std_msgs::msg::Float64::ConstSharedPtr msg)
  {
    desired_base_height_.update(
        msg->data, monotonicSeconds());
  }

  static double monotonicSeconds()
  {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  void publishOdom(
      const rclcpp::Time &stamp, double vx_world, double vy_world,
      double vz_world, double yaw_rate)
  {
    tf2::Quaternion quaternion;
    quaternion.setRPY(0.0, 0.0, yaw_);
    const auto orientation = tf2::toMsg(quaternion);
    nav_msgs::msg::Odometry odom;
    odom.header.stamp = stamp;
    odom.header.frame_id = frame_id_;
    odom.child_frame_id = child_frame_id_;
    odom.pose.pose.position.x = x_;
    odom.pose.pose.position.y = y_;
    odom.pose.pose.position.z = z_;
    odom.pose.pose.orientation = orientation;
    odom.twist.twist.linear.x = vx_world;
    odom.twist.twist.linear.y = vy_world;
    odom.twist.twist.linear.z = vz_world;
    odom.twist.twist.angular.z = yaw_rate;
    odom_pub_->publish(odom);

    if (publish_tf_)
    {
      geometry_msgs::msg::TransformStamped transform;
      transform.header = odom.header;
      transform.child_frame_id = child_frame_id_;
      transform.transform.translation.x = x_;
      transform.transform.translation.y = y_;
      transform.transform.translation.z = z_;
      transform.transform.rotation = orientation;
      tf_broadcaster_->sendTransform(transform);
    }
  }

  void simCallback()
  {
    const auto current_time = now();
    double dt = (current_time - last_sim_time_).seconds();
    last_sim_time_ = current_time;
    if (dt < 0.0 || dt > 0.2) dt = 0.0;
    const double previous_z = z_;
    const auto correction = desired_base_height_.correction(
        z_, monotonicSeconds(), dt, max_vertical_speed_,
        desired_base_height_timeout_);
    double vx = vx_cmd_, vy = vy_cmd_, wz = vyaw_cmd_;
    if ((current_time - last_cmd_time_).seconds() > cmd_timeout_)
      vx = vy = wz = 0.0;
    const double c = std::cos(yaw_);
    const double s = std::sin(yaw_);
    double vx_world = c * vx - s * vy;
    double vy_world = s * vx + c * vy;
    const bool has_translation =
        std::hypot(vx_world, vy_world) > 1e-9;
    const bool has_command =
        has_translation || std::abs(wz) > 1e-9;
    const double requested_direction_x = vx_world;
    const double requested_direction_y = vy_world;
    const auto snap_to_step = [&]() {
      double landing_x = 0.0;
      double landing_y = 0.0;
      double landing_z = 0.0;
      if (!has_translation ||
          !collision_->stepUpLanding(
              x_, y_, yaw_,
              requested_direction_x, requested_direction_y,
              landing_x, landing_y, landing_z))
        return false;
      x_ = landing_x;
      y_ = landing_y;
      z_ = landing_z;
      collision_->setBaseZ(z_);
      RCLCPP_INFO_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "Go2 snapped onto next step at z=%.3f", z_);
      publishOdom(current_time, 0.0, 0.0, 0.0, 0.0);
      return true;
    };
    if (collision_ && has_translation &&
        collision_->collides(x_, y_, yaw_) &&
        snap_to_step())
      return;
    if (correction && std::abs(*correction) > 1e-9)
    {
      if (!collision_ ||
          !collision_->blockedVertical(x_, y_, yaw_, *correction))
      {
        z_ += *correction;
        if (collision_)
          collision_->setBaseZ(z_);
      }
      else
      {
        const double target_z = z_ + *correction;
        double escape_x = 0.0, escape_y = 0.0;
        if (collision_->escapeWithoutReverseAtBaseZ(
                x_, y_, yaw_, target_z,
                collision_escape_distance_,
                collision_escape_margin_,
                escape_x, escape_y) &&
            !collision_->blockedVertical(
                escape_x, escape_y, yaw_, *correction))
        {
          const double rebound =
              std::hypot(escape_x - x_, escape_y - y_);
          x_ = escape_x;
          y_ = escape_y;
          z_ = target_z;
          collision_->setBaseZ(z_);
          RCLCPP_WARN_THROTTLE(
              get_logger(), *get_clock(), 1000,
              "Go2 vertical motion bounced clear by %.3f m", rebound);
        }
        else
        {
          RCLCPP_WARN_THROTTLE(
              get_logger(), *get_clock(), 1000,
              "Go2 vertical motion blocked by scene");
        }
      }
    }
    if (collision_ && has_command && dt > 0.0)
    {
      const auto motion = collision_->resolveMotion(
          x_, y_, yaw_, vx_world * dt, vy_world * dt, wz * dt);
      vx_world = motion.dx / dt;
      vy_world = motion.dy / dt;
      wz = motion.angle / dt;
      if (motion.mode == Go2Collision::Motion::Mode::kRotationOnly)
      {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 1000,
            "Go2 translation blocked; rotating in place");
      }
      else if (motion.mode == Go2Collision::Motion::Mode::kTranslationOnly)
      {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 1000,
            "Go2 rotation blocked; translating only");
      }
      else if (motion.mode == Go2Collision::Motion::Mode::kStopped)
      {
        if (snap_to_step())
          return;
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 1000,
            "Go2 motion blocked by scene");
      }
      if (motion.lift > 0.0)
      {
        z_ += motion.lift;
        collision_->setBaseZ(z_);
      }
    }
    x_ += vx_world * dt;
    y_ += vy_world * dt;
    yaw_ = normalizeAngle(yaw_ + wz * dt);
    const double vz_world = verticalVelocity(previous_z, z_, dt);
    publishOdom(current_time, vx_world, vy_world, vz_world, wz);
  }

  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr desired_base_height_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  double x_{0.0}, y_{0.0}, z_{0.3}, yaw_{0.0};
  double vx_cmd_{0.0}, vy_cmd_{0.0}, vyaw_cmd_{0.0};
  std::unique_ptr<Go2Collision> collision_;
  HeightFollower desired_base_height_;
  double max_vx_{0.75}, max_vy_{0.35}, max_vyaw_{1.0};
  double max_vertical_speed_{1.5}, cmd_timeout_{0.3};
  double desired_base_height_timeout_{0.25};
  double collision_step_height_{0.0};
  double collision_escape_distance_{0.10};
  double collision_escape_margin_{0.0};
  bool publish_tf_{false};
  std::string frame_id_, child_frame_id_;
  rclcpp::Time last_cmd_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_sim_time_{0, 0, RCL_ROS_TIME};
};
}  // namespace scan_planner

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<scan_planner::Go2KinematicSim>());
  rclcpp::shutdown();
  return 0;
}
