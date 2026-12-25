#pragma once

#include <mutex>
#include <optional>
#include <vector>

#include <OgreVector3.h>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <rviz_common/tool.hpp>

namespace rviz_common
{
class ViewportMouseEvent;
}

namespace Ogre
{
class Ray;
}

namespace scan_planner
{

class ScreenGoalTool : public rviz_common::Tool
{
public:
  void onInitialize() override;
  void activate() override;
  void deactivate() override;
  int processMouseEvent(rviz_common::ViewportMouseEvent & event) override;

private:
  void onOccupancy(const sensor_msgs::msg::PointCloud2::ConstSharedPtr & message);
  void onOdom(const nav_msgs::msg::Odometry::ConstSharedPtr & message);
  bool cameraRay(
    rviz_common::ViewportMouseEvent & event, Ogre::Ray & ray) const;
  bool pickCloudPoint(const Ogre::Ray & ray, Ogre::Vector3 & hit) const;
  bool currentSupportZ(double & support_z) const;

  rclcpp::Node::SharedPtr node_;
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr publisher_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr occupancy_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  mutable std::mutex points_mutex_;
  mutable std::mutex odom_mutex_;
  std::vector<Ogre::Vector3> cropped_points_;
  std::optional<double> body_z_;
  std::optional<double> body_height_;
  std::optional<double> resolution_;
};

}  // namespace scan_planner
