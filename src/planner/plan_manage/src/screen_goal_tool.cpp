#include "plan_manage/screen_goal_tool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>

#include <QIcon>

#include <OgreAxisAlignedBox.h>
#include <OgreCamera.h>
#include <OgrePlane.h>
#include <OgreRay.h>
#include <OgreViewport.h>

#include <pluginlib/class_list_macros.hpp>

#include <rviz_common/display_context.hpp>
#include <rviz_common/load_resource.hpp>
#include <rviz_common/msg_conversions.hpp>
#include <rviz_common/render_panel.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction.hpp>
#include <rviz_common/viewport_mouse_event.hpp>

#include <rviz_rendering/render_window.hpp>

#include <sensor_msgs/point_cloud2_iterator.hpp>

namespace scan_planner
{

void ScreenGoalTool::onInitialize()
{
  setName("2.5D Goal Pose");
  setDescription(
      "Pick the cropped occupancy cloud, or project empty areas onto the "
      "current support surface.");
  shortcut_key_ = 'g';
  setIcon(QIcon(rviz_common::loadPixmap(
      "package://rviz_default_plugins/icons/classes/SetGoal.png")));

  node_ = context_->getRosNodeAbstraction().lock()->get_raw_node();
  const auto load_optional_parameter =
      [this](const std::string & name) -> std::optional<double> {
        if (!node_->has_parameter(name))
        {
          const auto value = node_->declare_parameter(name);
          if (value.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE)
            return value.get<double>();
          return std::nullopt;
        }
        const auto parameter = node_->get_parameter(name);
        if (parameter.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE)
          return parameter.as_double();
        return std::nullopt;
      };
  body_height_ = load_optional_parameter("grid_map.body_height");
  resolution_ = load_optional_parameter("grid_map.resolution");

  publisher_ =
      node_->create_publisher<geometry_msgs::msg::PointStamped>(
          "clicked_point", rclcpp::QoS(10));
  occupancy_sub_ =
      node_->create_subscription<sensor_msgs::msg::PointCloud2>(
          "grid_map/occupancy", rclcpp::SensorDataQoS(),
          [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr message) {
            onOccupancy(message);
          });
  odom_sub_ =
      node_->create_subscription<nav_msgs::msg::Odometry>(
          "/LIO/odom_vehicle", rclcpp::SensorDataQoS(),
          [this](nav_msgs::msg::Odometry::ConstSharedPtr message) {
            onOdom(message);
          });
}

void ScreenGoalTool::activate()
{
  setStatus(
      "Left-click the occupancy surface or an empty area to set a goal.");
}

void ScreenGoalTool::deactivate() {}

void ScreenGoalTool::onOccupancy(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr & message)
{
  std::vector<Ogre::Vector3> points;
  points.reserve(message->width * message->height);
  sensor_msgs::PointCloud2ConstIterator<float> x(*message, "x");
  sensor_msgs::PointCloud2ConstIterator<float> y(*message, "y");
  sensor_msgs::PointCloud2ConstIterator<float> z(*message, "z");
  for (; x != x.end(); ++x, ++y, ++z)
  {
    if (std::isfinite(*x) && std::isfinite(*y) && std::isfinite(*z))
      points.emplace_back(*x, *y, *z);
  }

  std::lock_guard<std::mutex> lock(points_mutex_);
  cropped_points_.swap(points);
}

void ScreenGoalTool::onOdom(
    const nav_msgs::msg::Odometry::ConstSharedPtr & message)
{
  if (!message || !std::isfinite(message->pose.pose.position.z))
    return;

  std::lock_guard<std::mutex> lock(odom_mutex_);
  body_z_ = message->pose.pose.position.z;
}

bool ScreenGoalTool::currentSupportZ(double & support_z) const
{
  std::lock_guard<std::mutex> lock(odom_mutex_);
  if (!body_z_ || !body_height_ ||
      !std::isfinite(*body_z_) || !std::isfinite(*body_height_))
    return false;
  support_z = *body_z_ - *body_height_;
  return true;
}

bool ScreenGoalTool::cameraRay(
    rviz_common::ViewportMouseEvent & event, Ogre::Ray & ray) const
{
  Ogre::Viewport * viewport =
      rviz_rendering::RenderWindowOgreAdapter::getOgreViewport(
          event.panel->getRenderWindow());
  if (!viewport || !viewport->getCamera())
    return false;

  const double width = std::max(1, viewport->getActualWidth());
  const double height = std::max(1, viewport->getActualHeight());
  ray = viewport->getCamera()->getCameraToViewportRay(
      static_cast<float>(event.x / width),
      static_cast<float>(event.y / height));
  return true;
}

bool ScreenGoalTool::pickCloudPoint(
    const Ogre::Ray & ray, Ogre::Vector3 & hit) const
{
  if (!resolution_ || !std::isfinite(*resolution_) || *resolution_ <= 0.0)
    return false;

  const float half_width = static_cast<float>(0.5 * *resolution_);
  const Ogre::Vector3 half_extent(half_width, half_width, half_width);
  Ogre::Real best_distance = std::numeric_limits<Ogre::Real>::infinity();
  bool found = false;

  std::lock_guard<std::mutex> lock(points_mutex_);
  for (const auto & point : cropped_points_)
  {
    const Ogre::AxisAlignedBox voxel(
        point - half_extent, point + half_extent);
    const auto voxel_hit = ray.intersects(voxel);
    if (voxel_hit.first && voxel_hit.second > 0.0f &&
        (!found || voxel_hit.second < best_distance))
    {
      best_distance = voxel_hit.second;
      found = true;
    }
  }
  if (found)
    hit = ray.getPoint(best_distance);
  return found;
}

int ScreenGoalTool::processMouseEvent(
    rviz_common::ViewportMouseEvent & event)
{
  if (!event.leftUp())
    return 0;

  Ogre::Ray ray;
  if (!cameraRay(event, ray))
  {
    setStatus("Unable to create a camera ray under the cursor.");
    return Finished;
  }

  Ogre::Vector3 goal;
  bool surface_hit = pickCloudPoint(ray, goal);
  if (!surface_hit)
  {
    double support_z = 0.0;
    if (!currentSupportZ(support_z))
    {
      setStatus("Current support height is unavailable; goal not sent.");
      return Finished;
    }

    const Ogre::Plane support_plane(Ogre::Vector3::UNIT_Z, support_z);
    const auto plane_hit = ray.intersects(support_plane);
    if (!plane_hit.first || plane_hit.second <= 0.0)
    {
      setStatus("No support-plane intersection under the cursor.");
      return Finished;
    }
    goal = ray.getPoint(plane_hit.second);
    goal.z = static_cast<float>(support_z);
  }

  geometry_msgs::msg::PointStamped message;
  message.header.frame_id = context_->getFixedFrame().toStdString();
  message.header.stamp = node_->now();
  message.point = rviz_common::pointOgreToMsg(goal);
  publisher_->publish(message);

  std::ostringstream status;
  status.precision(3);
  status << (surface_hit ? "2.5D goal [" : "Support-plane goal [")
         << goal.x << ", " << goal.y << ", " << goal.z << "]";
  setStatus(status.str().c_str());
  return Finished | Render;
}

}  // namespace scan_planner

PLUGINLIB_EXPORT_CLASS(scan_planner::ScreenGoalTool, rviz_common::Tool)
