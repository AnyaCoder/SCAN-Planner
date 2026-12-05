#include <plan_manage/scan_replan_fsm.h>

#include <chrono>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace scan_planner
{
void SCANReplanFSM::initLocalCenterline()
{
  if (!node_->declare_parameter<bool>("centerline.enabled", true)) return;
  const double period = node_->declare_parameter<double>("centerline.update_period", 0.2);
  centerline_stale_timeout_ = node_->declare_parameter<double>("centerline.stale_timeout", 0.5);
  centerline_options_.min_length = node_->declare_parameter<double>("centerline.min_length", 0.5);
  if (!std::isfinite(period) || period < 0.05 ||
      !std::isfinite(centerline_stale_timeout_) || centerline_stale_timeout_ <= 0.0 ||
      !std::isfinite(centerline_options_.min_length) || centerline_options_.min_length <= 0.0)
    throw std::invalid_argument("Invalid centerline timing or length parameter");
  centerline_options_.resolution = planner_manager_->grid_map_->getResolution();
  centerline_options_.radius = self_double_cylinder_radius_;
  centerline_options_.offset = self_double_cylinder_offset_;
  const auto qos = rclcpp::QoS(1).reliable();
  local_free_space_pub_ = node_->create_publisher<nav_msgs::msg::OccupancyGrid>(
      "planning/local_free_space", qos);
  centerline_path_pub_ = node_->create_publisher<nav_msgs::msg::Path>(
      "planning/local_centerline", qos);
  centerline_branches_pub_ = node_->create_publisher<visualization_msgs::msg::MarkerArray>(
      "planning/centerline_branches", qos);
  centerline_status_pub_ = node_->create_publisher<std_msgs::msg::String>(
      "planning/centerline_status", qos);
  centerline_timer_ = node_->create_wall_timer(
      std::chrono::milliseconds(static_cast<int>(std::round(period * 1000.0))),
      std::bind(&SCANReplanFSM::updateLocalCenterline, this));
}

void SCANReplanFSM::updateLocalCenterline()
{
  const auto started = std::chrono::steady_clock::now();
  const auto now = node_->now();
  std_msgs::msg::Header header;
  header.stamp = now;
  header.frame_id = self_inflation_frame_id_;
  const auto map = planner_manager_->grid_map_;
  Eigen::Vector3d origin, size;
  map->getRegion(origin, size);
  const double resolution = centerline_options_.resolution;
  nav_msgs::msg::OccupancyGrid grid;
  grid.header = header;
  grid.info.resolution = resolution;
  grid.info.width = static_cast<uint32_t>(std::round(size.x() / resolution));
  grid.info.height = static_cast<uint32_t>(std::round(size.y() / resolution));
  grid.info.origin.position.x = origin.x();
  grid.info.origin.position.y = origin.y();
  grid.info.origin.orientation.w = 1.0;
  grid.data.assign(grid.info.width * grid.info.height, -1);
  const double odom_age = have_odom_ ? (now - last_odom_at_).seconds() : -1.0;
  const double cloud_age = last_cloud_at_.nanoseconds() ? (now - last_cloud_at_).seconds() : -1.0;
  const bool fresh = have_odom_ && odom_pos_.allFinite() && odom_orient_.coeffs().allFinite() &&
      odom_age >= 0.0 && odom_age <= centerline_stale_timeout_ &&
      cloud_age >= 0.0 && cloud_age <= centerline_stale_timeout_;
  std::vector<CenterlineBranch> branches;
  if (fresh)
  {
    grid.info.origin.position.z = odom_pos_.z();
    // Reuse the same body-height band as frontier observation. Unknown columns
    // stay unknown; one observed ray never clears an observed obstacle.
    const int layers = std::max(1, static_cast<int>(std::ceil(0.5 * body_height_ / resolution)));
    for (uint32_t y = 0; y < grid.info.height; ++y)
      for (uint32_t x = 0; x < grid.info.width; ++x)
      {
        bool observed = false, occupied = false;
        for (int layer = -layers; layer <= layers; ++layer)
        {
          const Eigen::Vector3d point(origin.x() + (x + 0.5) * resolution,
              origin.y() + (y + 0.5) * resolution, odom_pos_.z() + layer * resolution);
          if (!map->isInMap(point)) continue;
          occupied |= map->getOccupancy(point) == 1;
          observed |= !map->isUnknown(point);
          if (occupied) break;
        }
        grid.data[y * grid.info.width + x] = occupied ? 100 : observed ? 0 : -1;
      }
    const cv::Mat occupancy(grid.info.height, grid.info.width, CV_8SC1, grid.data.data());
    branches = extractLocalCenterlines(occupancy, origin.head<2>(), odom_pos_.head<2>(),
        getOdomYaw(), centerline_options_, [&](const Eigen::Vector2d &point, double yaw) {
          return map->getInflateOccupancy({point.x(), point.y(), odom_pos_.z()}, yaw) == 0;
        }, previous_centerline_);
  }
  nav_msgs::msg::Path path;
  path.header = header;
  visualization_msgs::msg::MarkerArray markers;
  visualization_msgs::msg::Marker clear;
  clear.header = header;
  clear.action = visualization_msgs::msg::Marker::DELETEALL;
  markers.markers.push_back(clear);
  if (branches.empty()) previous_centerline_.clear();
  else previous_centerline_ = branches.front().points;
  for (size_t branch = 0; branch < branches.size(); ++branch)
  {
    visualization_msgs::msg::Marker marker;
    marker.header = header;
    marker.ns = "local_centerline";
    marker.id = static_cast<int>(branch);
    marker.type = visualization_msgs::msg::Marker::LINE_STRIP;
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    marker.scale.x = branch == 0 ? 0.055 : 0.025;
    marker.color.r = branch == 0 ? 1.0 : 0.0;
    marker.color.g = 1.0;
    marker.color.b = branch == 0 ? 0.0 : 1.0;
    marker.color.a = 1.0;
    marker.lifetime = rclcpp::Duration::from_seconds(centerline_stale_timeout_);
    const auto &points = branches[branch].points;
    for (size_t i = 0; i < points.size(); ++i)
    {
      geometry_msgs::msg::Point point;
      point.x = points[i].x();
      point.y = points[i].y();
      point.z = odom_pos_.z();
      marker.points.push_back(point);
      if (branch != 0) continue;
      geometry_msgs::msg::PoseStamped pose;
      pose.header = header;
      pose.pose.position = point;
      const double yaw = centerlineHeading(points, i, getOdomYaw());
      pose.pose.orientation.z = std::sin(yaw / 2.0);
      pose.pose.orientation.w = std::cos(yaw / 2.0);
      path.poses.push_back(pose);
    }
    markers.markers.push_back(std::move(marker));
  }
  local_free_space_pub_->publish(grid);
  centerline_path_pub_->publish(path);
  centerline_branches_pub_->publish(markers);
  const double elapsed = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - started).count();
  std::ostringstream json;
  json << "{\"ready\":" << (branches.empty() ? "false" : "true")
       << ",\"reason\":\"" << (!fresh ? "stale_or_missing_sensors" :
           branches.empty() ? "no_connected_centerline" : "ok")
       << "\",\"branches\":" << branches.size() << ",\"resolution\":" << resolution
       << ",\"width\":" << grid.info.width << ",\"height\":" << grid.info.height
       << ",\"processing_ms\":" << elapsed << ",\"odom_age\":" << odom_age
       << ",\"cloud_age\":" << cloud_age << '}';
  std_msgs::msg::String status;
  status.data = json.str();
  centerline_status_pub_->publish(status);
}
}  // namespace scan_planner
