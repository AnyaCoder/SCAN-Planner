#pragma once

#include <Eigen/Core>
#include <functional>
#include <opencv2/core.hpp>
#include <vector>

namespace scan_planner
{
struct CenterlineOptions
{
  double resolution{0.05};
  double radius{0.18};
  double offset{0.18};
  double min_length{0.5};
  size_t max_branches{8};
};

struct CenterlineBranch
{
  std::vector<Eigen::Vector2d> points;
  double length{0.0};
  // Distance to the observed free-space boundary, before footprint inflation.
  double clearance{0.0};
  double score{0.0};
};

// Heading for the segment ending at point index; a 30 cm horizon suppresses
// orientation jumps caused by individual grid cells.
double centerlineHeading(const std::vector<Eigen::Vector2d> &points, size_t index, double initial_yaw);

// The first branch is preferred. Coordinates and previous_path share the map frame.
// Occupancy is CV_8SC1: -1 unknown, 0 observed free, 100 occupied; row 0 is min y.
// This function has no ROS dependency and never changes the input grid.
std::vector<CenterlineBranch> extractLocalCenterlines(
    const cv::Mat &occupancy, const Eigen::Vector2d &origin,
    const Eigen::Vector2d &robot, double yaw, const CenterlineOptions &options,
    const std::function<bool(const Eigen::Vector2d &, double)> &footprint_free,
    const std::vector<Eigen::Vector2d> &previous_path = {});
}  // namespace scan_planner
