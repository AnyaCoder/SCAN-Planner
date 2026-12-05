#pragma once

#include <algorithm>
#include <Eigen/Core>

namespace scan_planner
{
constexpr double kCautiousVelocity = 0.4;
constexpr double kCautiousAcceleration = 0.3;

inline Eigen::Vector2d limitTranslation(
    Eigen::Vector2d requested, const Eigen::Vector2d &previous,
    double max_velocity, double max_acceleration, double dt)
{
  if (requested.norm() > max_velocity)
    requested *= max_velocity / requested.norm();
  const Eigen::Vector2d delta = requested - previous;
  const double max_delta = max_acceleration * std::clamp(dt, 0.0, 0.1);
  if (delta.norm() > max_delta)
    requested = previous + delta * (max_delta / delta.norm());
  return requested;
}
}  // namespace scan_planner
