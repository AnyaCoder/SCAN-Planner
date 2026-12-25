#pragma once

#include <algorithm>
#include <cmath>

namespace scan_planner
{
inline bool terrainStepFitsTravel(
    double previous_support_z, double support_z,
    double horizontal_distance, double resolution,
    double max_step, double tolerance)
{
  if (!std::isfinite(previous_support_z) ||
      !std::isfinite(support_z) ||
      !std::isfinite(horizontal_distance) ||
      !std::isfinite(resolution) ||
      !std::isfinite(max_step) || !std::isfinite(tolerance) ||
      horizontal_distance < 0.0 || resolution <= 0.0 ||
      max_step < 0.0 || tolerance < 0.0)
    return false;
  const double allowed_cells =
      std::max(1.0, horizontal_distance / resolution);
  const double allowed_change =
      (max_step + tolerance) * allowed_cells;
  return std::abs(support_z - previous_support_z) <=
         allowed_change + 1e-9;
}
}  // namespace scan_planner
