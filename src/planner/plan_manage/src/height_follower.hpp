#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

namespace scan_planner
{
// ROS-independent target lifetime and rate limiting for the kinematic base.
class HeightFollower
{
 public:
  void update(double target_z, double received_at_s)
  {
    if (!std::isfinite(target_z) || !std::isfinite(received_at_s))
      return;
    target_z_ = target_z;
    received_at_s_ = received_at_s;
    has_target_ = true;
  }

  std::optional<double> correction(
      double current_z, double now_s, double dt,
      double max_speed_mps, double timeout_s) const
  {
    if (!has_target_ || !std::isfinite(current_z) ||
        !std::isfinite(now_s) || !std::isfinite(dt) ||
        !std::isfinite(max_speed_mps) || max_speed_mps <= 0.0 ||
        !std::isfinite(timeout_s) || timeout_s <= 0.0 || dt <= 0.0)
      return std::nullopt;
    const double age_s = now_s - received_at_s_;
    if (age_s < 0.0 || age_s > timeout_s)
      return std::nullopt;
    const double limit = max_speed_mps * dt;
    return std::clamp(target_z_ - current_z, -limit, limit);
  }

 private:
  double target_z_{0.0};
  double received_at_s_{0.0};
  bool has_target_{false};
};

inline double verticalVelocity(
    double previous_z, double current_z, double dt)
{
  if (!std::isfinite(previous_z) || !std::isfinite(current_z) ||
      !std::isfinite(dt) || dt <= 0.0)
    return 0.0;
  return (current_z - previous_z) / dt;
}
}  // namespace scan_planner
