#include <plan_env/raycast.h>

#include <cmath>
#include <limits>

namespace
{
int signum(int value)
{
  return value == 0 ? 0 : value < 0 ? -1 : 1;
}

double positiveModulo(double value, double modulus)
{
  return std::fmod(std::fmod(value, modulus) + modulus, modulus);
}

double nextBoundary(double coordinate, double direction)
{
  if (direction == 0.0)
    return std::numeric_limits<double>::infinity();
  if (direction < 0.0)
    return nextBoundary(-coordinate, -direction);
  const double fractional = positiveModulo(coordinate, 1.0);
  return (1.0 - fractional) / direction;
}

double deltaFor(int step, double direction)
{
  return direction == 0.0 ? 0.0 : step / direction;
}
}  // namespace

bool RayCaster::setInput(
    const Eigen::Vector3d& start, const Eigen::Vector3d& end)
{
  x_ = static_cast<int>(std::floor(start.x()));
  y_ = static_cast<int>(std::floor(start.y()));
  z_ = static_cast<int>(std::floor(start.z()));
  end_x_ = static_cast<int>(std::floor(end.x()));
  end_y_ = static_cast<int>(std::floor(end.y()));
  end_z_ = static_cast<int>(std::floor(end.z()));

  const double dx = end_x_ - x_;
  const double dy = end_y_ - y_;
  const double dz = end_z_ - z_;
  step_x_ = signum(static_cast<int>(dx));
  step_y_ = signum(static_cast<int>(dy));
  step_z_ = signum(static_cast<int>(dz));
  t_max_x_ = nextBoundary(start.x(), dx);
  t_max_y_ = nextBoundary(start.y(), dy);
  t_max_z_ = nextBoundary(start.z(), dz);
  t_delta_x_ = deltaFor(step_x_, dx);
  t_delta_y_ = deltaFor(step_y_, dy);
  t_delta_z_ = deltaFor(step_z_, dz);
  return step_x_ != 0 || step_y_ != 0 || step_z_ != 0;
}

bool RayCaster::step(Eigen::Vector3d& ray_point)
{
  ray_point = Eigen::Vector3d(x_, y_, z_);
  if (x_ == end_x_ && y_ == end_y_ && z_ == end_z_)
    return false;

  if (t_max_x_ < t_max_y_)
  {
    if (t_max_x_ < t_max_z_)
    {
      x_ += step_x_;
      t_max_x_ += t_delta_x_;
    }
    else
    {
      z_ += step_z_;
      t_max_z_ += t_delta_z_;
    }
  }
  else if (t_max_y_ < t_max_z_)
  {
    y_ += step_y_;
    t_max_y_ += t_delta_y_;
  }
  else
  {
    z_ += step_z_;
    t_max_z_ += t_delta_z_;
  }
  return true;
}
