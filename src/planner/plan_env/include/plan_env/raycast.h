#ifndef RAYCAST_H_
#define RAYCAST_H_

#include <Eigen/Eigen>

class RayCaster
{
private:
  int x_{0};
  int y_{0};
  int z_{0};
  int end_x_{0};
  int end_y_{0};
  int end_z_{0};
  int step_x_{0};
  int step_y_{0};
  int step_z_{0};
  double t_max_x_{0.0};
  double t_max_y_{0.0};
  double t_max_z_{0.0};
  double t_delta_x_{0.0};
  double t_delta_y_{0.0};
  double t_delta_z_{0.0};

public:
  bool setInput(
      const Eigen::Vector3d& start, const Eigen::Vector3d& end);
  bool step(Eigen::Vector3d& ray_point);
};

#endif  // RAYCAST_H_
