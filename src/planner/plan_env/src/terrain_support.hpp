#ifndef PLAN_ENV_TERRAIN_SUPPORT_HPP
#define PLAN_ENV_TERRAIN_SUPPORT_HPP

#include <Eigen/Core>

#include <functional>
#include <memory>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace rclcpp
{
class Node;
}

struct TerrainMapGeometry
{
  Eigen::Vector3i min_idx;
  Eigen::Vector3i max_idx;
};

class TerrainSupport
{
public:
  TerrainSupport();
  ~TerrainSupport();

  TerrainSupport(const TerrainSupport &) = delete;
  TerrainSupport &operator=(const TerrainSupport &) = delete;

  void loadParameters(rclcpp::Node *node);
  void configure(const Eigen::Vector2i &voxel_num, double resolution);
  void reset();
  void clearShiftedCells(
      const Eigen::Vector3i &shift_num,
      const TerrainMapGeometry &geometry);

  void update(
      const pcl::PointCloud<pcl::PointXYZ> &cloud,
      const Eigen::Matrix3d &sensor_r,
      const Eigen::Vector3d &ray_pos,
      bool cloud_is_world,
      const Eigen::Vector3d &sliding_map_frame_pos,
      const TerrainMapGeometry &geometry,
      double now_sec);

  bool getSurfaceZ(
      const Eigen::Vector2d &xy,
      const TerrainMapGeometry &geometry,
      double now_sec,
      double &surface_z) const;
  bool getObservedSurfaceZ(
      const Eigen::Vector2d &xy,
      double reference_body_z,
      const TerrainMapGeometry &geometry,
      double now_sec,
      double &surface_z) const;

  // Return true for voxels within one walkable step above a surface reachable
  // from the robot. Higher geometry stays in the collision map.
  bool isWalkableVoxel(
      const Eigen::Vector3i &id,
      const TerrainMapGeometry &geometry,
      double now_sec) const;

  double bodyZ(double surface_z) const;
  double maxStepHeight() const;
  double stepTolerance() const;

  void forEachActiveSurface(
      const TerrainMapGeometry &geometry,
      double now_sec,
      const std::function<void(int, int, double)> &visitor) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

#endif
