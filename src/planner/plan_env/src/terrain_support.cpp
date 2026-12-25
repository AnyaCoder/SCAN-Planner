#include "terrain_support.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>

namespace
{
constexpr double kIndexEpsilon = 1e-5;
constexpr double kTerrainEpsilon = 1e-9;
constexpr double kTerrainGapToleranceCells = 0.1;
constexpr float kMissingSurface =
    -std::numeric_limits<float>::infinity();
constexpr float kMissingSurfaceMin =
    std::numeric_limits<float>::infinity();
constexpr double kMissingTime =
    -std::numeric_limits<double>::infinity();

int wrapTerrainIndex(int value, int size)
{
  int result = value % size;
  if (result < 0)
    result += size;
  return result;
}

template<typename T>
void load_parameter(rclcpp::Node *node, const std::string &name, T &value)
{
  if (!node->has_parameter(name))
    node->declare_parameter<T>(name, value);
  node->get_parameter(name, value);
}
}  // namespace

class TerrainSupport::Impl
{
public:
  void loadParameters(rclcpp::Node *node)
  {
    load_parameter(node, "grid_map.max_step_height", max_step_height_);
    load_parameter(
        node, "grid_map.terrain_step_tolerance", terrain_step_tolerance_);
    load_parameter(
        node,
        "grid_map.terrain_max_relative_height",
        terrain_max_relative_height_);
    load_parameter(
        node,
        "grid_map.terrain_gap_bridge_distance",
        terrain_gap_bridge_distance_);
    load_parameter(
        node,
        "grid_map.terrain_robot_seed_radius",
        terrain_robot_seed_radius_);
    load_parameter(
        node, "grid_map.terrain_support_hold_sec", terrain_support_hold_sec_);
    load_parameter(node, "grid_map.body_height", body_height_);

    max_step_height_ = std::max(0.0, max_step_height_);
    terrain_step_tolerance_ = std::max(0.0, terrain_step_tolerance_);
    terrain_max_relative_height_ =
        std::max(0.0, terrain_max_relative_height_);
    terrain_gap_bridge_distance_ =
        std::max(0.0, terrain_gap_bridge_distance_);
    terrain_robot_seed_radius_ =
        std::max(0.0, terrain_robot_seed_radius_);
    terrain_support_hold_sec_ =
        std::max(0.0, terrain_support_hold_sec_);
  }

  void configure(const Eigen::Vector2i &voxel_num, double resolution)
  {
    width_x_ = std::max(0, voxel_num.x());
    width_y_ = std::max(0, voxel_num.y());
    resolution_ = resolution > 0.0 ? resolution : 1.0;
    resolution_inv_ = 1.0 / resolution_;

    const int terrain_size = width_x_ * width_y_;
    surface_z_buffer.assign(terrain_size, 0.0F);
    valid_buffer.assign(terrain_size, 0);
    valid_at_sec_buffer.assign(terrain_size, kMissingTime);
    observed_surface_z_buffer.assign(
        terrain_size, kMissingSurface);
    observed_min_surface_z_buffer.assign(
        terrain_size, kMissingSurfaceMin);
    observed_at_sec_buffer.assign(terrain_size, kMissingTime);
    scan_surface_z_buffer.assign(terrain_size, kMissingSurface);
    scan_min_surface_z_buffer.assign(
        terrain_size, kMissingSurfaceMin);
    touched_indices_.clear();
    touched_indices_.reserve(terrain_size);
    active_surfaces_.clear();
    active_surfaces_.reserve(terrain_size);
    bfs_queue_.clear();
    bfs_queue_.reserve(terrain_size);
  }

  void reset()
  {
    std::fill(valid_buffer.begin(), valid_buffer.end(), 0);
    std::fill(valid_at_sec_buffer.begin(),
              valid_at_sec_buffer.end(),
              kMissingTime);
    std::fill(observed_surface_z_buffer.begin(),
              observed_surface_z_buffer.end(),
              kMissingSurface);
    std::fill(observed_min_surface_z_buffer.begin(),
              observed_min_surface_z_buffer.end(),
              kMissingSurfaceMin);
    std::fill(observed_at_sec_buffer.begin(),
              observed_at_sec_buffer.end(),
              kMissingTime);
    std::fill(surface_z_buffer.begin(), surface_z_buffer.end(), 0.0F);
    std::fill(scan_surface_z_buffer.begin(),
              scan_surface_z_buffer.end(),
              kMissingSurface);
    std::fill(scan_min_surface_z_buffer.begin(),
              scan_min_surface_z_buffer.end(),
              kMissingSurfaceMin);
    touched_indices_.clear();
    active_surfaces_.clear();
    bfs_queue_.clear();
  }

  int terrainIndex(int global_x, int global_y) const
  {
    return wrapTerrainIndex(global_x, width_x_) * width_y_ +
           wrapTerrainIndex(global_y, width_y_);
  }

  Eigen::Vector2i cellFor(double x, double y) const
  {
    return Eigen::Vector2i(
        static_cast<int>(
            std::floor((x + kIndexEpsilon) * resolution_inv_)),
        static_cast<int>(
            std::floor((y + kIndexEpsilon) * resolution_inv_)));
  }

  static bool indexInBounds(
      const TerrainMapGeometry &geometry,
      const Eigen::Vector2i &id)
  {
    return id.x() >= geometry.min_idx.x() &&
           id.x() <= geometry.max_idx.x() &&
           id.y() >= geometry.min_idx.y() &&
           id.y() <= geometry.max_idx.y();
  }

  void clearSlot(int index)
  {
    valid_buffer[index] = 0;
    valid_at_sec_buffer[index] = kMissingTime;
    observed_surface_z_buffer[index] = kMissingSurface;
    observed_min_surface_z_buffer[index] = kMissingSurfaceMin;
    observed_at_sec_buffer[index] = kMissingTime;
    scan_surface_z_buffer[index] = kMissingSurface;
    scan_min_surface_z_buffer[index] = kMissingSurfaceMin;
  }

  void clearActiveSurfaces()
  {
    for (const auto &cell : active_surfaces_)
    {
      valid_buffer[cell.index] = 0;
      valid_at_sec_buffer[cell.index] = kMissingTime;
    }
    active_surfaces_.clear();
  }

  void clearShiftedCells(
      const Eigen::Vector3i &shift_num,
      const TerrainMapGeometry &geometry)
  {
    auto clear_x_slice = [&](int global_x) {
      const int local_x = wrapTerrainIndex(global_x, width_x_);
      for (int y = 0; y < width_y_; ++y)
        clearSlot(local_x * width_y_ + y);
    };
    auto clear_y_slice = [&](int global_y) {
      const int local_y = wrapTerrainIndex(global_y, width_y_);
      for (int x = 0; x < width_x_; ++x)
        clearSlot(x * width_y_ + local_y);
    };

    if (shift_num.x() > 0)
      for (int k = 1; k <= shift_num.x(); ++k)
        clear_x_slice(geometry.max_idx.x() + k);
    else if (shift_num.x() < 0)
      for (int k = 1; k <= -shift_num.x(); ++k)
        clear_x_slice(geometry.min_idx.x() - k);
    if (shift_num.y() > 0)
      for (int k = 1; k <= shift_num.y(); ++k)
        clear_y_slice(geometry.max_idx.y() + k);
    else if (shift_num.y() < 0)
      for (int k = 1; k <= -shift_num.y(); ++k)
        clear_y_slice(geometry.min_idx.y() - k);
  }

  bool observedSurface(
      int index,
      double now_sec,
      double &surface_z,
      double &observed_at) const
  {
    observed_at = observed_at_sec_buffer[index];
    const float observed_z = observed_surface_z_buffer[index];
    if (!fresh(observed_at, now_sec) || !std::isfinite(observed_z))
      return false;
    surface_z = observed_z;
    return true;
  }

  bool observedGoalSurface(
      int index,
      double reference_surface_z,
      double now_sec,
      double &surface_z) const
  {
    if (!fresh(observed_at_sec_buffer[index], now_sec))
      return false;
    const double high = observed_surface_z_buffer[index];
    const double low = observed_min_surface_z_buffer[index];
    double best_distance = std::numeric_limits<double>::infinity();
    bool found = false;
    for (const double candidate : {high, low})
    {
      const double distance = std::abs(candidate - reference_surface_z);
      if (std::isfinite(candidate) && distance < best_distance)
      {
        surface_z = candidate;
        best_distance = distance;
        found = true;
      }
    }
    return found;
  }

  bool fresh(double timestamp, double now_sec) const
  {
    if (!std::isfinite(timestamp))
      return false;
    const double age = now_sec - timestamp;
    return age >= -kTerrainEpsilon &&
           age <= terrain_support_hold_sec_ + kTerrainEpsilon;
  }

  bool activeSurface(
      int index, double now_sec, double &surface_z) const
  {
    if (!valid_buffer[index] || !fresh(valid_at_sec_buffer[index], now_sec))
      return false;
    surface_z = surface_z_buffer[index];
    return std::isfinite(surface_z);
  }

  void markValid(
      const Eigen::Vector2i &id, double surface_z, double valid_at)
  {
    const int index = terrainIndex(id.x(), id.y());
    valid_buffer[index] = 1;
    valid_at_sec_buffer[index] = valid_at;
    surface_z_buffer[index] = static_cast<float>(surface_z);
    active_surfaces_.push_back({id.x(), id.y(), index});
  }

  void update(
      const pcl::PointCloud<pcl::PointXYZ> &cloud,
      const Eigen::Matrix3d &sensor_r,
      const Eigen::Vector3d &ray_pos,
      bool cloud_is_world,
      const Eigen::Vector3d &sliding_map_frame_pos,
      const TerrainMapGeometry &geometry,
      double now_sec)
  {
    const double ground_z =
        sliding_map_frame_pos.z() - body_height_;
    // Crop the scan relative to the robot's current support plane. The window
    // follows it vertically; it is never anchored to a fixed world Z.
    const double min_surface_z =
        ground_z - terrain_max_relative_height_ -
        terrain_step_tolerance_;
    const double max_surface_z =
        ground_z + terrain_max_relative_height_;

    for (const auto &point : cloud.points)
    {
      if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
          !std::isfinite(point.z))
        continue;
      const Eigen::Vector3d sensor(point.x, point.y, point.z);
      const Eigen::Vector3d world =
          cloud_is_world ? sensor : sensor_r * sensor + ray_pos;
      if (world.z() < min_surface_z || world.z() > max_surface_z)
        continue;

      const Eigen::Vector2i id = cellFor(world.x(), world.y());
      if (!indexInBounds(geometry, id))
        continue;
      const int index = terrainIndex(id.x(), id.y());
      if (!std::isfinite(scan_surface_z_buffer[index]))
        touched_indices_.push_back(index);
      scan_min_surface_z_buffer[index] =
          std::min(scan_min_surface_z_buffer[index],
                   static_cast<float>(world.z()));
      scan_surface_z_buffer[index] =
          std::max(scan_surface_z_buffer[index],
                   static_cast<float>(world.z()));
    }

    for (const int index : touched_indices_)
    {
      const float scanned_min = scan_min_surface_z_buffer[index];
      const float scanned_max = scan_surface_z_buffer[index];
      const bool continuing =
          fresh(observed_at_sec_buffer[index], now_sec);
      observed_min_surface_z_buffer[index] = static_cast<float>(
          continuing
              ? std::min(
                    static_cast<double>(
                        observed_min_surface_z_buffer[index]),
                    static_cast<double>(scanned_min))
              : scanned_min);
      observed_surface_z_buffer[index] = static_cast<float>(
          continuing
              ? std::max(
                    static_cast<double>(
                        observed_surface_z_buffer[index]),
                    static_cast<double>(scanned_max))
              : scanned_max);
      observed_at_sec_buffer[index] = now_sec;
      scan_surface_z_buffer[index] = kMissingSurface;
      scan_min_surface_z_buffer[index] = kMissingSurfaceMin;
    }
    touched_indices_.clear();

    Eigen::Vector2i seed =
        cellFor(sliding_map_frame_pos.x(), sliding_map_frame_pos.y());
    if (!indexInBounds(geometry, seed))
      seed = cellFor(ray_pos.x(), ray_pos.y());
    if (!indexInBounds(geometry, seed))
      return;

    clearActiveSurfaces();
    markValid(seed, ground_z, now_sec);

    bfs_queue_.clear();
    bfs_queue_.push_back(seed);
    const int bridge_cells = std::max(
        1,
        static_cast<int>(
            std::llround(terrain_gap_bridge_distance_ / resolution_)));
    const double gap_limit =
        std::max(
            terrain_gap_bridge_distance_,
            std::sqrt(2.0) * resolution_) +
        resolution_ * kTerrainGapToleranceCells;
    const double step_limit =
        max_step_height_ + terrain_step_tolerance_;

    const auto connectObservedNeighbor =
        [&](const Eigen::Vector2i &current, double current_height,
            const Eigen::Vector2i &neighbor,
            double candidate_height, double observed_at) {
      const int dx = neighbor.x() - current.x();
      const int dy = neighbor.y() - current.y();
      const int bridge_steps = std::max(std::abs(dx), std::abs(dy));
      for (int step = 1; step < bridge_steps; ++step)
      {
        const Eigen::Vector2i bridge(
            current.x() + dx * step / bridge_steps,
            current.y() + dy * step / bridge_steps);
        if (!indexInBounds(geometry, bridge))
          continue;
        const int bridge_index =
            terrainIndex(bridge.x(), bridge.y());
        if (valid_buffer[bridge_index])
          continue;
        // Never synthesize a lower surface underneath an observed step.
        if (std::isfinite(observed_at_sec_buffer[bridge_index]))
          continue;
        const double ratio =
            static_cast<double>(step) / bridge_steps;
        markValid(
            bridge,
            current_height +
                ratio * (candidate_height - current_height),
            observed_at);
      }
      markValid(neighbor, candidate_height, observed_at);
      bfs_queue_.push_back(neighbor);
    };

    if (terrain_robot_seed_radius_ > 0.0)
    {
      const int seed_bridge_cells = std::max(
          1,
          static_cast<int>(std::ceil(
              terrain_robot_seed_radius_ * resolution_inv_)));
      for (int dx = -seed_bridge_cells;
           dx <= seed_bridge_cells; ++dx)
      {
        for (int dy = -seed_bridge_cells;
             dy <= seed_bridge_cells; ++dy)
        {
          if (dx == 0 && dy == 0)
            continue;
          const double distance =
              std::hypot(dx, dy) * resolution_;
          if (distance > terrain_robot_seed_radius_ +
                             kTerrainGapToleranceCells * resolution_)
            continue;
          const Eigen::Vector2i neighbor(
              seed.x() + dx, seed.y() + dy);
          if (!indexInBounds(geometry, neighbor))
            continue;
          const int neighbor_index =
              terrainIndex(neighbor.x(), neighbor.y());
          if (valid_buffer[neighbor_index])
            continue;
          double candidate_height = 0.0;
          double observed_at = kMissingTime;
          if (!observedSurface(
                  neighbor_index,
                  now_sec,
                  candidate_height,
                  observed_at))
            continue;
          if (std::abs(candidate_height - ground_z) > step_limit)
            continue;
          connectObservedNeighbor(
              seed, ground_z, neighbor,
              candidate_height, observed_at);
        }
      }
    }

    for (std::size_t head = 0; head < bfs_queue_.size(); ++head)
    {
      const Eigen::Vector2i current = bfs_queue_[head];
      const double current_height =
          surface_z_buffer[terrainIndex(current.x(), current.y())];
      for (int dx = -bridge_cells; dx <= bridge_cells; ++dx)
      {
        for (int dy = -bridge_cells; dy <= bridge_cells; ++dy)
        {
          if (dx == 0 && dy == 0)
            continue;
          if (std::hypot(dx, dy) * resolution_ > gap_limit)
            continue;
          const Eigen::Vector2i neighbor(
              current.x() + dx, current.y() + dy);
          if (!indexInBounds(geometry, neighbor))
            continue;
          const int neighbor_index =
              terrainIndex(neighbor.x(), neighbor.y());
          if (valid_buffer[neighbor_index])
            continue;
          double candidate_height = 0.0;
          double observed_at = kMissingTime;
          if (!observedSurface(
                  neighbor_index,
                  now_sec,
                  candidate_height,
                  observed_at))
            continue;
          if (std::abs(candidate_height - current_height) > step_limit)
            continue;
          connectObservedNeighbor(
              current, current_height, neighbor,
              candidate_height, observed_at);
        }
      }
    }
  }

  bool getSurfaceZ(
      const Eigen::Vector2d &xy,
      const TerrainMapGeometry &geometry,
      double now_sec,
      double &surface_z) const
  {
    const Eigen::Vector2i id = cellFor(xy.x(), xy.y());
    if (!indexInBounds(geometry, id))
      return false;
    const int index = terrainIndex(id.x(), id.y());
    return activeSurface(index, now_sec, surface_z);
  }

  bool getObservedSurfaceZ(
      const Eigen::Vector2d &xy,
      double reference_body_z,
      const TerrainMapGeometry &geometry,
      double now_sec,
      double &surface_z) const
  {
    const Eigen::Vector2i id = cellFor(xy.x(), xy.y());
    if (!indexInBounds(geometry, id))
      return false;
    const int index = terrainIndex(id.x(), id.y());
    const double reference_surface_z =
        reference_body_z - body_height_;
    return observedGoalSurface(
        index, reference_surface_z, now_sec, surface_z);
  }

  bool isWalkableVoxel(
      const Eigen::Vector3i &id,
      const TerrainMapGeometry &geometry,
      double now_sec) const
  {
    if (!indexInBounds(geometry, id.head<2>()))
      return false;
    const int index = terrainIndex(id.x(), id.y());
    double surface_z = 0.0;
    if (!activeSurface(index, now_sec, surface_z))
      return false;

    const double clearance_z =
        surface_z + max_step_height_ + terrain_step_tolerance_;
    return static_cast<double>(id.z()) * resolution_ <=
           clearance_z + kTerrainEpsilon;
  }

  void forEachActiveSurface(
      const TerrainMapGeometry &geometry,
      double now_sec,
      const std::function<void(int, int, double)> &visitor) const
  {
    for (const auto &cell : active_surfaces_)
    {
      const Eigen::Vector2i id(cell.x, cell.y);
      if (!indexInBounds(geometry, id))
        continue;
      double surface_z = 0.0;
      if (!activeSurface(cell.index, now_sec, surface_z))
        continue;
      visitor(cell.x, cell.y, surface_z);
    }
  }

  struct ActiveSurface
  {
    int x;
    int y;
    int index;
  };

  int width_x_{0};
  int width_y_{0};
  double resolution_{1.0};
  double resolution_inv_{1.0};
  double max_step_height_{0.20};
  double terrain_step_tolerance_{0.01};
  double terrain_max_relative_height_{1.20};
  double terrain_gap_bridge_distance_{0.12};
  double terrain_robot_seed_radius_{0.55};
  double terrain_support_hold_sec_{0.30};
  double body_height_{0.40};

  std::vector<float> surface_z_buffer;
  std::vector<char> valid_buffer;
  std::vector<double> valid_at_sec_buffer;
  std::vector<float> observed_surface_z_buffer;
  std::vector<float> observed_min_surface_z_buffer;
  std::vector<double> observed_at_sec_buffer;
  std::vector<float> scan_surface_z_buffer;
  std::vector<float> scan_min_surface_z_buffer;
  std::vector<int> touched_indices_;
  std::vector<ActiveSurface> active_surfaces_;
  std::vector<Eigen::Vector2i> bfs_queue_;
};

TerrainSupport::TerrainSupport() : impl_(std::make_unique<Impl>()) {}
TerrainSupport::~TerrainSupport() = default;

void TerrainSupport::loadParameters(rclcpp::Node *node)
{
  impl_->loadParameters(node);
}

void TerrainSupport::configure(
    const Eigen::Vector2i &voxel_num, double resolution)
{
  impl_->configure(voxel_num, resolution);
}

void TerrainSupport::reset() { impl_->reset(); }

void TerrainSupport::clearShiftedCells(
    const Eigen::Vector3i &shift_num,
    const TerrainMapGeometry &geometry)
{
  impl_->clearShiftedCells(shift_num, geometry);
}

void TerrainSupport::update(
    const pcl::PointCloud<pcl::PointXYZ> &cloud,
    const Eigen::Matrix3d &sensor_r,
    const Eigen::Vector3d &ray_pos,
    bool cloud_is_world,
    const Eigen::Vector3d &sliding_map_frame_pos,
    const TerrainMapGeometry &geometry,
    double now_sec)
{
  impl_->update(
      cloud,
      sensor_r,
      ray_pos,
      cloud_is_world,
      sliding_map_frame_pos,
      geometry,
      now_sec);
}

bool TerrainSupport::getSurfaceZ(
    const Eigen::Vector2d &xy,
    const TerrainMapGeometry &geometry,
    double now_sec,
    double &surface_z) const
{
  return impl_->getSurfaceZ(xy, geometry, now_sec, surface_z);
}

bool TerrainSupport::getObservedSurfaceZ(
    const Eigen::Vector2d &xy,
    double reference_body_z,
    const TerrainMapGeometry &geometry,
    double now_sec,
    double &surface_z) const
{
  return impl_->getObservedSurfaceZ(
      xy, reference_body_z, geometry, now_sec, surface_z);
}

bool TerrainSupport::isWalkableVoxel(
    const Eigen::Vector3i &id,
    const TerrainMapGeometry &geometry,
    double now_sec) const
{
  return impl_->isWalkableVoxel(id, geometry, now_sec);
}

double TerrainSupport::bodyZ(double surface_z) const
{
  return surface_z + impl_->body_height_;
}

double TerrainSupport::maxStepHeight() const
{
  return impl_->max_step_height_;
}

double TerrainSupport::stepTolerance() const
{
  return impl_->terrain_step_tolerance_;
}

void TerrainSupport::forEachActiveSurface(
    const TerrainMapGeometry &geometry,
    double now_sec,
    const std::function<void(int, int, double)> &visitor) const
{
  impl_->forEachActiveSurface(geometry, now_sec, visitor);
}
