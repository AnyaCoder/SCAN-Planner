#include "plan_env/grid_map.h"
#include "terrain_support.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <sensor_msgs/msg/point_field.hpp>

namespace
{
uint64_t voxelKey(const Eigen::Vector3i & id)
{
  constexpr uint64_t offset = 1ULL << 20;
  constexpr uint64_t mask = (1ULL << 21) - 1;
  const uint64_t x = (static_cast<uint64_t>(id.x()) + offset) & mask;
  const uint64_t y = (static_cast<uint64_t>(id.y()) + offset) & mask;
  const uint64_t z = (static_cast<uint64_t>(id.z()) + offset) & mask;
  return (x << 42) | (y << 21) | z;
}

Eigen::Vector3i voxelIdFromKey(uint64_t key)
{
  constexpr int64_t offset = 1LL << 20;
  constexpr uint64_t mask = (1ULL << 21) - 1;
  return Eigen::Vector3i(
      static_cast<int>(((key >> 42) & mask) - offset),
      static_cast<int>(((key >> 21) & mask) - offset),
      static_cast<int>((key & mask) - offset));
}

template <typename T>
void load_parameter(rclcpp::Node *node, const std::string &name, T &value, const T &default_value)
{
  if (!node->has_parameter(name))
    node->declare_parameter<T>(name, default_value);
  node->get_parameter(name, value);
}

TerrainMapGeometry makeTerrainGeometry(
    const MappingParameters &params)
{
  TerrainMapGeometry geometry;
  geometry.min_idx = params.map_bound_min_idx_;
  geometry.max_idx = params.map_bound_max_idx_;
  return geometry;
}

bool mappedVoxelBounds(
    const MappingParameters &params,
    const MappingData &data,
    Eigen::Vector3i &min_idx,
    Eigen::Vector3i &max_idx)
{
  min_idx = data.local_bound_min_.cwiseMax(params.map_bound_min_idx_);
  max_idx = data.local_bound_max_.cwiseMin(params.map_bound_max_idx_);
  return min_idx(0) <= max_idx(0) && min_idx(1) <= max_idx(1) &&
         min_idx(2) <= max_idx(2);
}

template <typename Visitor>
void visitMappedVoxels(
    const MappingParameters &params,
    const MappingData &data,
    Visitor &&visitor)
{
  Eigen::Vector3i min_idx, max_idx;
  if (!mappedVoxelBounds(params, data, min_idx, max_idx))
    return;

  const auto localIndex = [](int id, int size) {
    int local = id % size;
    return local < 0 ? local + size : local;
  };
  const int z_size = params.map_voxel_num_(2);
  const int stride_y = z_size;
  const int stride_x = params.map_voxel_num_(1) * stride_y;
  for (int x = min_idx(0); x <= max_idx(0); ++x)
  {
    const int local_x = localIndex(x, params.map_voxel_num_(0));
    for (int y = min_idx(1); y <= max_idx(1); ++y)
    {
      const int local_y = localIndex(y, params.map_voxel_num_(1));
      int local_z = localIndex(min_idx(2), z_size);
      const int base_address = local_x * stride_x + local_y * stride_y;
      for (int z = min_idx(2); z <= max_idx(2); ++z)
      {
        const int address = base_address + local_z;
        if (++local_z == z_size)
          local_z = 0;
        visitor(x, y, z, address);
      }
    }
  }
}

float relativeHeightIntensity(
    double world_z, double body_z, double body_height)
{
  // Foxy's RViz rainbow maps 0.4 to green; its 0.5 midpoint is cyan.
  constexpr double kSupportIntensity = 0.4;
  const double relative_to_support =
      world_z - (body_z - body_height);
  return static_cast<float>(
      std::clamp(kSupportIntensity + relative_to_support, 0.0, 1.0));
}

void appendPoint(
    std::vector<float> &buffer,
    float x, float y, float z, float intensity)
{
  buffer.push_back(x);
  buffer.push_back(y);
  buffer.push_back(z);
  buffer.push_back(intensity);
}

void fillCompactPointCloud(
    const std::vector<float> &buffer,
    const std::string &frame_id,
    const rclcpp::Time &stamp,
    sensor_msgs::msg::PointCloud2 &message)
{
  if (buffer.size() % 4U != 0U)
    throw std::logic_error("compact point cloud buffer must contain four floats per point");

  message.header.frame_id = frame_id;
  message.header.stamp = stamp;
  message.height = 1;
  message.width = static_cast<uint32_t>(buffer.size() / 4U);
  message.fields.resize(4);
  const char *names[] = {"x", "y", "z", "intensity"};
  for (std::size_t index = 0; index < message.fields.size(); ++index)
  {
    auto &field = message.fields[index];
    field.name = names[index];
    field.offset = static_cast<uint32_t>(index * sizeof(float));
    field.datatype = sensor_msgs::msg::PointField::FLOAT32;
    field.count = 1;
  }
  message.is_bigendian = false;
  message.point_step = static_cast<uint32_t>(4U * sizeof(float));
  message.row_step = message.point_step * message.width;
  message.is_dense = true;
  message.data.resize(buffer.size() * sizeof(float));
  if (!buffer.empty())
    std::memcpy(
        message.data.data(), buffer.data(),
        buffer.size() * sizeof(float));
}
}  // namespace

GridMap::GridMap() = default;
GridMap::~GridMap() = default;

void GridMap::initMap(rclcpp::Node *node)
{
  node_ = node;
  terrain_ = std::make_unique<TerrainSupport>();
  terrain_->loadParameters(node_);

  /* get parameter */
  double x_size, y_size, z_size;
  load_parameter(node_, "grid_map.resolution", mp_.resolution_, -1.0);
  load_parameter(node_, "grid_map.sliding_map_size_x", x_size, -1.0);
  load_parameter(node_, "grid_map.sliding_map_size_y", y_size, -1.0);
  load_parameter(node_, "grid_map.sliding_map_size_z", z_size, -1.0);
  load_parameter(node_, "grid_map.local_update_range_x", mp_.local_update_range_(0), x_size / 2.0);
  load_parameter(node_, "grid_map.local_update_range_y", mp_.local_update_range_(1), y_size / 2.0);
  load_parameter(node_, "grid_map.local_update_range_z", mp_.local_update_range_(2), z_size / 2.0);
  
  load_parameter(node_, "grid_map.obstacles_inflation_z_up", mp_.obstacles_inflation_z_up, -1.0);
  load_parameter(node_, "grid_map.obstacles_inflation_z_down", mp_.obstacles_inflation_z_down, -1.0);
  load_parameter(node_, "grid_map.double_cylinder_radius", mp_.double_cylinder_radius_, -1.0);
  load_parameter(node_, "grid_map.double_cylinder_offset", mp_.double_cylinder_offset_, 0.0);
  load_parameter(node_, "grid_map.double_cylinder_shift", mp_.double_cylinder_shift_, 0.0);
  load_parameter(node_, "grid_map.map_sliding_en", mp_.map_sliding_en_, true);
  load_parameter(node_, "grid_map.map_sliding_thresh", mp_.map_sliding_thresh_, mp_.resolution_);
  load_parameter(node_, "grid_map.obstacle_decay_en", mp_.obstacle_decay_en_, true);
  load_parameter(node_, "grid_map.obstacle_decay_time", mp_.obstacle_decay_time_, 0.5);
  load_parameter(node_, "grid_map.obstacle_decay_check_period", mp_.obstacle_decay_check_period_, 0.2);
  if (mp_.obstacle_decay_time_ <= 0.0)
    mp_.obstacle_decay_time_ = 0.5;
  if (mp_.obstacle_decay_check_period_ <= 0.0)
    mp_.obstacle_decay_check_period_ = 0.2;

  load_parameter(node_, "grid_map.fx", mp_.fx_, -1.0);
  load_parameter(node_, "grid_map.fy", mp_.fy_, -1.0);
  load_parameter(node_, "grid_map.cx", mp_.cx_, -1.0);
  load_parameter(node_, "grid_map.cy", mp_.cy_, -1.0);

  load_parameter(node_, "grid_map.depth_filter_maxdist", mp_.depth_filter_maxdist_, -1.0);
  load_parameter(node_, "grid_map.depth_filter_mindist", mp_.depth_filter_mindist_, -1.0);
  load_parameter(node_, "grid_map.depth_filter_margin", mp_.depth_filter_margin_, -1);
  load_parameter(node_, "grid_map.k_depth_scaling_factor", mp_.k_depth_scaling_factor_, -1.0);
  load_parameter(node_, "grid_map.skip_pixel", mp_.skip_pixel_, -1);

  load_parameter(node_, "grid_map.p_hit", mp_.p_hit_, -1.0);
  load_parameter(node_, "grid_map.p_miss", mp_.p_miss_, -1.0);
  load_parameter(node_, "grid_map.p_min", mp_.p_min_, -1.0);
  load_parameter(node_, "grid_map.p_max", mp_.p_max_, -1.0);
  load_parameter(node_, "grid_map.p_occ", mp_.p_occ_, -1.0);
  load_parameter(node_, "grid_map.max_ray_length", mp_.max_ray_length_, -0.1);

  // Keep the legacy parameter available to existing launch profiles.
  if (!node_->has_parameter("grid_map.show_occ_time"))
    node_->declare_parameter<bool>("grid_map.show_occ_time", false);

  load_parameter(node_, "grid_map.frame_id", mp_.frame_id_, string("world"));
  load_parameter(node_, "grid_map.sliding_map_frame_id", mp_.sliding_map_frame_id_, string("sliding_map"));
  load_parameter(node_, "grid_map.ground_height", mp_.ground_height_, 0.0);

  load_parameter(node_, "grid_map.sensor_type", mp_.sensor_type_, string("lidar"));
  load_parameter(node_, "grid_map.cloud_is_world", mp_.cloud_is_world_, true);
  load_parameter(node_, "grid_map.need_extrinsic", mp_.need_extrinsic_, true);

  mp_.lidar_extrinsic_ <<
      1.0, 0.0, 0.0, -0.01100,
      0.0, 1.0, 0.0, -0.02329,
      0.0, 0.0, 1.0,  0.04412,
      0.0, 0.0, 0.0,  1.00000;

  mp_.depth_extrinsic_ <<
      0.0,  0.707107, 0.707107, -0.15170,
     -1.0,  0.000000, 0.000000,  0.00000,
      0.0, -0.707107, 0.707107,  0.07510,
      0.0,  0.000000, 0.000000,  1.00000;
      
  if (mp_.sensor_type_ != "lidar" && mp_.sensor_type_ != "depth")
  {
    RCLCPP_ERROR(node_->get_logger(), "[GridMap] invalid grid_map.sensor_type: %s; falling back to lidar",
                 mp_.sensor_type_.c_str());
    mp_.sensor_type_ = "lidar";
  }

  mp_.resolution_inv_ = 1 / mp_.resolution_;
  mp_.map_origin_ = Eigen::Vector3d(-x_size / 2.0, -y_size / 2.0, mp_.ground_height_);
  mp_.map_size_ = Eigen::Vector3d(x_size, y_size, z_size);

  mp_.prob_hit_log_ = logit(mp_.p_hit_);
  mp_.prob_miss_log_ = logit(mp_.p_miss_);
  mp_.clamp_min_log_ = logit(mp_.p_min_);
  mp_.clamp_max_log_ = logit(mp_.p_max_);
  mp_.min_occupancy_log_ = logit(mp_.p_occ_);
  mp_.unknown_flag_ = 0.01;
  mp_.map_sliding_thresh_vox_ = std::max(1, static_cast<int>(std::ceil(mp_.map_sliding_thresh_ * mp_.resolution_inv_)));

  cout << "hit: " << mp_.prob_hit_log_ << endl;
  cout << "miss: " << mp_.prob_miss_log_ << endl;
  cout << "min log: " << mp_.clamp_min_log_ << endl;
  cout << "max: " << mp_.clamp_max_log_ << endl;
  cout << "thresh log: " << mp_.min_occupancy_log_ << endl;

  for (int i = 0; i < 3; ++i)
    mp_.map_voxel_num_(i) = ceil(mp_.map_size_(i) / mp_.resolution_);

  mp_.map_min_boundary_ = mp_.map_origin_;
  mp_.map_max_boundary_ = mp_.map_origin_ + mp_.map_size_;
  posToIndex(mp_.map_origin_, mp_.map_bound_min_idx_);
  mp_.map_bound_max_idx_ = mp_.map_bound_min_idx_ + mp_.map_voxel_num_ - Eigen::Vector3i::Ones();
  mp_.map_origin_idx_ = mp_.map_bound_min_idx_ + mp_.map_voxel_num_ / 2;
  updateMapBoundaryFromIndex();

  // initialize data buffers

  int buffer_size = mp_.map_voxel_num_(0) * mp_.map_voxel_num_(1) * mp_.map_voxel_num_(2);

  md_.occupancy_buffer_ = vector<double>(buffer_size, mp_.clamp_min_log_ - mp_.unknown_flag_);
  md_.collision_occupancy_buffer_ = vector<char>(buffer_size, 0);
  md_.occupancy_buffer_inflate_ = vector<char>(buffer_size, 0);
  md_.occupancy_buffer_inflate_cnt_ = vector<int>(buffer_size, 0);
  md_.collision_occupancy_buffer_inflate_ = vector<char>(buffer_size, 0);
  md_.collision_occupancy_buffer_inflate_cnt_ = vector<int>(buffer_size, 0);
  sliding_clear_mask_.assign(buffer_size, 0);
  sliding_clear_addrs_.reserve(buffer_size / 8);
  terrain_->configure(mp_.map_voxel_num_.head<2>(), mp_.resolution_);
  rebuildInflationOffsets();

  md_.count_hit_and_miss_ = vector<short>(buffer_size, 0);
  md_.count_hit_ = vector<short>(buffer_size, 0);
  md_.flag_rayend_ = vector<char>(buffer_size, -1);
  md_.flag_traverse_ = vector<char>(buffer_size, -1);
  last_hit_time_global_.clear();

  md_.raycast_num_ = 0;

  md_.proj_points_.resize(640 * 480 / mp_.skip_pixel_ / mp_.skip_pixel_);
  md_.proj_points_cnt = 0;

  /* init callback */
  tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(*node_);

  if (mp_.sensor_type_ == "depth")
  {
    depth_sub_ = std::make_shared<message_filters::Subscriber<sensor_msgs::msg::Image>>();
    depth_pose_sub_ = std::make_shared<message_filters::Subscriber<nav_msgs::msg::Odometry>>();
    depth_sub_->subscribe(node_, "depth", rmw_qos_profile_sensor_data);
    depth_pose_sub_->subscribe(node_, "sensor_pose", rmw_qos_profile_sensor_data);

    sync_image_pose_.reset(new message_filters::Synchronizer<SyncPolicyImagePose>(
        SyncPolicyImagePose(100), *depth_sub_, *depth_pose_sub_));
    sync_image_pose_->registerCallback(
        std::bind(&GridMap::depthPoseCallback, this, std::placeholders::_1, std::placeholders::_2));
  }
  else if (mp_.sensor_type_ == "lidar")
  {
    lidar_pose_sub_ = node_->create_subscription<nav_msgs::msg::Odometry>(
        "sensor_pose", rclcpp::SensorDataQoS(),
        std::bind(&GridMap::sensorPoseCallback, this, std::placeholders::_1));
    cloud_sub_ = node_->create_subscription<sensor_msgs::msg::PointCloud2>(
        "cloud", rclcpp::SensorDataQoS(),
        std::bind(&GridMap::cloudCallback, this, std::placeholders::_1));
  }

  sliding_map_frame_sub_ = node_->create_subscription<nav_msgs::msg::Odometry>(
      "body_pose", rclcpp::SensorDataQoS(),
      std::bind(&GridMap::slidingMapFrameCallback, this, std::placeholders::_1));

  occ_timer_ = node_->create_wall_timer(std::chrono::milliseconds(50),
                                        std::bind(&GridMap::updateOccupancyCallback, this));
  // Planner queries use the collision buffers directly. Rebuilding two full
  // visualization clouds at 20 Hz can monopolize the executor.
  vis_timer_ = node_->create_wall_timer(std::chrono::milliseconds(200),
                                        std::bind(&GridMap::visCallback, this));
  const int decay_period_ms =
      std::max(50, static_cast<int>(std::round(mp_.obstacle_decay_check_period_ * 1000.0)));
  decay_timer_ = node_->create_wall_timer(std::chrono::milliseconds(decay_period_ms),
                                          std::bind(&GridMap::decayOccupancyCallback, this));

  map_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>("grid_map/occupancy", rclcpp::SensorDataQoS());
  map_inf_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>("grid_map/occupancy_inflate", rclcpp::SensorDataQoS());
  sliding_map_bbox_pub_ = node_->create_publisher<visualization_msgs::msg::Marker>("grid_map/sliding_map_bbox", 10);

  depth_cloud_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>("grid_map/depth_cloud", rclcpp::SensorDataQoS());
  extrinsic_pose_pub_ = node_->create_publisher<nav_msgs::msg::Odometry>("grid_map/sensor_pose_extrinsic", 10);

  md_.occ_need_update_ = false;
  md_.use_cloud_update_ = false;
  md_.has_first_depth_ = false;
  md_.has_ray_pose_ = false;
  md_.ray_pos_.setZero();
  md_.sliding_map_frame_pos_.setZero();
  md_.ray_q_ = Eigen::Quaterniond::Identity();

  md_.last_raycast_time_ = 0.0;
  md_.local_bound_min_ = mp_.map_bound_min_idx_;
  md_.local_bound_max_ = mp_.map_bound_max_idx_;
}

void GridMap::updateMapBoundaryFromIndex()
{
  mp_.map_bound_min_idx_ = mp_.map_origin_idx_ - mp_.map_voxel_num_ / 2;
  mp_.map_bound_max_idx_ = mp_.map_bound_min_idx_ + mp_.map_voxel_num_ - Eigen::Vector3i::Ones();

  mp_.map_min_boundary_ = mp_.map_bound_min_idx_.cast<double>() * mp_.resolution_;
  mp_.map_max_boundary_ = (mp_.map_bound_max_idx_.cast<double>() + Eigen::Vector3d::Ones()) * mp_.resolution_;
  mp_.map_origin_ = mp_.map_min_boundary_;
}

void GridMap::rebuildInflationOffsets()
{
  const double double_radius = std::max(0.0, mp_.double_cylinder_radius_);
  const int inf_step_xy = ceil(double_radius / mp_.resolution_);
  const int inf_step_z_up = ceil(mp_.obstacles_inflation_z_up / mp_.resolution_);
  const int inf_step_z_down = ceil(mp_.obstacles_inflation_z_down / mp_.resolution_);

  md_.inflate_offsets_.clear();
  for (int x = -inf_step_xy; x <= inf_step_xy; ++x)
    for (int y = -inf_step_xy; y <= inf_step_xy; ++y)
    {
      Eigen::Vector2d offset_xy(x * mp_.resolution_, y * mp_.resolution_);
      if (offset_xy.norm() >= double_radius)
        continue;

      for (int z = -inf_step_z_down; z <= inf_step_z_up; ++z)
        md_.inflate_offsets_.push_back(Eigen::Vector3i(x, y, z));
    }
  std::stable_sort(md_.inflate_offsets_.begin(), md_.inflate_offsets_.end(),
      [](const Eigen::Vector3i& a, const Eigen::Vector3i& b) {
        return a.head<2>().squaredNorm() < b.head<2>().squaredNorm();
      });
}

int GridMap::getRawFootprintOccupancy(Eigen::Vector3d pos, double yaw)
{
  if (!isInMap(pos))
    return -1;

  const Eigen::Vector3d heading(std::cos(yaw), std::sin(yaw), 0.0);
  pos += mp_.double_cylinder_shift_ * heading;
  const Eigen::Vector3d offset = mp_.double_cylinder_offset_ * heading;
  const Eigen::Vector3d centers[] = {pos + offset, pos - offset};
  for (const Eigen::Vector3d& center : centers)
  {
    Eigen::Vector3i id;
    posToIndex(center, id);
    for (const auto& local_offset : md_.inflate_offsets_)
    {
      const Eigen::Vector3i occupied_id = id + local_offset;
      if (isInMap(occupied_id) &&
          md_.collision_occupancy_buffer_[toAddress(occupied_id)] != 0)
        return 1;
    }
  }
  return 0;
}

bool GridMap::getTerrainSurfaceZ(
    const Eigen::Vector2d &xy, double &surface_z) const
{
  if (!terrain_)
    return false;
  const double now_sec = node_ ? node_->now().seconds() : 0.0;
  return terrain_->getSurfaceZ(
      xy, makeTerrainGeometry(mp_), now_sec, surface_z);
}

bool GridMap::getTerrainBodyZ(
    const Eigen::Vector2d &xy, double &body_z) const
{
  double surface_z = 0.0;
  if (!getTerrainSurfaceZ(xy, surface_z))
    return false;
  body_z = terrain_->bodyZ(surface_z);
  return std::isfinite(body_z);
}

bool GridMap::getObservedTerrainBodyZ(
    const Eigen::Vector2d &xy, double &body_z) const
{
  if (!terrain_)
    return false;
  double surface_z = 0.0;
  const double now_sec = node_ ? node_->now().seconds() : 0.0;
  if (!terrain_->getObservedSurfaceZ(
          xy, md_.sliding_map_frame_pos_.z(), makeTerrainGeometry(mp_),
          now_sec, surface_z))
    return false;
  body_z = terrain_->bodyZ(surface_z);
  return std::isfinite(body_z);
}

double GridMap::getMaxStepHeight() const
{
  return terrain_ ? terrain_->maxStepHeight() : 0.0;
}

double GridMap::getTerrainStepTolerance() const
{
  return terrain_ ? terrain_->stepTolerance() : 0.0;
}

void GridMap::updateTerrainSupport(const pcl::PointCloud<pcl::PointXYZ>& cloud,
                                   const Eigen::Matrix3d& sensor_r,
                                   const Eigen::Vector3d& ray_pos)
{
  if (!terrain_)
    return;
  const double now_sec = node_->now().seconds();
  const TerrainMapGeometry geometry = makeTerrainGeometry(mp_);
  terrain_->update(
      cloud,
      sensor_r,
      ray_pos,
      mp_.cloud_is_world_,
      md_.sliding_map_frame_pos_,
      geometry,
      now_sec);
  clearTerrainCollision();
}

void GridMap::clearTerrainCollision()
{
  if (!terrain_ || mp_.map_voxel_num_(2) <= 0)
    return;

  terrain_->forEachActiveSurface(
      makeTerrainGeometry(mp_), node_->now().seconds(),
      [this](int x, int y, double surface_z) {
        Eigen::Vector3i column;
        const double clear_z =
            surface_z + terrain_->maxStepHeight() + terrain_->stepTolerance();
        posToIndex(
            Eigen::Vector3d(
                static_cast<float>((x + 0.5) * mp_.resolution_),
                static_cast<float>((y + 0.5) * mp_.resolution_),
                clear_z),
            column);
        const int z_max =
            std::min(column.z(), mp_.map_bound_max_idx_.z());
        for (int z = mp_.map_bound_min_idx_.z(); z <= z_max; ++z)
        {
          const Eigen::Vector3i id(column.x(), column.y(), z);
          if (!isInMap(id))
            continue;
          const int addr = toAddress(id);
          if (md_.collision_occupancy_buffer_[addr] == 0)
            continue;
          updateCollisionInflation(id, -1);
          md_.collision_occupancy_buffer_[addr] = 0;
        }
      });
}

int GridMap::getInflateOccupancy(Eigen::Vector3d pos, double yaw)
{
  const Eigen::Vector3d heading(std::cos(yaw), std::sin(yaw), 0.0);
  pos += mp_.double_cylinder_shift_ * heading;
  const Eigen::Vector3d offset = mp_.double_cylinder_offset_ * heading;
  // The robot footprint keeps its full radius at every heading.
  const int front = getCylinderOccupancy(pos + offset);
  return front != 0 ? front : getCylinderOccupancy(pos - offset);
}

int GridMap::getCylinderOccupancy(const Eigen::Vector3d& pos)
{
  if (!isInMap(pos))
    return -1;
  Eigen::Vector3i id;
  posToIndex(pos, id);
  const int inflated = md_.collision_occupancy_buffer_inflate_[toAddress(id)];
  return inflated;
}

void GridMap::resetAllMapData()
{
  std::fill(md_.occupancy_buffer_.begin(), md_.occupancy_buffer_.end(), mp_.clamp_min_log_ - mp_.unknown_flag_);
  std::fill(md_.collision_occupancy_buffer_.begin(), md_.collision_occupancy_buffer_.end(), 0);
  std::fill(md_.occupancy_buffer_inflate_.begin(), md_.occupancy_buffer_inflate_.end(), 0);
  std::fill(md_.occupancy_buffer_inflate_cnt_.begin(), md_.occupancy_buffer_inflate_cnt_.end(), 0);
  std::fill(md_.collision_occupancy_buffer_inflate_.begin(), md_.collision_occupancy_buffer_inflate_.end(), 0);
  std::fill(md_.collision_occupancy_buffer_inflate_cnt_.begin(), md_.collision_occupancy_buffer_inflate_cnt_.end(), 0);
  std::fill(md_.count_hit_and_miss_.begin(), md_.count_hit_and_miss_.end(), 0);
  std::fill(md_.count_hit_.begin(), md_.count_hit_.end(), 0);
  std::fill(md_.flag_rayend_.begin(), md_.flag_rayend_.end(), -1);
  std::fill(md_.flag_traverse_.begin(), md_.flag_traverse_.end(), -1);
  if (terrain_)
    terrain_->reset();
  last_hit_time_global_.clear();
  std::queue<Eigen::Vector3i> empty;
  std::swap(md_.cache_voxel_, empty);
}

void GridMap::hashIdToGlobalIndex(int addr, Eigen::Vector3i& id_g) const
{
  Eigen::Vector3i id_l;
  id_l(0) = addr / (mp_.map_voxel_num_(1) * mp_.map_voxel_num_(2));
  id_l(1) = (addr - id_l(0) * mp_.map_voxel_num_(1) * mp_.map_voxel_num_(2)) / mp_.map_voxel_num_(2);
  id_l(2) = addr - id_l(0) * mp_.map_voxel_num_(1) * mp_.map_voxel_num_(2) -
            id_l(1) * mp_.map_voxel_num_(2);

  for (int i = 0; i < 3; ++i)
  {
    const int min_l = getLocalIndex(mp_.map_bound_min_idx_(i), i);
    int dist = id_l(i) - min_l;
    if (dist < 0)
      dist += mp_.map_voxel_num_(i);
    id_g(i) = mp_.map_bound_min_idx_(i) + dist;
  }
}

void GridMap::updateInflationLayer(const Eigen::Vector3i& id, int delta,
                                   const vector<Eigen::Vector3i>& offsets,
                                   std::vector<int>& cnt_buffer,
                                   std::vector<char>& flag_buffer,
                                   const std::vector<char>* ignore_mask)
{
  for (const auto& offset : offsets)
  {
    const Eigen::Vector3i inf_id = id + offset;
    if (!isInMap(inf_id))
      continue;

    const int addr = toAddress(inf_id);
    if (ignore_mask && (*ignore_mask)[addr])
      continue;

    cnt_buffer[addr] += delta;
    if (cnt_buffer[addr] < 0)
      cnt_buffer[addr] = 0;
    flag_buffer[addr] = cnt_buffer[addr] > 0 ? 1 : 0;
  }
}

void GridMap::updateInflation(const Eigen::Vector3i& id, int delta, const std::vector<char>* ignore_mask)
{
  updateInflationLayer(id, delta, md_.inflate_offsets_, md_.occupancy_buffer_inflate_cnt_,
                       md_.occupancy_buffer_inflate_, ignore_mask);
}

void GridMap::updateCollisionInflation(const Eigen::Vector3i& id, int delta, const std::vector<char>* ignore_mask)
{
  updateInflationLayer(id, delta, md_.inflate_offsets_, md_.collision_occupancy_buffer_inflate_cnt_,
                       md_.collision_occupancy_buffer_inflate_, ignore_mask);
}

void GridMap::applyOccupancyUpdate(const Eigen::Vector3i& id, double new_log_odds)
{
  if (!isInMap(id))
    return;

  const int addr = toAddress(id);
  const bool raw_was_occ = md_.occupancy_buffer_[addr] > mp_.min_occupancy_log_;
  const bool raw_now_occ = new_log_odds > mp_.min_occupancy_log_;
  md_.occupancy_buffer_[addr] = new_log_odds;
  if (raw_was_occ != raw_now_occ)
    updateInflation(id, raw_now_occ ? 1 : -1);

  const bool walkable =
      terrain_ &&
      terrain_->isWalkableVoxel(
          id,
          makeTerrainGeometry(mp_),
          node_->now().seconds());
  const bool collision_now = raw_now_occ && !walkable;
  if (md_.collision_occupancy_buffer_[addr] != static_cast<char>(collision_now))
  {
    updateCollisionInflation(id, collision_now ? 1 : -1);
    md_.collision_occupancy_buffer_[addr] = collision_now ? 1 : 0;
  }
}

void GridMap::resetCellByAddress(int addr)
{
  Eigen::Vector3i id_g;
  hashIdToGlobalIndex(addr, id_g);
  if (md_.occupancy_buffer_[addr] > mp_.min_occupancy_log_)
    updateInflation(id_g, -1);
  if (md_.collision_occupancy_buffer_[addr] != 0)
    updateCollisionInflation(id_g, -1);

  md_.occupancy_buffer_[addr] = mp_.clamp_min_log_ - mp_.unknown_flag_;
  md_.collision_occupancy_buffer_[addr] = 0;
  md_.count_hit_[addr] = 0;
  md_.count_hit_and_miss_[addr] = 0;
  md_.flag_rayend_[addr] = -1;
  md_.flag_traverse_[addr] = -1;
}

void GridMap::resetCellByAddressForSliding(int addr, const std::vector<char>& clear_mask)
{
  Eigen::Vector3i id_g;
  hashIdToGlobalIndex(addr, id_g);
  if (md_.occupancy_buffer_[addr] > mp_.min_occupancy_log_)
    updateInflation(id_g, -1, &clear_mask);
  if (md_.collision_occupancy_buffer_[addr] != 0)
    updateCollisionInflation(id_g, -1, &clear_mask);
}

void GridMap::updateSlidingMap(const Eigen::Vector3d& center)
{
  if (!mp_.map_sliding_en_)
    return;

  Eigen::Vector3i new_origin_idx;
  posToIndex(center, new_origin_idx);
  const Eigen::Vector3i shift_num = new_origin_idx - mp_.map_origin_idx_;
  if (shift_num.cwiseAbs().maxCoeff() < mp_.map_sliding_thresh_vox_)
    return;
  if ((shift_num.cwiseAbs().array() >= mp_.map_voxel_num_.array()).any())
  {
    resetAllMapData();
    mp_.map_origin_idx_ = new_origin_idx;
    updateMapBoundaryFromIndex();
    md_.local_bound_min_ = mp_.map_bound_min_idx_;
    md_.local_bound_max_ = mp_.map_bound_max_idx_;
    return;
  }
  if (terrain_)
    terrain_->clearShiftedCells(shift_num, makeTerrainGeometry(mp_));

  sliding_clear_addrs_.clear();

  auto add_clear_addr = [&](const Eigen::Vector3i& id_l) {
    const int addr = toAddressLocal(id_l);
    if (!sliding_clear_mask_[addr])
    {
      sliding_clear_mask_[addr] = 1;
      sliding_clear_addrs_.push_back(addr);
    }
  };

  for (int dim = 0; dim < 3; ++dim)
  {
    const int shift = shift_num(dim);
    if (shift == 0)
      continue;

    if (shift > 0)
    {
      for (int k = 0; k < shift; ++k)
      {
        const int clear_g = mp_.map_bound_min_idx_(dim) + k;
        const int clear_l = getLocalIndex(clear_g, dim);

        for (int a = 0; a < mp_.map_voxel_num_((dim + 1) % 3); ++a)
          for (int b = 0; b < mp_.map_voxel_num_((dim + 2) % 3); ++b)
          {
            Eigen::Vector3i id_l;
            id_l(dim) = clear_l;
            id_l((dim + 1) % 3) = a;
            id_l((dim + 2) % 3) = b;
            add_clear_addr(id_l);
          }
      }
    }
    else
    {
      for (int k = 0; k < -shift; ++k)
      {
        const int clear_g = mp_.map_bound_max_idx_(dim) - k;
        const int clear_l = getLocalIndex(clear_g, dim);

        for (int a = 0; a < mp_.map_voxel_num_((dim + 1) % 3); ++a)
          for (int b = 0; b < mp_.map_voxel_num_((dim + 2) % 3); ++b)
          {
            Eigen::Vector3i id_l;
            id_l(dim) = clear_l;
            id_l((dim + 1) % 3) = a;
            id_l((dim + 2) % 3) = b;
            add_clear_addr(id_l);
          }
      }
    }
  }

  for (int addr : sliding_clear_addrs_)
    resetCellByAddressForSliding(addr, sliding_clear_mask_);

  for (int addr : sliding_clear_addrs_)
  {
    md_.occupancy_buffer_[addr] = mp_.clamp_min_log_ - mp_.unknown_flag_;
    md_.collision_occupancy_buffer_[addr] = 0;
    md_.occupancy_buffer_inflate_cnt_[addr] = 0;
    md_.occupancy_buffer_inflate_[addr] = 0;
    md_.collision_occupancy_buffer_inflate_cnt_[addr] = 0;
    md_.collision_occupancy_buffer_inflate_[addr] = 0;
    md_.count_hit_[addr] = 0;
    md_.count_hit_and_miss_[addr] = 0;
    md_.flag_rayend_[addr] = -1;
    md_.flag_traverse_[addr] = -1;
    sliding_clear_mask_[addr] = 0;
  }

  mp_.map_origin_idx_ = new_origin_idx;
  updateMapBoundaryFromIndex();
  boundIndex(md_.local_bound_min_);
  boundIndex(md_.local_bound_max_);
}

void GridMap::resetBuffer()
{
  resetAllMapData();
  md_.local_bound_min_ = mp_.map_bound_min_idx_;
  md_.local_bound_max_ = mp_.map_bound_max_idx_;
}

void GridMap::resetBuffer(Eigen::Vector3d min_pos, Eigen::Vector3d max_pos)
{
  Eigen::Vector3i min_id, max_id;
  posToIndex(min_pos, min_id);
  posToIndex(max_pos, max_id);

  boundIndex(min_id);
  boundIndex(max_id);

  for (int x = min_id(0); x <= max_id(0); ++x)
    for (int y = min_id(1); y <= max_id(1); ++y)
    {
      for (int z = min_id(2); z <= max_id(2); ++z)
      {
        resetCellByAddress(toAddress(x, y, z));
      }
    }
}

int GridMap::setCacheOccupancy(Eigen::Vector3d pos, int occ)
{
  if (occ != 1 && occ != 0)
    return INVALID_IDX;

  Eigen::Vector3i id;
  posToIndex(pos, id);
  if (!isInMap(id))
    return INVALID_IDX;

  int idx_ctns = toAddress(id);

  md_.count_hit_and_miss_[idx_ctns] += 1;

  if (md_.count_hit_and_miss_[idx_ctns] == 1)
  {
    md_.cache_voxel_.push(id);
  }

  if (occ == 1)
    md_.count_hit_[idx_ctns] += 1;

  return idx_ctns;
}

void GridMap::projectDepthImage()
{
  md_.proj_points_cnt = 0;

  uint16_t *row_ptr;
  int cols = md_.depth_image_.cols;
  int rows = md_.depth_image_.rows;

  double depth;

  Eigen::Matrix3d sensor_r = md_.ray_q_.toRotationMatrix();

  if (!md_.has_first_depth_)
  {
    md_.has_first_depth_ = true;
    return;
  }

  Eigen::Vector3d pt_cur, pt_world;
  const double inv_factor = 1.0 / mp_.k_depth_scaling_factor_;

  for (int v = mp_.depth_filter_margin_; v < rows - mp_.depth_filter_margin_; v += mp_.skip_pixel_)
  {
    row_ptr = md_.depth_image_.ptr<uint16_t>(v) + mp_.depth_filter_margin_;

    for (int u = mp_.depth_filter_margin_; u < cols - mp_.depth_filter_margin_; u += mp_.skip_pixel_)
    {
      const uint16_t raw_depth = *row_ptr;
      depth = raw_depth * inv_factor;
      row_ptr = row_ptr + mp_.skip_pixel_;

      if (raw_depth == 0)
      {
        depth = mp_.max_ray_length_ + 0.1;
      }
      else if (depth < mp_.depth_filter_mindist_)
      {
        continue;
      }
      else if (depth > mp_.depth_filter_maxdist_)
      {
        depth = mp_.max_ray_length_ + 0.1;
      }

      // project to world frame
      pt_cur(0) = (u - mp_.cx_) * depth / mp_.fx_;
      pt_cur(1) = (v - mp_.cy_) * depth / mp_.fy_;
      pt_cur(2) = depth;

      pt_world = sensor_r * pt_cur + md_.ray_pos_;
      md_.proj_points_[md_.proj_points_cnt++] = pt_world;
    }
  }
}

void GridMap::raycastProcess()
{
  if (md_.proj_points_cnt == 0)
    return;

  updateSlidingMap(md_.ray_pos_);

  md_.raycast_num_ += 1;
  md_.last_raycast_time_ = node_->now().seconds();

  int vox_idx;
  double length;

  // bounding box of updated region
  double min_x = mp_.map_max_boundary_(0);
  double min_y = mp_.map_max_boundary_(1);
  double min_z = mp_.map_max_boundary_(2);

  double max_x = mp_.map_min_boundary_(0);
  double max_y = mp_.map_min_boundary_(1);
  double max_z = mp_.map_min_boundary_(2);

  RayCaster raycaster;
  Eigen::Vector3d half = Eigen::Vector3d(0.5, 0.5, 0.5);
  Eigen::Vector3d ray_pt, pt_w;

  for (int i = 0; i < md_.proj_points_cnt; ++i)
  {
    pt_w = md_.proj_points_[i];

    // set flag for projected point

    if (!isInMap(pt_w))
    {
      pt_w = closetPointInMap(pt_w, md_.ray_pos_);

      length = (pt_w - md_.ray_pos_).norm();
      if (length > mp_.max_ray_length_)
      {
        pt_w = (pt_w - md_.ray_pos_) / length * mp_.max_ray_length_ + md_.ray_pos_;
      }
      vox_idx = setCacheOccupancy(pt_w, 0);
    }
    else
    {
      length = (pt_w - md_.ray_pos_).norm();

      if (length > mp_.max_ray_length_)
      {
        pt_w = (pt_w - md_.ray_pos_) / length * mp_.max_ray_length_ + md_.ray_pos_;
        vox_idx = setCacheOccupancy(pt_w, 0);
      }
      else
      {
        vox_idx = setCacheOccupancy(pt_w, 1);
      }
    }

    max_x = max(max_x, pt_w(0));
    max_y = max(max_y, pt_w(1));
    max_z = max(max_z, pt_w(2));

    min_x = min(min_x, pt_w(0));
    min_y = min(min_y, pt_w(1));
    min_z = min(min_z, pt_w(2));

    // raycasting between ray origin and point

    if (vox_idx != INVALID_IDX)
    {
      if (md_.flag_rayend_[vox_idx] == md_.raycast_num_)
      {
        continue;
      }
      else
      {
        md_.flag_rayend_[vox_idx] = md_.raycast_num_;
      }
    }

    raycaster.setInput(pt_w / mp_.resolution_, md_.ray_pos_ / mp_.resolution_);

    while (raycaster.step(ray_pt))
    {
      Eigen::Vector3d tmp = (ray_pt + half) * mp_.resolution_;
      length = (tmp - md_.ray_pos_).norm();

      vox_idx = setCacheOccupancy(tmp, 0);

      if (vox_idx != INVALID_IDX)
      {
        if (md_.flag_traverse_[vox_idx] == md_.raycast_num_)
        {
          break;
        }
        else
        {
          md_.flag_traverse_[vox_idx] = md_.raycast_num_;
        }
      }
    }
  }

  min_x = min(min_x, md_.ray_pos_(0));
  min_y = min(min_y, md_.ray_pos_(1));
  min_z = min(min_z, md_.ray_pos_(2));

  max_x = max(max_x, md_.ray_pos_(0));
  max_y = max(max_y, md_.ray_pos_(1));
  max_z = max(max_z, md_.ray_pos_(2));
  max_z = max(max_z, mp_.ground_height_);

  posToIndex(Eigen::Vector3d(max_x, max_y, max_z), md_.local_bound_max_);
  posToIndex(Eigen::Vector3d(min_x, min_y, min_z), md_.local_bound_min_);
  boundIndex(md_.local_bound_min_);
  boundIndex(md_.local_bound_max_);
  // update occupancy cached in queue
  Eigen::Vector3d local_range_min = md_.ray_pos_ - mp_.local_update_range_;
  Eigen::Vector3d local_range_max = md_.ray_pos_ + mp_.local_update_range_;

  Eigen::Vector3i min_id, max_id;
  posToIndex(local_range_min, min_id);
  posToIndex(local_range_max, max_id);
  boundIndex(min_id);
  boundIndex(max_id);


  const double hit_time = node_->now().seconds();

  while (!md_.cache_voxel_.empty())
  {

    Eigen::Vector3i idx = md_.cache_voxel_.front();
    int idx_ctns = toAddress(idx);
    md_.cache_voxel_.pop();

    if (md_.count_hit_[idx_ctns] > 0)
      last_hit_time_global_[voxelKey(idx)] = hit_time;

    double log_odds_update =
        md_.count_hit_[idx_ctns] >= md_.count_hit_and_miss_[idx_ctns] - md_.count_hit_[idx_ctns] ? mp_.prob_hit_log_ : mp_.prob_miss_log_;

    md_.count_hit_[idx_ctns] = md_.count_hit_and_miss_[idx_ctns] = 0;

    if (log_odds_update >= 0 && md_.occupancy_buffer_[idx_ctns] >= mp_.clamp_max_log_)
    {
      // Re-apply a saturated hit so a voxel newly classified as walkable
      // terrain can still be removed from the collision copy.
      applyOccupancyUpdate(idx, mp_.clamp_max_log_);
      continue;
    }
    else if (log_odds_update <= 0 && md_.occupancy_buffer_[idx_ctns] <= mp_.clamp_min_log_)
    {
      applyOccupancyUpdate(idx, mp_.clamp_min_log_);
      continue;
    }

    bool in_local = idx(0) >= min_id(0) && idx(0) <= max_id(0) && idx(1) >= min_id(1) &&
                    idx(1) <= max_id(1) && idx(2) >= min_id(2) && idx(2) <= max_id(2);
    if (!in_local)
    {
      applyOccupancyUpdate(idx, mp_.clamp_min_log_);
    }

    const double new_log_odds =
        std::min(std::max(md_.occupancy_buffer_[idx_ctns] + log_odds_update, mp_.clamp_min_log_),
                 mp_.clamp_max_log_);
    applyOccupancyUpdate(idx, new_log_odds);
  }
}

Eigen::Vector3d GridMap::closetPointInMap(const Eigen::Vector3d &pt, const Eigen::Vector3d &ray_pos)
{
  Eigen::Vector3d diff = pt - ray_pos;
  Eigen::Vector3d max_tc = mp_.map_max_boundary_ - ray_pos;
  Eigen::Vector3d min_tc = mp_.map_min_boundary_ - ray_pos;

  double min_t = 1000000;

  for (int i = 0; i < 3; ++i)
  {
    if (fabs(diff[i]) > 0)
    {

      double t1 = max_tc[i] / diff[i];
      if (t1 > 0 && t1 < min_t)
        min_t = t1;

      double t2 = min_tc[i] / diff[i];
      if (t2 > 0 && t2 < min_t)
        min_t = t2;
    }
  }

  return ray_pos + (min_t - 1e-3) * diff;
}

void GridMap::visCallback()
{
  publishMapClouds();
  publishSlidingMapFrame();
  publishSlidingMapBBox();
  publishDepthCloud();
}

void GridMap::updateOccupancyCallback()
{
  if (!md_.occ_need_update_)
    return;

  if (!md_.use_cloud_update_)
    projectDepthImage();
  raycastProcess();

  md_.occ_need_update_ = false;
  md_.use_cloud_update_ = false;
}

void GridMap::decayOccupancyCallback()
{
  if (!mp_.obstacle_decay_en_)
    return;

  const double now = node_->now().seconds();
  if (!std::isfinite(now) || now <= 0.0)
    return;
  if (md_.last_raycast_time_ <= 0.0 ||
      now - md_.last_raycast_time_ > 2.0 * mp_.obstacle_decay_time_)
    return;

  const double cutoff = now - mp_.obstacle_decay_time_;
  const double prune_cutoff = now - std::max(10.0, 10.0 * mp_.obstacle_decay_time_);
  for (auto it = last_hit_time_global_.begin(); it != last_hit_time_global_.end();)
  {
    const Eigen::Vector3i id_g = voxelIdFromKey(it->first);
    if (it->second < prune_cutoff || !isInMap(id_g))
    {
      it = last_hit_time_global_.erase(it);
      continue;
    }

    if (it->second > cutoff)
    {
      ++it;
      continue;
    }

    if (md_.occupancy_buffer_[toAddress(id_g)] > mp_.min_occupancy_log_)
      applyOccupancyUpdate(id_g, mp_.clamp_min_log_);
    it = last_hit_time_global_.erase(it);
  }
}

void GridMap::depthPoseCallback(sensor_msgs::msg::Image::ConstSharedPtr img,
                                nav_msgs::msg::Odometry::ConstSharedPtr pose)
{
  if (mp_.sensor_type_ != "depth")
    return;

  /* get depth image */
  cv_bridge::CvImagePtr cv_ptr;
  cv_ptr = cv_bridge::toCvCopy(img, img->encoding);

  if (img->encoding == sensor_msgs::image_encodings::TYPE_32FC1)
  {
    (cv_ptr->image).convertTo(cv_ptr->image, CV_16UC1, mp_.k_depth_scaling_factor_);
  }
  cv_ptr->image.copyTo(md_.depth_image_);

  /* get pose */
  const geometry_msgs::msg::Pose &sensor_pose = pose->pose.pose;
  Eigen::Quaterniond ray_q(sensor_pose.orientation.w, sensor_pose.orientation.x,
                           sensor_pose.orientation.y, sensor_pose.orientation.z);
  if (ray_q.norm() < 1e-6)
    return;
  ray_q.normalize();

  Eigen::Vector3d ray_pos(sensor_pose.position.x, sensor_pose.position.y, sensor_pose.position.z);
  if (mp_.need_extrinsic_)
  {
    const Eigen::Matrix3d pose_r = ray_q.toRotationMatrix();
    ray_pos += pose_r * mp_.depth_extrinsic_.block<3, 1>(0, 3);
    ray_q = Eigen::Quaterniond(pose_r * mp_.depth_extrinsic_.block<3, 3>(0, 0));
    ray_q.normalize();
  }

  nav_msgs::msg::Odometry extrinsic_pose = *pose;
  extrinsic_pose.pose.pose.position.x = ray_pos.x();
  extrinsic_pose.pose.pose.position.y = ray_pos.y();
  extrinsic_pose.pose.pose.position.z = ray_pos.z();
  extrinsic_pose.pose.pose.orientation.x = ray_q.x();
  extrinsic_pose.pose.pose.orientation.y = ray_q.y();
  extrinsic_pose.pose.pose.orientation.z = ray_q.z();
  extrinsic_pose.pose.pose.orientation.w = ray_q.w();
  extrinsic_pose.child_frame_id =
      pose->child_frame_id.empty() ? "sensor_extrinsic" : pose->child_frame_id + "_extrinsic";
  extrinsic_pose_pub_->publish(extrinsic_pose);

  md_.ray_pos_ = ray_pos;
  md_.ray_q_ = ray_q;
  md_.use_cloud_update_ = false;
  updateSlidingMap(md_.ray_pos_);
  if (isInMap(md_.ray_pos_))
  {
    md_.has_ray_pose_ = true;
    md_.occ_need_update_ = true;
  }
  else
  {
    md_.occ_need_update_ = false;
  }
}

void GridMap::sensorPoseCallback(nav_msgs::msg::Odometry::ConstSharedPtr pose_msg)
{
  if (mp_.sensor_type_ != "lidar")
    return;

  const geometry_msgs::msg::Pose &sensor_pose = pose_msg->pose.pose;
  Eigen::Quaterniond ray_q(sensor_pose.orientation.w, sensor_pose.orientation.x,
                           sensor_pose.orientation.y, sensor_pose.orientation.z);
  if (ray_q.norm() < 1e-6)
    return;
  ray_q.normalize();

  Eigen::Vector3d ray_pos(sensor_pose.position.x, sensor_pose.position.y, sensor_pose.position.z);
  if (mp_.need_extrinsic_)
  {
    const Eigen::Matrix3d pose_r = ray_q.toRotationMatrix();
    ray_pos += pose_r * mp_.lidar_extrinsic_.block<3, 1>(0, 3);
    ray_q = Eigen::Quaterniond(pose_r * mp_.lidar_extrinsic_.block<3, 3>(0, 0));
    ray_q.normalize();
  }
  if (!std::isfinite(ray_pos.x()) || !std::isfinite(ray_pos.y()) || !std::isfinite(ray_pos.z()))
    return;

  md_.ray_pos_ = ray_pos;
  md_.ray_q_ = ray_q;
  md_.has_ray_pose_ = true;
  updateSlidingMap(md_.ray_pos_);
}

void GridMap::slidingMapFrameCallback(nav_msgs::msg::Odometry::ConstSharedPtr pose)
{
  const geometry_msgs::msg::Point &pos = pose->pose.pose.position;
  md_.sliding_map_frame_pos_ = Eigen::Vector3d(pos.x, pos.y, pos.z);
}

void GridMap::cloudCallback(sensor_msgs::msg::PointCloud2::ConstSharedPtr img)
{
  if (mp_.sensor_type_ != "lidar")
    return;

  if (!md_.has_ray_pose_)
  {
    RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
                         "[GridMap] no sensor_pose received for lidar cloud update");
    return;
  }

  pcl::PointCloud<pcl::PointXYZ> latest_cloud;
  pcl::fromROSMsg(*img, latest_cloud);
  if (latest_cloud.empty())
    return;

  const Eigen::Matrix3d sensor_r = md_.ray_q_.toRotationMatrix();
  const Eigen::Vector3d ray_pos = md_.ray_pos_;
  if (!std::isfinite(ray_pos.x()) || !std::isfinite(ray_pos.y()) || !std::isfinite(ray_pos.z()))
    return;

  updateSlidingMap(ray_pos);
  updateTerrainSupport(latest_cloud, sensor_r, ray_pos);

  md_.proj_points_cnt = 0;

  for (const auto &pt : latest_cloud.points)
  {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
      continue;

    Eigen::Vector3d pt_world;
    if (mp_.cloud_is_world_)
    {
      pt_world = Eigen::Vector3d(pt.x, pt.y, pt.z);
    }
    else
    {
      const Eigen::Vector3d pt_sensor(pt.x, pt.y, pt.z);
      pt_world = sensor_r * pt_sensor + ray_pos;
    }
    const Eigen::Vector3d devi = pt_world - ray_pos;
    const double ray_length = devi.norm();
    const bool in_local_range =
        fabs(devi(0)) <= mp_.local_update_range_(0) && fabs(devi(1)) <= mp_.local_update_range_(1) &&
        fabs(devi(2)) <= mp_.local_update_range_(2);
    if (!in_local_range && ray_length <= mp_.max_ray_length_)
      continue;

    if (md_.proj_points_cnt >= static_cast<int>(md_.proj_points_.size()))
      md_.proj_points_.push_back(pt_world);
    else
      md_.proj_points_[md_.proj_points_cnt] = pt_world;

    md_.proj_points_cnt++;
  }

  if (md_.proj_points_cnt == 0)
    return;

  md_.use_cloud_update_ = true;
  md_.occ_need_update_ = true;
}

void GridMap::publishMapClouds()
{
  const bool publish_occupancy = map_pub_->get_subscription_count() != 0;
  const bool publish_inflated = map_inf_pub_->get_subscription_count() != 0;
  if (!publish_occupancy && !publish_inflated)
    return;

  occupancy_cloud_buffer_.clear();
  inflate_cloud_buffer_.clear();
  const double body_z = md_.sliding_map_frame_pos_.z();
  const double body_height = terrain_ ? terrain_->bodyZ(0.0) : 0.0;
  const std::vector<char> &inflate_buffer = md_.occupancy_buffer_inflate_;

  visitMappedVoxels(
      mp_, md_, [&](int x, int y, int z, int address) {
        const bool occupied =
            publish_occupancy &&
            md_.occupancy_buffer_[address] >= mp_.min_occupancy_log_;
        const bool inflated =
            publish_inflated && inflate_buffer[address] != 0;
        if (!occupied && !inflated)
          return;
        const double world_z = (z + 0.5) * mp_.resolution_;
        const float world_x =
            static_cast<float>((x + 0.5) * mp_.resolution_);
        const float world_y =
            static_cast<float>((y + 0.5) * mp_.resolution_);
        const float z_value = static_cast<float>(world_z);
        const float intensity =
            relativeHeightIntensity(world_z, body_z, body_height);
        if (occupied)
          appendPoint(
              occupancy_cloud_buffer_,
              world_x, world_y, z_value, intensity);
        if (inflated)
          appendPoint(
              inflate_cloud_buffer_,
              world_x, world_y, z_value, intensity);
      });

  const rclcpp::Time stamp = node_->now();
  if (publish_occupancy)
  {
    fillCompactPointCloud(
        occupancy_cloud_buffer_, mp_.frame_id_, stamp,
        occupancy_cloud_msg_);
    map_pub_->publish(occupancy_cloud_msg_);
  }
  if (publish_inflated)
  {
    fillCompactPointCloud(
        inflate_cloud_buffer_, mp_.frame_id_, stamp,
        inflate_cloud_msg_);
    map_inf_pub_->publish(inflate_cloud_msg_);
  }
}

void GridMap::publishSlidingMapFrame()
{
  if (mp_.sliding_map_frame_id_.empty())
    return;

  geometry_msgs::msg::TransformStamped transform;
  transform.header.stamp = node_->now();
  transform.header.frame_id = mp_.frame_id_;
  transform.child_frame_id = mp_.sliding_map_frame_id_;
  transform.transform.translation.x = md_.sliding_map_frame_pos_.x();
  transform.transform.translation.y = md_.sliding_map_frame_pos_.y();
  transform.transform.translation.z = md_.sliding_map_frame_pos_.z();
  transform.transform.rotation.w = 1.0;
  tf_broadcaster_->sendTransform(transform);
}

void GridMap::publishSlidingMapBBox()
{
  if (sliding_map_bbox_pub_->get_subscription_count() == 0)
    return;

  visualization_msgs::msg::Marker marker;
  marker.header.frame_id = mp_.frame_id_;
  marker.header.stamp = node_->now();
  marker.ns = "sliding_map";
  marker.id = 0;
  marker.type = visualization_msgs::msg::Marker::LINE_LIST;
  marker.action = visualization_msgs::msg::Marker::ADD;
  marker.pose.orientation.w = 1.0;
  marker.scale.x = 0.04;
  marker.color.r = 0.0;
  marker.color.g = 0.8;
  marker.color.b = 1.0;
  marker.color.a = 1.0;

  const Eigen::Vector3d& min_pt = mp_.map_min_boundary_;
  const Eigen::Vector3d& max_pt = mp_.map_max_boundary_;
  Eigen::Vector3d corners[8] = {
      {min_pt.x(), min_pt.y(), min_pt.z()},
      {max_pt.x(), min_pt.y(), min_pt.z()},
      {max_pt.x(), max_pt.y(), min_pt.z()},
      {min_pt.x(), max_pt.y(), min_pt.z()},
      {min_pt.x(), min_pt.y(), max_pt.z()},
      {max_pt.x(), min_pt.y(), max_pt.z()},
      {max_pt.x(), max_pt.y(), max_pt.z()},
      {min_pt.x(), max_pt.y(), max_pt.z()},
  };

  auto pushPoint = [&](const Eigen::Vector3d& p) {
    geometry_msgs::msg::Point point;
    point.x = p.x();
    point.y = p.y();
    point.z = p.z();
    marker.points.push_back(point);
  };

  const int edges[12][2] = {
      {0, 1}, {1, 2}, {2, 3}, {3, 0},
      {4, 5}, {5, 6}, {6, 7}, {7, 4},
      {0, 4}, {1, 5}, {2, 6}, {3, 7},
  };

  for (const auto& edge : edges)
  {
    pushPoint(corners[edge[0]]);
    pushPoint(corners[edge[1]]);
  }

  sliding_map_bbox_pub_->publish(marker);
}

bool GridMap::odomValid() { return md_.has_ray_pose_; }

bool GridMap::hasDepthObservation() { return md_.has_first_depth_; }

Eigen::Vector3d GridMap::getOrigin() { return mp_.map_origin_; }

void GridMap::getRegion(Eigen::Vector3d &ori, Eigen::Vector3d &size)
{
  ori = mp_.map_origin_, size = mp_.map_size_;
}

// GridMap

void GridMap::publishDepthCloud()
{
  if (depth_cloud_pub_->get_subscription_count() == 0)
    return;

  if (md_.proj_points_cnt == 0)
    return;

  pcl::PointCloud<pcl::PointXYZ> cloud;
  pcl::PointXYZ pt;

  for (int i = 0; i < md_.proj_points_cnt; ++i)
  {
    pt.x = md_.proj_points_[i](0);
    pt.y = md_.proj_points_[i](1);
    pt.z = md_.proj_points_[i](2);
    cloud.push_back(pt);
  }

  cloud.width = cloud.points.size();
  cloud.height = 1;
  cloud.is_dense = true;
  cloud.header.frame_id = mp_.frame_id_;

  sensor_msgs::msg::PointCloud2 cloud_msg;
  pcl::toROSMsg(cloud, cloud_msg);
  cloud_msg.header.stamp = node_->now();
  depth_cloud_pub_->publish(cloud_msg);
}
