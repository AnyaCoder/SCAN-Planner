#include <chrono>
#include <cmath>
#include <limits>
#include <thread>

#include <gtest/gtest.h>
#include <pcl_conversions/pcl_conversions.h>
#include <plan_env/grid_map.h>
#include <sensor_msgs/point_cloud2_iterator.hpp>

using namespace std::chrono_literals;

class CollisionFootprintTest : public ::testing::Test
{
protected:
  static void SetUpTestCase() { rclcpp::init(0, nullptr); }
  static void TearDownTestCase() { rclcpp::shutdown(); }

  void SetUp() override
  {
    rclcpp::NodeOptions options;
    options.parameter_overrides({
        {"grid_map.resolution", 0.05},
        {"grid_map.sliding_map_size_x", 4.0},
        {"grid_map.sliding_map_size_y", 4.0},
        {"grid_map.sliding_map_size_z", 3.0},
        {"grid_map.map_sliding_en", true},
        {"grid_map.map_sliding_thresh", 0.2},
        {"grid_map.obstacle_decay_en", false},
        {"grid_map.max_ray_length", 5.0},
        {"grid_map.double_cylinder_radius", 0.215},
        {"grid_map.double_cylinder_offset", 0.20},
        {"grid_map.obstacles_inflation_z_up", 0.1},
        {"grid_map.obstacles_inflation_z_down", 0.4},
        {"grid_map.skip_pixel", 2},
        {"grid_map.p_hit", 0.85},
        {"grid_map.p_miss", 0.30},
        {"grid_map.p_min", 0.12},
        {"grid_map.p_max", 0.98},
        {"grid_map.p_occ", 0.80},
    });
    node_ = std::make_shared<rclcpp::Node>("map", "/collision_footprint_test", options);
    map_ = std::make_unique<GridMap>();
    map_->initMap(node_.get());
    pose_pub_ = node_->create_publisher<nav_msgs::msg::Odometry>(
        "body_pose", rclcpp::SensorDataQoS());
    sensor_pose_pub_ = node_->create_publisher<nav_msgs::msg::Odometry>(
        "sensor_pose", rclcpp::SensorDataQoS());
    cloud_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>(
        "cloud", rclcpp::SensorDataQoS());
    cloud_sub_ = node_->create_subscription<sensor_msgs::msg::PointCloud2>(
        "grid_map/occupancy_inflate", rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud) { cloud_ = cloud; });
    surface_sub_ = node_->create_subscription<sensor_msgs::msg::PointCloud2>(
        "grid_map/occupancy", rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud) { surface_cloud_ = cloud; });
    executor_.add_node(node_);
    setHeading(0.0);
  }

  void TearDown() override
  {
    if (node_) executor_.remove_node(node_);
    cloud_sub_.reset();
    surface_sub_.reset();
    surface_cloud_.reset();
    cloud_pub_.reset();
    sensor_pose_pub_.reset();
    pose_pub_.reset();
    map_.reset();
    node_.reset();
  }

  void setHeading(double yaw)
  {
    nav_msgs::msg::Odometry pose;
    pose.pose.pose.position.x = robot_.x();
    pose.pose.pose.position.y = robot_.y();
    pose.pose.pose.position.z = robot_.z();
    pose.pose.pose.orientation.z = std::sin(yaw / 2.0);
    pose.pose.pose.orientation.w = std::cos(yaw / 2.0);
    const auto deadline = std::chrono::steady_clock::now() + 150ms;
    do
    {
      pose_pub_->publish(pose);
      executor_.spin_some();
      std::this_thread::sleep_for(5ms);
    } while (std::chrono::steady_clock::now() < deadline);
  }

  void publishPose(
      const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr& publisher,
      const Eigen::Vector3d& position)
  {
    nav_msgs::msg::Odometry pose;
    pose.pose.pose.position.x = position.x();
    pose.pose.pose.position.y = position.y();
    pose.pose.pose.position.z = position.z();
    pose.pose.pose.orientation.w = 1.0;
    for (int i = 0; i < 4; ++i)
    {
      publisher->publish(pose);
      executor_.spin_some();
      std::this_thread::sleep_for(5ms);
    }
  }

  void publishWorldCloud(const pcl::PointCloud<pcl::PointXYZ>& cloud)
  {
    sensor_msgs::msg::PointCloud2 message;
    pcl::toROSMsg(cloud, message);
    message.header.frame_id = "map";
    cloud_pub_->publish(message);
    for (int i = 0; i < 8; ++i)
    {
      executor_.spin_some();
      std::this_thread::sleep_for(5ms);
    }
  }

  void prepareTerrainPose(double body_z = 0.0, double sensor_z = 1.0)
  {
    publishPose(pose_pub_, Eigen::Vector3d(0.0, 0.0, body_z));
    publishPose(sensor_pose_pub_, Eigen::Vector3d(0.0, 0.0, sensor_z));
  }

  bool waitForCloud(
      const sensor_msgs::msg::PointCloud2::ConstSharedPtr& cloud,
      std::chrono::milliseconds timeout = 2s)
  {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while ((!cloud || cloud->width == 0) &&
           std::chrono::steady_clock::now() < deadline)
    {
      executor_.spin_some();
      std::this_thread::sleep_for(5ms);
    }
    return cloud && cloud->width > 0;
  }

  bool waitForTerrainBodyZ(
      double x, double y, double& body_z,
      std::chrono::milliseconds timeout = 1s)
  {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!map_->getTerrainBodyZ({x, y}, body_z) &&
           std::chrono::steady_clock::now() < deadline)
    {
      executor_.spin_some();
      std::this_thread::sleep_for(5ms);
    }
    return map_->getTerrainBodyZ({x, y}, body_z);
  }

  static bool cloudContains(
      const sensor_msgs::msg::PointCloud2& cloud,
      const Eigen::Vector3d& target)
  {
    sensor_msgs::PointCloud2ConstIterator<float> x(cloud, "x");
    sensor_msgs::PointCloud2ConstIterator<float> y(cloud, "y");
    sensor_msgs::PointCloud2ConstIterator<float> z(cloud, "z");
    for (; x != x.end(); ++x, ++y, ++z)
    {
      if ((Eigen::Vector3d(*x, *y, *z) - target).norm() < 1e-5)
        return true;
    }
    return false;
  }

  rclcpp::Node::SharedPtr node_;
  std::unique_ptr<GridMap> map_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pose_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr sensor_pose_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr surface_sub_;
  sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud_;
  sensor_msgs::msg::PointCloud2::ConstSharedPtr surface_cloud_;
  const Eigen::Vector3d robot_{0.025, 0.025, 1.025};
};

TEST_F(CollisionFootprintTest, CylinderCentersAndSidesStayBlockedAtEveryHeading)
{
  for (double yaw : {0.0, M_PI / 4.0, M_PI / 2.0, M_PI})
  {
    const Eigen::Vector3d center = robot_ +
        0.20 * Eigen::Vector3d(std::cos(yaw), std::sin(yaw), 0.0);
    map_->setOccupancy(center);
    EXPECT_EQ(map_->getInflateOccupancy(robot_, yaw), 1) << "yaw=" << yaw;
    map_->setOccupancy(center, 0.0);
  }
  EXPECT_EQ(map_->getInflateOccupancy({1.025, 0.025, 1.025}, 0.0), 0);

  map_->setOccupancy({0.225, 0.175, 1.025});
  EXPECT_EQ(map_->getInflateOccupancy(robot_, 0.0), 1);
  setHeading(M_PI / 2.0);
  EXPECT_EQ(map_->getInflateOccupancy(robot_, 0.0), 1);
}

TEST_F(CollisionFootprintTest, RawFootprintQueryDoesNotUseInflatedBuffer)
{
  const Eigen::Vector3d front_center = robot_ +
      0.20 * Eigen::Vector3d(1.0, 0.0, 0.0);
  map_->setOccupancy(front_center);
  EXPECT_EQ(map_->getRawFootprintOccupancy(robot_, 0.0), 1);
  map_->setOccupancy(front_center, 0.0);
  EXPECT_EQ(map_->getRawFootprintOccupancy(robot_, 0.0), 0);
}

TEST_F(CollisionFootprintTest, PublishedCloudUsesFixedInflationRadius)
{
  map_->setOccupancy({0.825, 0.025, 1.025});
  map_->setOccupancy({-0.775, 0.025, 1.025});
  const Eigen::Vector3d forward_side(0.925, 0.125, 1.025);
  const Eigen::Vector3d rear_side(-0.675, 0.125, 1.025);
  EXPECT_EQ(map_->getInflateOccupancy(forward_side, 0.0), 1);
  EXPECT_EQ(map_->getInflateOccupancy(rear_side, 0.0), 1);

  cloud_.reset();
  ASSERT_TRUE(waitForCloud(cloud_));
  EXPECT_EQ(cloud_->point_step, 16U);
  ASSERT_EQ(cloud_->fields.size(), 4U);
  EXPECT_EQ(cloud_->fields[3].name, "intensity");
  EXPECT_EQ(cloud_->fields[3].offset, 12U);
  EXPECT_TRUE(cloudContains(*cloud_, forward_side));
  EXPECT_TRUE(cloudContains(*cloud_, rear_side));
  EXPECT_TRUE(cloudContains(*cloud_, {0.825, 0.025, 1.025}));
}

TEST_F(CollisionFootprintTest, DisplayIntensityFollowsCurrentSupportHeight)
{
  const Eigen::Vector3d support_voxel(0.025, 0.025, 0.025);
  const Eigen::Vector3d raised_voxel(0.025, 0.025, 0.225);
  map_->setOccupancy(support_voxel);
  map_->setOccupancy(raised_voxel);

  const auto find_intensity = [&](const sensor_msgs::msg::PointCloud2& cloud,
                                  const Eigen::Vector3d& target)
      -> float {
    sensor_msgs::PointCloud2ConstIterator<float> x(cloud, "x");
    sensor_msgs::PointCloud2ConstIterator<float> y(cloud, "y");
    sensor_msgs::PointCloud2ConstIterator<float> z(cloud, "z");
    sensor_msgs::PointCloud2ConstIterator<float> intensity(
        cloud, "intensity");
    for (; x != x.end(); ++x, ++y, ++z, ++intensity)
    {
      if ((Eigen::Vector3d(*x, *y, *z) - target).norm() < 1e-5)
        return *intensity;
    }
    return std::numeric_limits<float>::quiet_NaN();
  };

  publishPose(pose_pub_, Eigen::Vector3d(0.0, 0.0, 0.425));
  cloud_.reset();
  ASSERT_TRUE(waitForCloud(cloud_));
  EXPECT_NEAR(find_intensity(*cloud_, support_voxel), 0.4, 1e-4);
  EXPECT_NEAR(find_intensity(*cloud_, raised_voxel), 0.6, 1e-4);

  publishPose(pose_pub_, Eigen::Vector3d(0.0, 0.0, 0.625));
  cloud_.reset();
  ASSERT_TRUE(waitForCloud(cloud_));
  EXPECT_NEAR(find_intensity(*cloud_, support_voxel), 0.2, 1e-4);
  EXPECT_NEAR(find_intensity(*cloud_, raised_voxel), 0.4, 1e-4);
}

TEST_F(CollisionFootprintTest, InflatedCloudPublishesAllScannedOccupancy)
{
  publishPose(sensor_pose_pub_, Eigen::Vector3d(0.0, 0.0, 1.025));
  const Eigen::Vector3d visible_obstacle(0.825, 0.025, 1.025);
  const Eigen::Vector3d lower_obstacle(0.825, 0.025, 0.525);
  map_->setOccupancy(visible_obstacle);
  map_->setOccupancy(lower_obstacle);

  cloud_.reset();
  ASSERT_TRUE(waitForCloud(cloud_));
  EXPECT_TRUE(cloudContains(*cloud_, visible_obstacle));
  EXPECT_TRUE(cloudContains(*cloud_, lower_obstacle));
}

TEST_F(CollisionFootprintTest, SurfaceCloudPublishesAllScannedOccupancy)
{
  prepareTerrainPose(1.025, 1.025);
  const Eigen::Vector3d visible_voxel(0.025, 0.025, 0.375);
  const Eigen::Vector3d lower_voxel(0.025, 0.025, 0.275);
  map_->setOccupancy(visible_voxel);
  map_->setOccupancy(lower_voxel);

  surface_cloud_.reset();
  ASSERT_TRUE(waitForCloud(surface_cloud_));
  EXPECT_TRUE(cloudContains(*surface_cloud_, visible_voxel));
  EXPECT_TRUE(cloudContains(*surface_cloud_, lower_voxel));
}

TEST_F(CollisionFootprintTest, TerrainSeparatesSurfaceAndBodyHeight)
{
  prepareTerrainPose();

  pcl::PointCloud<pcl::PointXYZ> cloud;
  for (double x = -1.5; x <= 1.5; x += 0.05)
    for (double y = -1.5; y <= 1.5; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.40f));
  for (double y = -0.50; y <= 0.50; y += 0.05)
    cloud.push_back(pcl::PointXYZ(-1.10f, y, -0.20f));
  publishWorldCloud(cloud);

  double surface_z = 0.0;
  double body_z = 0.0;
  ASSERT_TRUE(waitForTerrainBodyZ(-1.10, 0.0, body_z));
  ASSERT_TRUE(map_->getTerrainSurfaceZ({0.0, 0.0}, surface_z));
  ASSERT_TRUE(map_->getTerrainBodyZ({0.0, 0.0}, body_z));
  EXPECT_NEAR(surface_z, -0.40, 1e-3);
  EXPECT_NEAR(body_z, 0.0, 1e-3);
  ASSERT_TRUE(map_->getTerrainSurfaceZ({-1.10, 0.0}, surface_z));
  ASSERT_TRUE(map_->getTerrainBodyZ({-1.10, 0.0}, body_z));
  EXPECT_NEAR(surface_z, -0.20, 1e-3);
  EXPECT_NEAR(body_z, 0.20, 1e-3);
}

TEST_F(CollisionFootprintTest, TerrainAllowsTwentyCentimeterStepAndRejectsHigher)
{
  prepareTerrainPose();

  pcl::PointCloud<pcl::PointXYZ> cloud;
  for (double x = -1.5; x <= 1.5; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.40f));
  for (double y = -0.50; y <= 0.50; y += 0.05)
  {
    cloud.push_back(pcl::PointXYZ(-1.10f, y, -0.20f));
    cloud.push_back(pcl::PointXYZ(1.10f, y, -0.15f));
  }
  publishWorldCloud(cloud);

  double body_z = 0.0;
  ASSERT_TRUE(waitForTerrainBodyZ(-1.10, 0.0, body_z));
  ASSERT_TRUE(map_->getTerrainBodyZ({-1.10, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.20, 1e-3);
  EXPECT_FALSE(map_->getTerrainBodyZ({1.10, 0.0}, body_z));
  ASSERT_TRUE(map_->getObservedTerrainBodyZ({1.10, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.00, 1e-3);
}

TEST_F(CollisionFootprintTest, TerrainAcceptsStepWhenColumnIncludesLowerFloor)
{
  prepareTerrainPose();

  pcl::PointCloud<pcl::PointXYZ> cloud;
  for (double x = -1.50; x <= 1.50; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.42f));
  for (double x = 0.30; x <= 0.60; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.20f));
  publishWorldCloud(cloud);

  double body_z = 0.0;
  ASSERT_TRUE(waitForTerrainBodyZ(0.55, 0.0, body_z));
  ASSERT_TRUE(map_->getTerrainBodyZ({0.55, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.20, 1e-3);
}

TEST_F(CollisionFootprintTest, TerrainContinuesClimbingFromAnIntermediateTread)
{
  prepareTerrainPose(0.20, 1.20);

  pcl::PointCloud<pcl::PointXYZ> cloud;
  for (double x = -1.50; x <= 1.50; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.42f));
  for (double x = -0.20; x <= 0.20; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.20f));
  for (double x = 0.25; x <= 0.45; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, 0.00f));
  publishWorldCloud(cloud);

  double body_z = 0.0;
  ASSERT_TRUE(waitForTerrainBodyZ(0.35, 0.0, body_z));
  ASSERT_TRUE(map_->getTerrainBodyZ({0.35, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.40, 1e-3);
}

TEST_F(CollisionFootprintTest, TerrainRemovesWalkableStepsButKeepsTallColumns)
{
  prepareTerrainPose();

  pcl::PointCloud<pcl::PointXYZ> cloud;
  for (double x = -1.50; x <= 0.75; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.40f));
  for (double x = 0.30; x <= 0.60; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.20f));
  for (double z = -0.40; z <= 0.80; z += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(0.825f, y, z));
  publishWorldCloud(cloud);

  double body_z = 0.0;
  ASSERT_TRUE(waitForTerrainBodyZ(0.55, 0.0, body_z, 2s));
  ASSERT_TRUE(map_->getTerrainBodyZ({0.55, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.20, 1e-3);
  EXPECT_FALSE(map_->getTerrainBodyZ({0.825, 0.075}, body_z));

  const Eigen::Vector3d step_voxel(0.575, 0.075, -0.225);
  const Eigen::Vector3d wall_voxel(0.825, 0.075, -0.225);
  surface_cloud_.reset();
  cloud_.reset();
  map_->setOccupancy(step_voxel);
  map_->setOccupancy(wall_voxel);
  EXPECT_EQ(map_->getOccupancy(step_voxel), 0);
  EXPECT_EQ(map_->getOccupancy(wall_voxel), 1);
  EXPECT_EQ(
      map_->getInflateOccupancy({0.025, 0.025, 0.0}, 0.0), 0);
  EXPECT_EQ(
      map_->getInflateOccupancy(
          {0.925, 0.025, -0.225}, 0.0), 1);

  bool step_visible = false;
  bool wall_visible = false;
  bool step_inflate_visible = false;
  const auto display_deadline =
      std::chrono::steady_clock::now() + 2s;
  while ((!step_visible || !wall_visible || !step_inflate_visible) &&
         std::chrono::steady_clock::now() < display_deadline)
  {
    executor_.spin_some();
    if (surface_cloud_)
    {
      step_visible |= cloudContains(*surface_cloud_, step_voxel);
      wall_visible |= cloudContains(*surface_cloud_, wall_voxel);
    }
    if (cloud_)
      step_inflate_visible |= cloudContains(*cloud_, step_voxel);
    std::this_thread::sleep_for(5ms);
  }
  EXPECT_TRUE(step_visible);
  EXPECT_TRUE(wall_visible);
  EXPECT_TRUE(step_inflate_visible);
}

TEST_F(CollisionFootprintTest, TerrainChangeClearsExistingCollisionCopy)
{
  prepareTerrainPose();

  const Eigen::Vector3d step_voxel(0.575, 0.025, -0.225);
  map_->setOccupancy(step_voxel);
  EXPECT_EQ(map_->getOccupancy(step_voxel), 1);

  pcl::PointCloud<pcl::PointXYZ> cloud;
  for (double x = -1.50; x <= 0.75; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.40f));
  for (double x = 0.30; x <= 0.60; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.20f));
  publishWorldCloud(cloud);

  double body_z = 0.0;
  ASSERT_TRUE(waitForTerrainBodyZ(0.55, 0.025, body_z, 2s));
  ASSERT_TRUE(map_->getTerrainBodyZ({0.55, 0.025}, body_z));
  EXPECT_NEAR(body_z, 0.20, 1e-3);
  EXPECT_EQ(map_->getOccupancy(step_voxel), 0);
}

TEST_F(CollisionFootprintTest, TerrainConnectsAcrossRobotBlindZone)
{
  prepareTerrainPose();

  pcl::PointCloud<pcl::PointXYZ> cloud;
  for (double x = 0.55; x <= 1.00; x += 0.05)
    for (double y = -0.20; y <= 0.20; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.40f));
  publishWorldCloud(cloud);

  double body_z = 0.0;
  ASSERT_TRUE(waitForTerrainBodyZ(0.625, 0.025, body_z));
  ASSERT_TRUE(map_->getTerrainBodyZ({0.625, 0.025}, body_z));
  EXPECT_NEAR(body_z, 0.0, 1e-3);
}

TEST_F(CollisionFootprintTest, TerrainRecursivelyTraversesStepsUntilLimit)
{
  prepareTerrainPose();

  pcl::PointCloud<pcl::PointXYZ> cloud;
  const auto add_strip = [&](double first_x, double last_x, float z) {
    for (double x = first_x; x <= last_x + 1e-6; x += 0.05)
      for (double y = -0.50; y <= 0.50; y += 0.05)
        cloud.push_back(pcl::PointXYZ(x, y, z));
  };
  add_strip(-1.50, 0.00, -0.40f);
  add_strip(0.05, 0.25, -0.20f);
  add_strip(0.30, 0.50, 0.00f);
  add_strip(0.55, 0.75, 0.20f);
  add_strip(0.80, 1.00, 0.45f);
  publishWorldCloud(cloud);

  double body_z = 0.0;
  ASSERT_TRUE(waitForTerrainBodyZ(0.15, 0.0, body_z));
  ASSERT_TRUE(map_->getTerrainBodyZ({0.15, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.20, 1e-3);
  ASSERT_TRUE(map_->getTerrainBodyZ({0.40, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.40, 1e-3);
  ASSERT_TRUE(map_->getTerrainBodyZ({0.65, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.60, 1e-3);
  EXPECT_FALSE(map_->getTerrainBodyZ({0.90, 0.0}, body_z));
}

TEST_F(CollisionFootprintTest, TerrainRecursivelyDescendsStepsUntilLimit)
{
  prepareTerrainPose(0.40, 1.40);

  pcl::PointCloud<pcl::PointXYZ> cloud;
  const auto add_strip = [&](double first_x, double last_x, float z) {
    for (double x = first_x; x <= last_x + 1e-6; x += 0.05)
      for (double y = -0.50; y <= 0.50; y += 0.05)
        cloud.push_back(pcl::PointXYZ(x, y, z));
  };
  add_strip(-1.50, 0.00, 0.00f);
  add_strip(0.05, 0.25, -0.20f);
  add_strip(0.30, 0.50, -0.40f);
  add_strip(0.55, 0.75, -0.60f);
  add_strip(0.80, 1.00, -0.85f);
  publishWorldCloud(cloud);

  double body_z = 0.0;
  ASSERT_TRUE(waitForTerrainBodyZ(0.15, 0.0, body_z));
  ASSERT_TRUE(map_->getTerrainBodyZ({0.15, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.20, 1e-3);
  ASSERT_TRUE(map_->getTerrainBodyZ({0.40, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.00, 1e-3);
  ASSERT_TRUE(map_->getTerrainBodyZ({0.65, 0.0}, body_z));
  EXPECT_NEAR(body_z, -0.20, 1e-3);
  EXPECT_FALSE(map_->getTerrainBodyZ({0.90, 0.0}, body_z));
}

TEST_F(CollisionFootprintTest, TerrainBridgesOnlyNarrowUnknownGaps)
{
  prepareTerrainPose();

  pcl::PointCloud<pcl::PointXYZ> cloud;
  for (double y = -0.10; y <= 0.10; y += 0.05)
  {
    for (double x = -0.20; x <= 0.21; x += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.40f));
    for (double x = 0.30; x <= 0.41; x += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.40f));
    for (double x = 0.70; x <= 0.81; x += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.40f));
  }
  publishWorldCloud(cloud);

  double body_z = 0.0;
  ASSERT_TRUE(waitForTerrainBodyZ(0.35, 0.0, body_z));
  ASSERT_TRUE(map_->getTerrainBodyZ({0.35, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.0, 1e-3);
  ASSERT_TRUE(map_->getTerrainBodyZ({0.25, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.0, 1e-3);
  EXPECT_FALSE(map_->getTerrainBodyZ({0.75, 0.0}, body_z));
}

TEST_F(CollisionFootprintTest, TerrainPersistsAcrossSparseFramesThenExpires)
{
  prepareTerrainPose();

  pcl::PointCloud<pcl::PointXYZ> dense;
  for (double x = -1.5; x <= 1.5; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      dense.push_back(pcl::PointXYZ(x, y, -0.40f));
  for (double y = -0.50; y <= 0.50; y += 0.05)
    dense.push_back(pcl::PointXYZ(-1.10f, y, -0.20f));
  publishWorldCloud(dense);
  double body_z = 0.0;
  ASSERT_TRUE(map_->getTerrainBodyZ({-1.10, 0.0}, body_z));

  pcl::PointCloud<pcl::PointXYZ> sparse;
  sparse.push_back(pcl::PointXYZ(0.0f, 0.0f, -0.40f));
  publishWorldCloud(sparse);
  ASSERT_TRUE(map_->getTerrainBodyZ({-1.10, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.20, 1e-3);

  const auto deadline = std::chrono::steady_clock::now() + 1s;
  while (map_->getTerrainBodyZ({-1.10, 0.0}, body_z) &&
         std::chrono::steady_clock::now() < deadline)
  {
    executor_.spin_some();
    std::this_thread::sleep_for(10ms);
  }
  EXPECT_FALSE(map_->getTerrainBodyZ({-1.10, 0.0}, body_z));
}

TEST_F(CollisionFootprintTest, TerrainCacheFollowsSlidingMapShift)
{
  prepareTerrainPose();

  pcl::PointCloud<pcl::PointXYZ> cloud;
  for (double x = -1.95; x <= 1.5; x += 0.05)
    for (double y = -0.50; y <= 0.50; y += 0.05)
      cloud.push_back(pcl::PointXYZ(x, y, -0.40f));
  publishWorldCloud(cloud);
  double body_z = 0.0;
  ASSERT_TRUE(map_->getTerrainBodyZ({-1.10, 0.0}, body_z));

  publishPose(sensor_pose_pub_, Eigen::Vector3d(0.20, 0.0, 1.0));
  ASSERT_TRUE(map_->getTerrainBodyZ({-1.10, 0.0}, body_z));
  EXPECT_NEAR(body_z, 0.0, 1e-3);
  // The new +2.05 cell reuses the ring slot formerly occupied by -1.95.
  EXPECT_FALSE(map_->getTerrainBodyZ({2.05, 0.0}, body_z));
}
