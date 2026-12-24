#include <chrono>
#include <cmath>
#include <thread>

#include <gtest/gtest.h>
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
        {"grid_map.double_cylinder_radius", 0.18},
        {"grid_map.double_cylinder_offset", 0.18},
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
    cloud_sub_ = node_->create_subscription<sensor_msgs::msg::PointCloud2>(
        "grid_map/occupancy_inflate", rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud) { cloud_ = cloud; });
    executor_.add_node(node_);
    setHeading(0.0);
  }

  void TearDown() override
  {
    if (node_) executor_.remove_node(node_);
    cloud_sub_.reset();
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

  rclcpp::Node::SharedPtr node_;
  std::unique_ptr<GridMap> map_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pose_pub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud_;
  const Eigen::Vector3d robot_{0.025, 0.025, 1.025};
};

TEST_F(CollisionFootprintTest, CylinderCentersAndSidesStayBlockedAtEveryHeading)
{
  for (double yaw : {0.0, M_PI / 4.0, M_PI / 2.0, M_PI})
  {
    const Eigen::Vector3d center = robot_ +
        0.18 * Eigen::Vector3d(std::cos(yaw), std::sin(yaw), 0.0);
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
      0.18 * Eigen::Vector3d(1.0, 0.0, 0.0);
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
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while ((!cloud_ || cloud_->width == 0) && std::chrono::steady_clock::now() < deadline)
  {
    executor_.spin_some();
    std::this_thread::sleep_for(5ms);
  }
  ASSERT_NE(cloud_, nullptr);
  ASSERT_GT(cloud_->width, 0u);
  bool forward_visible = false, rear_visible = false, obstacle_visible = false;
  sensor_msgs::PointCloud2ConstIterator<float> x(*cloud_, "x"), y(*cloud_, "y"), z(*cloud_, "z");
  for (; x != x.end(); ++x, ++y, ++z)
  {
    const Eigen::Vector3d point(*x, *y, *z);
    forward_visible |= (point - forward_side).norm() < 1e-5;
    rear_visible |= (point - rear_side).norm() < 1e-5;
    obstacle_visible |= (point - Eigen::Vector3d(0.825, 0.025, 1.025)).norm() < 1e-5;
  }
  EXPECT_TRUE(forward_visible);
  EXPECT_TRUE(rear_visible);
  EXPECT_TRUE(obstacle_visible);
}
