#include <gtest/gtest.h>
#include <plan_env/local_centerline.h>
#include <opencv2/imgproc.hpp>

using namespace scan_planner;

namespace
{
const Eigen::Vector2d origin(-5.0, -5.0);
const auto noCollision = [](const Eigen::Vector2d &, double) { return true; };

cv::Mat corridor(int half_width = 15)
{
  cv::Mat grid(200, 200, CV_8SC1, cv::Scalar(100));
  grid(cv::Rect(5, 100 - half_width, 190, 2 * half_width)).setTo(0);
  return grid;
}
}  // namespace

TEST(LocalCenterline, FindsCenteredForwardPathAtExistingMapScale)
{
  const auto grid = corridor();
  const auto branches = extractLocalCenterlines(grid, origin, {0.0, 0.0}, 0.0, {}, noCollision);
  ASSERT_FALSE(branches.empty());
  EXPECT_GT(branches.front().points.back().x(), 3.0);
  for (const auto &point : branches.front().points)
    if (std::abs(point.x()) < 3.5) EXPECT_LT(std::abs(point.y()), 0.1);
  EXPECT_GT(branches.front().clearance, 0.18);
  EXPECT_EQ(grid.at<int8_t>(100, 100), 0);
}

TEST(LocalCenterline, UnknownGapIsNotCrossed)
{
  auto grid = corridor();
  grid(cv::Rect(125, 85, 10, 30)).setTo(-1);
  const auto branches = extractLocalCenterlines(grid, origin, {0.0, 0.0}, 0.0, {}, noCollision);
  ASSERT_FALSE(branches.empty());
  for (const auto &branch : branches)
    for (const auto &point : branch.points) EXPECT_LT(point.x(), 1.25);
}

TEST(LocalCenterline, RejectsNarrowAndUnknownSpace)
{
  EXPECT_TRUE(extractLocalCenterlines(corridor(3), origin, {0.0, 0.0}, 0.0, {}, noCollision).empty());
  const cv::Mat unknown(200, 200, CV_8SC1, cv::Scalar(-1));
  EXPECT_TRUE(extractLocalCenterlines(unknown, origin, {0.0, 0.0}, 0.0, {}, noCollision).empty());
}

TEST(LocalCenterline, UsesBothCylinderOffsetsWithoutDoublingRadius)
{
  // A 0.5 m corridor fits the 0.36 m wide footprint when facing along it.
  const auto branches = extractLocalCenterlines(corridor(5), origin, {0.0, 0.0}, 0.0, {}, noCollision);
  ASSERT_FALSE(branches.empty());
  EXPECT_GT(branches.front().length, 2.0);
  EXPECT_TRUE(extractLocalCenterlines(corridor(5), origin, {0.0, 0.0}, M_PI / 2.0, {}, noCollision).empty());
}

TEST(LocalCenterline, ExistingCollisionQueryTruncatesBeforeObstacle)
{
  const auto branches = extractLocalCenterlines(corridor(), origin, {0.0, 0.0}, 0.0, {},
      [](const Eigen::Vector2d &point, double) { return point.x() < 1.0; });
  ASSERT_FALSE(branches.empty());
  EXPECT_GT(branches.front().points.back().x(), 0.7);
  for (const auto &branch : branches)
    for (const auto &point : branch.points) EXPECT_LT(point.x(), 1.0);
}

TEST(LocalCenterline, HeadingSelectsTheOtherEndAndWorldOriginIsRespected)
{
  const Eigen::Vector2d shifted(12.0, -7.0);
  const auto branches = extractLocalCenterlines(corridor(), origin + shifted, shifted, M_PI, {}, noCollision);
  ASSERT_FALSE(branches.empty());
  EXPECT_LT(branches.front().points.back().x(), shifted.x() - 3.0);
  EXPECT_NEAR(branches.front().points.front().y(), shifted.y(), 1e-8);
}

TEST(LocalCenterline, KeepsAlternativeBranchesAtAJunction)
{
  auto grid = corridor();
  grid(cv::Rect(85, 85, 30, 110)).setTo(0);
  const auto branches = extractLocalCenterlines(grid, origin, {0.0, 0.0}, 0.0, {}, noCollision);
  ASSERT_GE(branches.size(), 3u);
  EXPECT_TRUE(std::any_of(branches.begin(), branches.end(), [](const auto &branch) {
    return branch.points.back().y() > 2.0;
  }));
}

TEST(LocalCenterline, RechecksNewObstaclesBeforeReusingPreviousPath)
{
  auto grid = corridor();
  const auto initial = extractLocalCenterlines(grid, origin, {0.0, 0.0}, 0.0, {}, noCollision);
  ASSERT_FALSE(initial.empty());
  grid(cv::Rect(125, 85, 10, 30)).setTo(100);
  const auto updated = extractLocalCenterlines(grid, origin, {0.0, 0.0}, 0.0, {}, noCollision,
      initial.front().points);
  ASSERT_FALSE(updated.empty());
  for (const auto &branch : updated)
    for (const auto &point : branch.points) EXPECT_LT(point.x(), 1.25);
}
