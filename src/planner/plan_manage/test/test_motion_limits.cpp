#include <gtest/gtest.h>
#include <plan_manage/motion_limits.hpp>

using scan_planner::limitTranslation;

TEST(MotionLimits, CombinedSpeedAndAccelerationAreBounded)
{
  Eigen::Vector2d velocity = Eigen::Vector2d::Zero();
  for (int i = 0; i < 200; ++i)
  {
    const Eigen::Vector2d next = limitTranslation({2.0, 2.0}, velocity, 0.4, 0.3, 0.01);
    EXPECT_LE(next.norm(), 0.4 + 1e-9);
    EXPECT_LE((next - velocity).norm(), 0.003 + 1e-9);
    velocity = next;
  }
  EXPECT_NEAR(velocity.norm(), 0.4, 1e-9);
}

TEST(MotionLimits, SwitchingToCautiousDeceleratesWithoutJump)
{
  Eigen::Vector2d velocity(0.75, 0.0);
  for (int i = 0; i < 200; ++i)
  {
    const Eigen::Vector2d next = limitTranslation({0.75, 0.0}, velocity, 0.4, 0.3, 0.01);
    EXPECT_LE((next - velocity).norm(), 0.003 + 1e-9);
    velocity = next;
  }
  EXPECT_NEAR(velocity.x(), 0.4, 1e-9);
}

TEST(MotionLimits, ReversingDirectionRespectsAcceleration)
{
  const Eigen::Vector2d next = limitTranslation({-0.4, 0.0}, {0.4, 0.0}, 0.4, 0.3, 0.01);
  EXPECT_NEAR(next.x(), 0.397, 1e-9);
}
