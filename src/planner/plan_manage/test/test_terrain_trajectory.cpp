#include <gtest/gtest.h>
#include <plan_manage/terrain_trajectory.hpp>

using scan_planner::terrainStepFitsTravel;

TEST(TerrainTrajectory, StepsStayWithinTravelBudget)
{
  double support = 0.0;
  for (int step = 1; step <= 4; ++step)
  {
    const double next = 0.19 * step;
    EXPECT_TRUE(terrainStepFitsTravel(
        support, next, 0.05, 0.05, 0.20, 0.01));
    support = next;
  }
  EXPECT_TRUE(terrainStepFitsTravel(0.0, 0.20, 0.05, 0.05, 0.20, 0.01));
  EXPECT_TRUE(terrainStepFitsTravel(0.0, 0.40, 0.10, 0.05, 0.20, 0.01));
  EXPECT_FALSE(terrainStepFitsTravel(0.0, 0.40, 0.05, 0.05, 0.20, 0.01));
  EXPECT_FALSE(terrainStepFitsTravel(0.0, 0.20, -0.01, 0.05, 0.20, 0.01));
}
