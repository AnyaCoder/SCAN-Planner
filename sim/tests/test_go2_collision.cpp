#include "../../src/planner/plan_manage/src/go2_collision.hpp"
#include "../../src/planner/plan_manage/src/height_follower.hpp"
#include <cstdlib>
#include <iostream>

using scan_planner::Go2Collision;
using scan_planner::HeightFollower;

static void check(bool condition, const char* expression, int line)
{
  if (condition)
    return;
  std::cerr << "Check failed at line " << line << ": " << expression << '\n';
  std::exit(1);
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

static Go2Collision standingGo2()
{
  return Go2Collision(0, .215, .20, .4, .1, -.035);
}

int main(int argc, char** argv)
{
  auto wall = standingGo2();
  wall.addTriangle({1,-2,-.4}, {1,2,-.4}, {1,0,2});
  CHECK(!wall.collides(.619,0,0));
  CHECK(wall.collides(.621,0,0));
  CHECK(!wall.collides(.619,0,M_PI/2));
  CHECK(wall.collides(.786,0,M_PI/2));
  CHECK(wall.blocked(0,0,0,2,0,0));
  CHECK(wall.blocked(2,0,0,-2,0,0));
  CHECK(!wall.blocked(.619,0,0,-.1,0,0));
  CHECK(!wall.blocked(.621,0,0,-.2,0,0));
  // Conservative swept bounds must be refined to the exact footprint. A
  // nearby turn with no actual contact remains allowed.
  CHECK(!wall.blocked(.619,0,0,0,0,0.25));
  auto corner = standingGo2();
  corner.addTriangle({.255,.255,-.4}, {.265,.265,-.4}, {.255,.255,.3});
  CHECK(!corner.collides(0,0,0));
  CHECK(!corner.collides(0,0,M_PI/2));
  CHECK(corner.blocked(0,0,0,0,0,M_PI/2));

  // Collision fallback must preserve a safe command component instead of
  // zeroing translation and rotation together.
  auto front = standingGo2();
  front.addTriangle({.40,-2,-.4}, {.40,2,-.4}, {.40,0,2});
  CHECK(front.blocked(0,0,0,.05,0,.02));
  auto rotation = front.resolveMotion(0,0,0,.05,0,.02);
  CHECK(rotation.mode == Go2Collision::Motion::Mode::kRotationOnly);
  CHECK(rotation.dx == 0.0 && rotation.dy == 0.0);
  CHECK(std::abs(rotation.angle - .02) < 1e-12);

  auto narrow = standingGo2();
  for (double sign : {-1., 1.})
    narrow.addTriangle({-2,.217*sign,-.4}, {2,.217*sign,-.4}, {0,.217*sign,1});
  CHECK(narrow.blocked(0,0,0,.10,0,.02));
  auto translation = narrow.resolveMotion(0,0,0,.10,0,.02);
  CHECK(translation.mode == Go2Collision::Motion::Mode::kTranslationOnly);
  CHECK(std::abs(translation.dx - .10) < 1e-12 && translation.dy == 0.0);
  CHECK(translation.angle == 0.0);

  auto boxed = standingGo2();
  boxed.addTriangle({.40,-2,-.4}, {.40,2,-.4}, {.40,0,2});
  for (double sign : {-1., 1.})
    boxed.addTriangle({-2,.217*sign,-.4}, {2,.217*sign,-.4}, {0,.217*sign,1});
  CHECK(boxed.resolveMotion(0,0,0,.05,0,.02).mode ==
        Go2Collision::Motion::Mode::kStopped);

  CHECK(wall.collides(.551,0,M_PI));
  CHECK(!wall.collides(.549,0,M_PI));
  for (double sign : {-1., 1.})
    // Front camera, folded front and rear knees, hips and standing feet.
    for (auto xy : {std::pair<double,double>{.377,.023}, {.026,.161}, {-.377,.160},
                    {.1934,.162}, {-.1934,.162}, {.184,.178}, {-.235,.178}})
    {
      const double x = xy.first, y = sign * xy.second;
      auto pin = standingGo2();
      pin.addTriangle({x,y,-.2}, {x,y,.02}, {x,y,.08});
      CHECK(pin.collides(0,0,0));
    }
  // Only the narrow trunk needs coverage between the legs.
  auto trunk = standingGo2();
  trunk.addTriangle({-.035,.047,-.05}, {-.035,.047,.05}, {-.035,.048,.05});
  CHECK(trunk.collides(0,0,0));
  auto gap = standingGo2();
  gap.addTriangle({-.035,.12,-.2}, {-.035,.12,.02}, {-.035,.12,.08});
  CHECK(!gap.collides(0,0,0));
  CHECK(gap.collides(0,0,M_PI/2));
  auto corridor = standingGo2();
  for (double sign : {-1., 1.})
    corridor.addTriangle({-2,.22*sign,-.4}, {2,.22*sign,-.4}, {0,.22*sign,1});
  CHECK(!corridor.blocked(0,0,0,.5,0,0));
  CHECK(corridor.blocked(0,0,0,0,.01,0));
  auto inside = standingGo2();
  inside.addTriangle({-2,-2,0}, {2,-2,0}, {0,2,0});
  CHECK(inside.collides(0,0,0));
  auto heights = standingGo2();
  heights.addTriangle({-1,-1,-.4}, {1,-1,-.4}, {0,1,-.4});
  heights.addTriangle({-1,-1,.2}, {1,-1,.2}, {0,1,.2});
  CHECK(!heights.collides(0,0,0));
  heights.addTriangle({.16,.15,-.4}, {.17,.15,-.4}, {.16,.15,-.2});
  CHECK(heights.collides(0,0,0));
  auto stair = standingGo2();
  stair.addTriangle({.35,-1,-.4}, {.35,1,-.4}, {.35,0,-.2});
  CHECK(stair.collides(0,0,0));
  stair.setBaseZ(.2);
  CHECK(!stair.collides(0,0,0));

  // Game-style stair snap: geometry inside the step budget is not a torso
  // obstacle, and a collision-free higher tread supplies the snap target.
  auto step_up = Go2Collision(0, .215, .20, .4, .1, -.035, .4, .21);
  step_up.addTriangle({.35,-1,-.4}, {.35,1,-.4}, {.35,0,-.2});
  step_up.addTriangle({.35,-1,-.2}, {1,-1,-.2}, {1,1,-.2});
  step_up.addTriangle({.35,-1,-.2}, {1,1,-.2}, {.35,1,-.2});
  CHECK(!step_up.blocked(0,0,0,.10,0,0));
  const auto stepped = step_up.resolveMotion(0,0,0,.10,0,0);
  CHECK(stepped.mode == Go2Collision::Motion::Mode::kCombined);
  CHECK(std::abs(stepped.dx - .10) < 1e-12);
  double landing_x = 0.0, landing_y = 0.0, landing_z = 0.0;
  CHECK(step_up.stepUpLanding(
      0, 0, 0, 1.0, 0.0, landing_x, landing_y, landing_z));
  CHECK(landing_x >= .35 - 1e-9);
  CHECK(std::abs(landing_y) < 1e-9);
  CHECK(std::abs(landing_z - .20) < 1e-9);
  auto high_wall = Go2Collision(0, .215, .20, .4, .1, -.035, .4, .21);
  high_wall.addTriangle({.35,-1,-.4}, {.35,1,-.4}, {.35,0,.30});
  CHECK(high_wall.resolveMotion(0,0,0,.10,0,0).mode ==
        Go2Collision::Motion::Mode::kStopped);

  // A small height correction cannot clear a stair contact in one tick.
  // Recovery must allow movement toward a collision-free height inside a
  // bounded corridor, but not move farther into the contact.
  stair.setBaseZ(.08);
  CHECK(stair.collides(0,0,0));
  CHECK(!stair.blockedVertical(0,0,0,.02));
  CHECK(stair.blockedVertical(0,0,0,-.02));

  // A vertical sweep must reject a ceiling at the target height, while a
  // shorter rise that remains below it stays allowed.
  auto ceiling = standingGo2();
  ceiling.addTriangle({-1,-1,.2}, {1,-1,.2}, {0,1,.2});
  CHECK(!ceiling.collides(0,0,0));
  CHECK(!ceiling.blockedVertical(0,0,0,.10));
  CHECK(ceiling.blockedVertical(0,0,0,.15));

  auto supports = standingGo2();
  supports.addTriangle({-1,-1,-.4}, {1,-1,-.4}, {0,1,-.4});
  supports.addTriangle({0,0,.4}, {1,0,.4}, {0,1,.4});
  double surface_z = 0.0;
  CHECK(supports.supportHeight(.1,.1,0,surface_z));
  CHECK(std::abs(surface_z - .4) < 1e-12);
  supports.addTriangle({-.5,.2,-.4}, {.5,.2,-.4}, {.5,.2,.8});
  CHECK(supports.supportHeight(.1,.1,0,surface_z));
  CHECK(std::abs(surface_z - .4) < 1e-12);
  CHECK(supports.supportHeight(.1,.1,-.4,surface_z));
  CHECK(std::abs(surface_z + .4) < 1e-12);
  CHECK(supports.supportHeight(.2,.2,0,surface_z));
  CHECK(std::abs(surface_z - .4) < 1e-12);
  supports.addTriangle({.6,.6,1.6}, {1,0,1.6}, {.6,1,1.6});
  CHECK(supports.supportHeight(.7,.6,1.4,surface_z));
  CHECK(std::abs(surface_z - 1.6) < 1e-12);

  // The sweep must also catch an obstacle crossed between two distant sampled
  // heights even when the final slab no longer intersects it.
  auto divider = standingGo2();
  divider.addTriangle({-1,-1,.6}, {1,-1,.6}, {0,1,.6});
  CHECK(!divider.collidesAtBaseZ(0,0,0,1.0));
  CHECK(divider.blockedVertical(0,0,0,1.0));
  auto lower_divider = standingGo2();
  lower_divider.addTriangle({-1,-1,-.2}, {1,-1,-.2}, {0,1,-.2});
  lower_divider.setBaseZ(.3);
  CHECK(!lower_divider.collides(0,0,0));
  CHECK(lower_divider.blockedVertical(0,0,0,-.3));

  HeightFollower follower;
  CHECK(!follower.correction(0.0, 10.0, 0.1, 1.5, 0.25).has_value());
  follower.update(1.0, 10.0);
  const auto rising = follower.correction(0.0, 10.1, 0.1, 1.5, 0.25);
  CHECK(rising.has_value());
  CHECK(std::abs(*rising - 0.15) < 1e-9);
  follower.update(0.25, 10.3);
  const auto held = follower.correction(0.25, 10.31, 0.1, 1.5, 0.25);
  CHECK(held.has_value());
  CHECK(std::abs(*held) < 1e-9);
  CHECK(!follower.correction(0.25, 10.56, 0.1, 1.5, 0.25).has_value());
  CHECK(std::abs(scan_planner::verticalVelocity(0.2, 0.23, 0.01) - 3.0) < 1e-9);
  CHECK(scan_planner::verticalVelocity(0.2, 0.23, 0.0) == 0.0);

  if (argc > 1)
  {
    auto scene = standingGo2();
    std::vector<double> transform;
    for (int i=2; i<argc; ++i) transform.push_back(std::stod(argv[i]));
    scene.load(argv[1], transform);
    CHECK(!scene.collides(0,0,M_PI/3));
    if (argc == 2) CHECK(scene.blocked(0,0,0,3,0,0));
  }
  std::cout << "Go2 collision checks passed\n";
}
