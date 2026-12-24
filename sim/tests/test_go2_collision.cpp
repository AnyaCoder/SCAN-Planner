#include "../../src/planner/plan_manage/src/go2_collision.hpp"
#include <cassert>
#include <iostream>

using scan_planner::Go2Collision;

static Go2Collision standingGo2()
{
  return Go2Collision(0, .215, .20, .4, .1, -.035);
}

int main(int argc, char** argv)
{
  auto wall = standingGo2();
  wall.addTriangle({1,-2,-.4}, {1,2,-.4}, {1,0,2});
  assert(!wall.collides(.619,0,0));
  assert(wall.collides(.621,0,0));
  assert(!wall.collides(.619,0,M_PI/2));
  assert(wall.collides(.786,0,M_PI/2));
  assert(wall.blocked(0,0,0,2,0,0));
  assert(wall.blocked(2,0,0,-2,0,0));
  assert(!wall.blocked(.619,0,0,-.1,0,0));
  assert(!wall.blocked(.621,0,0,-.2,0,0));
  // Conservative swept bounds must be refined to the exact footprint. A
  // nearby turn with no actual contact remains allowed.
  assert(!wall.blocked(.619,0,0,0,0,0.25));
  auto corner = standingGo2();
  corner.addTriangle({.255,.255,-.4}, {.265,.265,-.4}, {.255,.255,.3});
  assert(!corner.collides(0,0,0));
  assert(!corner.collides(0,0,M_PI/2));
  assert(corner.blocked(0,0,0,0,0,M_PI/2));
  assert(wall.collides(.551,0,M_PI));
  assert(!wall.collides(.549,0,M_PI));
  for (double sign : {-1., 1.})
    // Front camera, folded front and rear knees, hips and standing feet.
    for (auto xy : {std::pair<double,double>{.377,.023}, {.026,.161}, {-.377,.160},
                    {.1934,.162}, {-.1934,.162}, {.184,.178}, {-.235,.178}})
    {
      const double x = xy.first, y = sign * xy.second;
      auto pin = standingGo2();
      pin.addTriangle({x,y,-.2}, {x,y,.02}, {x,y,.08});
      assert(pin.collides(0,0,0));
    }
  // Only the narrow trunk needs coverage between the legs.
  auto trunk = standingGo2();
  trunk.addTriangle({-.035,.047,-.05}, {-.035,.047,.05}, {-.035,.048,.05});
  assert(trunk.collides(0,0,0));
  auto gap = standingGo2();
  gap.addTriangle({-.035,.12,-.2}, {-.035,.12,.02}, {-.035,.12,.08});
  assert(!gap.collides(0,0,0));
  assert(gap.collides(0,0,M_PI/2));
  auto corridor = standingGo2();
  for (double sign : {-1., 1.})
    corridor.addTriangle({-2,.22*sign,-.4}, {2,.22*sign,-.4}, {0,.22*sign,1});
  assert(!corridor.blocked(0,0,0,.5,0,0));
  assert(corridor.blocked(0,0,0,0,.01,0));
  auto inside = standingGo2();
  inside.addTriangle({-2,-2,0}, {2,-2,0}, {0,2,0});
  assert(inside.collides(0,0,0));
  auto heights = standingGo2();
  heights.addTriangle({-1,-1,-.4}, {1,-1,-.4}, {0,1,-.4});
  heights.addTriangle({-1,-1,.2}, {1,-1,.2}, {0,1,.2});
  assert(!heights.collides(0,0,0));
  heights.addTriangle({.16,.15,-.4}, {.17,.15,-.4}, {.16,.15,-.2});
  assert(heights.collides(0,0,0));
  if (argc > 1)
  {
    auto scene = standingGo2();
    std::vector<double> transform;
    for (int i=2; i<argc; ++i) transform.push_back(std::stod(argv[i]));
    scene.load(argv[1], transform);
    assert(!scene.collides(0,0,M_PI/3));
    if (argc == 2) assert(scene.blocked(0,0,0,3,0,0));
  }
  std::cout << "Go2 collision checks passed\n";
}
