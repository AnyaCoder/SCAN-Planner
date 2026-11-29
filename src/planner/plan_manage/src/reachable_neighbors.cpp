#include <plan_manage/scan_replan_fsm.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>

namespace scan_planner
{
void SCANReplanFSM::publishReachableNeighbors(uint64_t request_id, std::istream &input)
{
  auto map = planner_manager_->grid_map_;
  std::string mode;
  input >> mode;
  const auto now = node_->now();
  const bool ready = have_odom_ && (now - last_odom_at_).seconds() <= 0.5 &&
      last_cloud_at_.nanoseconds() != 0 && (now - last_cloud_at_).seconds() <= 0.5;
  const double resolution = map->getResolution();
  std::ostringstream output;
  output << "{\"request_id\":" << request_id << ",\"ready\":" << std::boolalpha << ready
         << ",\"neighbors\":[";
  bool comma = false;
  const auto plan = [&](double x, double y, int index) {
    const Eigen::Vector3d target(x, y, odom_pos_.z());
    const Eigen::Vector3d delta = target - odom_pos_;
    if (!target.allFinite() || !map->isInMap(target) || delta.norm() < resolution ||
        map->getInflateOccupancy(target, std::atan2(delta.y(), delta.x())) != 0)
      return false;
    const auto path = planner_manager_->searchLocalGridPath(odom_pos_, target);
    const double tolerance = resolution * std::sqrt(2.0);
    if (path.empty() || (path.front() - odom_pos_).norm() > tolerance ||
        (path.back() - target).norm() > tolerance)
      return false;
    double length = (path.front() - odom_pos_).norm() + (path.back() - target).norm();
    for (size_t i = 1; i < path.size(); ++i)
      length += (path[i] - path[i - 1]).norm();
    if (comma) output << ',';
    output << "{\"index\":" << index << ",\"x\":" << x << ",\"y\":" << y
           << ",\"z\":" << target.z() << ",\"length\":" << length << '}';
    comma = true;
    return true;
  };

  double x, y;
  if (ready && mode == "points")
  {
    for (int index = 0; input >> x >> y; ++index)
      plan(x, y, index);
  }
  else if (ready && mode == "frontier")
  {
    std::vector<Eigen::Vector2d> excluded;
    while (input >> x >> y)
      excluded.emplace_back(x, y);
    const double step = 2.0 * resolution;
    const int radius = static_cast<int>(5.0 / step);
    const int width = 2 * radius + 1;
    const std::array<int, 4> neighbors{1, -1, width, -width};
    const auto position = [&](int cell) -> Eigen::Vector3d {
      return odom_pos_ + Eigen::Vector3d((cell / width - radius) * step,
                                        (cell % width - radius) * step, 0.0);
    };
    const auto column = [&](const Eigen::Vector3d &point) {
      if (!map->isInMap(point)) return -1;
      bool free = false;
      for (int layer = -4; layer <= 4; ++layer)
      {
        const Eigen::Vector3d sample = point + Eigen::Vector3d(0, 0, layer * resolution);
        if (!map->isInMap(sample)) continue;
        Eigen::Vector3i index;
        map->posToIndex(sample, index);
        free |= map->isKnownFree(index);
        if (map->isKnownOccupied(index)) return -1;
      }
      return free ? 1 : 0;
    };
    std::vector<int> cells(width * width);
    for (int cell = 0; cell < width * width; ++cell)
      cells[cell] = column(position(cell));
    std::vector<bool> frontier(cells.size(), false);
    for (int i = 1; i + 1 < width; ++i)
      for (int j = 1; j + 1 < width; ++j)
      {
        const int cell = i * width + j;
        frontier[cell] = cells[cell] == 1 &&
            std::any_of(neighbors.begin(), neighbors.end(),
                        [&](int offset) { return cells[cell + offset] == 0; });
      }
    const auto distance = [&](int cell) { return (position(cell) - odom_pos_).squaredNorm(); };
    const auto nearer = [&](int a, int b) { return distance(a) < distance(b); };
    std::vector<std::vector<int>> components;
    for (int first = 0; first < width * width; ++first)
    {
      if (!frontier[first]) continue;
      std::vector<int> pending{first}, candidates;
      frontier[first] = false;
      for (size_t k = 0; k < pending.size(); ++k)
      {
        const int cell = pending[k];
        const Eigen::Vector2d xy = position(cell).head<2>();
        if (distance(cell) >= 0.45 * 0.45 &&
            std::none_of(excluded.begin(), excluded.end(),
                         [&](const auto &old) { return (xy - old).norm() < 0.45; }))
          candidates.push_back(cell);
        for (int offset : neighbors)
        {
          const int next = cell + offset;
          if (!frontier[next]) continue;
          frontier[next] = false;
          pending.push_back(next);
        }
      }
      if (candidates.empty()) continue;
      std::sort(candidates.begin(), candidates.end(), nearer);
      components.push_back(std::move(candidates));
    }
    std::sort(components.begin(), components.end(), [&](const auto &a, const auto &b) {
      return nearer(a.front(), b.front());
    });
    size_t found = 0;
    for (const auto &component : components)
    {
      const bool reachable = std::any_of(component.begin(), component.end(), [&](int cell) {
        const auto candidate = position(cell);
        return plan(candidate.x(), candidate.y(), -1);
      });
      if (reachable && ++found == 4)
        break;
    }
  }
  std_msgs::msg::String reply;
  reply.data = output.str() + "]}";
  candidates_pub_->publish(reply);
}
}  // namespace scan_planner
