#include <plan_env/local_centerline.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <queue>
#include <stdexcept>

namespace scan_planner
{
namespace
{
constexpr std::array<int, 8> dx{1, 1, 0, -1, -1, -1, 0, 1};
constexpr std::array<int, 8> dy{0, 1, 1, 1, 0, -1, -1, -1};

// A simple pixel can be removed without disconnecting its eight-neighborhood.
// Protect endpoints. Distance-ordered removal keeps the middle of the free space.
std::array<bool, 256> simplePixels()
{
  std::array<bool, 256> table{};
  for (int mask = 0; mask < 256; ++mask)
  {
    int count = 0, first = -1;
    for (int i = 0; i < 8; ++i)
      if (mask & (1 << i)) { ++count; first = i; }
    if (count < 2) continue;
    int visited = 1 << first;
    for (bool changed = true; changed;)
    {
      changed = false;
      for (int i = 0; i < 8; ++i)
        if ((mask & (1 << i)) && !(visited & (1 << i)))
          for (int j = 0; j < 8; ++j)
            if ((visited & (1 << j)) && std::abs(dx[i] - dx[j]) <= 1 &&
                std::abs(dy[i] - dy[j]) <= 1)
            {
              visited |= 1 << i;
              changed = true;
              break;
            }
    }
    // Keep an interior pixel until its background has reached it.
    table[mask] = visited == mask && count < 8;
  }
  return table;
}

cv::Mat medialAxis(const cv::Mat &free, const cv::Mat &distance)
{
  static const auto simple = simplePixels();
  cv::Mat skeleton = free.clone();
  struct Pixel { int x, y, neighbors; float distance; };
  std::vector<Pixel> order;
  for (int y = 1; y + 1 < free.rows; ++y)
    for (int x = 1; x + 1 < free.cols; ++x)
    {
      if (!free.at<uint8_t>(y, x)) continue;
      int neighbors = 0;
      for (int i = 0; i < 8; ++i)
        neighbors += free.at<uint8_t>(y + dy[i], x + dx[i]) != 0;
      order.push_back({x, y, neighbors, distance.at<float>(y, x)});
    }
  std::sort(order.begin(), order.end(), [](const Pixel &a, const Pixel &b) {
    if (a.distance != b.distance) return a.distance < b.distance;
    if (a.neighbors != b.neighbors) return a.neighbors < b.neighbors;
    return std::make_pair(a.y, a.x) < std::make_pair(b.y, b.x);
  });
  for (const auto &pixel : order)
  {
    int mask = 0;
    for (int i = 0; i < 8; ++i)
      if (skeleton.at<uint8_t>(pixel.y + dy[i], pixel.x + dx[i])) mask |= 1 << i;
    if (simple[mask]) skeleton.at<uint8_t>(pixel.y, pixel.x) = 0;
  }
  return skeleton;
}

double pathLength(const std::vector<Eigen::Vector2d> &points)
{
  double length = 0.0;
  for (size_t i = 1; i < points.size(); ++i)
    length += (points[i] - points[i - 1]).norm();
  return length;
}

Eigen::Vector2d lookahead(const std::vector<Eigen::Vector2d> &points, double length = 1.0)
{
  for (size_t i = 1; i < points.size(); ++i)
  {
    const double step = (points[i] - points[i - 1]).norm();
    if (step >= length) return points[i - 1] + (points[i] - points[i - 1]) * (length / step);
    length -= step;
  }
  return points.back();
}
}  // namespace

double centerlineHeading(const std::vector<Eigen::Vector2d> &points, size_t index, double initial_yaw)
{
  if (index == 0 || index >= points.size()) return initial_yaw;
  size_t ahead = index;
  double horizon = (points[index] - points[index - 1]).norm();
  while (ahead + 1 < points.size() && horizon < 0.3)
  {
    horizon += (points[ahead + 1] - points[ahead]).norm();
    ++ahead;
  }
  const Eigen::Vector2d tangent = points[ahead] - points[index - 1];
  return tangent.norm() < 1e-8 ? initial_yaw : std::atan2(tangent.y(), tangent.x());
}

std::vector<CenterlineBranch> extractLocalCenterlines(
    const cv::Mat &occupancy, const Eigen::Vector2d &origin,
    const Eigen::Vector2d &robot, double yaw, const CenterlineOptions &options,
    const std::function<bool(const Eigen::Vector2d &, double)> &footprint_free,
    const std::vector<Eigen::Vector2d> &previous_path)
{
  if (occupancy.type() != CV_8SC1 || occupancy.empty() ||
      !std::isfinite(options.resolution) || options.resolution <= 0.0 ||
      !std::isfinite(options.radius) || options.radius < 0.0 ||
      !std::isfinite(options.offset) || options.offset < 0.0 ||
      !std::isfinite(options.min_length) || options.min_length <= 0.0 ||
      !origin.allFinite() || !robot.allFinite() || !std::isfinite(yaw) || !footprint_free)
    throw std::invalid_argument("Invalid local centerline input");
  if (options.max_branches == 0) return {};

  // Padding makes the local window boundary unavailable, even in an empty room.
  cv::Mat free;
  cv::compare(occupancy, 0, free, cv::CMP_EQ);
  cv::copyMakeBorder(free, free, 1, 1, 1, 1, cv::BORDER_CONSTANT, 0);
  cv::Mat distance;
  cv::distanceTransform(free, distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
  distance *= options.resolution;
  cv::Mat safe = distance > options.radius + options.resolution * std::sqrt(0.5);
  const auto cell = [&](const Eigen::Vector2d &point) {
    return cv::Point(static_cast<int>(std::floor((point.x() - origin.x()) / options.resolution)) + 1,
                     static_cast<int>(std::floor((point.y() - origin.y()) / options.resolution)) + 1);
  };
  const auto inside = [&](const cv::Point &p) {
    return p.x > 0 && p.y > 0 && p.x + 1 < free.cols && p.y + 1 < free.rows;
  };
  const auto available = [&](const cv::Point &p) {
    return inside(p) && safe.at<uint8_t>(p) != 0;
  };
  const auto world = [&](const cv::Point &p) -> Eigen::Vector2d {
    return origin + options.resolution * Eigen::Vector2d(p.x - 0.5, p.y - 0.5);
  };
  const auto adjacent = [&](const cv::Point &a, const cv::Point &b) {
    return available(b) && (a.x == b.x || a.y == b.y ||
        (available({a.x, b.y}) && available({b.x, a.y})));
  };
  const cv::Point start = cell(robot);
  if (!available(start) || !footprint_free(robot, yaw)) return {};
  const int width = free.cols;
  const int size = free.rows * width;
  const auto index = [&](const cv::Point &p) { return p.y * width + p.x; };
  const auto pixel = [&](int id) { return cv::Point(id % width, id / width); };

  // Find only the observed component connected to the robot. Never snap across
  // unknown or occupied cells to a nearby but unreachable centerline.
  std::vector<int> connection(size, -1), pending{index(start)};
  connection[index(start)] = index(start);
  for (size_t k = 0; k < pending.size(); ++k)
    for (int i = 0; i < 8; ++i)
    {
      const auto p = pixel(pending[k]);
      const cv::Point next(p.x + dx[i], p.y + dy[i]);
      if (!adjacent(p, next) || connection[index(next)] >= 0) continue;
      connection[index(next)] = pending[k];
      pending.push_back(index(next));
    }
  cv::Mat skeleton = medialAxis(free, distance);
  for (int y = 1; y + 1 < free.rows; ++y)
    for (int x = 1; x + 1 < free.cols; ++x)
      if (connection[y * width + x] < 0) skeleton.at<uint8_t>(y, x) = 0;
  // Rectangular corners create short terminal diagonals. Remove those spurs
  // using their length relative to the clearance at the junction.
  const auto neighbors = [&](int id) {
    std::vector<int> result;
    const auto p = pixel(id);
    for (int i = 0; i < 8; ++i)
    {
      const cv::Point next(p.x + dx[i], p.y + dy[i]);
      if (adjacent(p, next) && skeleton.at<uint8_t>(next)) result.push_back(index(next));
    }
    return result;
  };
  std::vector<int> spurs;
  for (int end : pending)
  {
    if (!skeleton.at<uint8_t>(pixel(end)) || neighbors(end).size() != 1) continue;
    std::vector<int> branch;
    int id = end, previous = -1;
    double length = 0.0;
    while (true)
    {
      const auto next = neighbors(id);
      if (next.size() >= 3 || (id != end && next.size() != 2)) break;
      branch.push_back(id);
      const int follow = next.front() == previous ? next.back() : next.front();
      length += (world(pixel(follow)) - world(pixel(id))).norm();
      previous = id;
      id = follow;
    }
    if (neighbors(id).size() >= 3 && length < std::max(options.min_length,
          1.5 * static_cast<double>(distance.at<float>(pixel(id)))))
      spurs.insert(spurs.end(), branch.begin(), branch.end());
  }
  for (int id : spurs) skeleton.at<uint8_t>(pixel(id)) = 0;
  int root = -1;
  for (int id : pending)
    if (skeleton.at<uint8_t>(pixel(id))) { root = id; break; }
  if (root < 0) return {};

  std::vector<int> parent(size, -1);
  std::vector<double> cost(size, std::numeric_limits<double>::infinity());
  using Entry = std::pair<double, int>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
  cost[root] = 0.0;
  parent[root] = root;
  queue.emplace(0.0, root);
  std::vector<int> ends;
  int farthest = root;
  while (!queue.empty())
  {
    const auto entry = queue.top();
    queue.pop();
    const int id = entry.second;
    if (entry.first > cost[id]) continue;
    if (cost[id] > cost[farthest]) farthest = id;
    const auto p = pixel(id);
    int degree = 0;
    for (int i = 0; i < 8; ++i)
    {
      const cv::Point next(p.x + dx[i], p.y + dy[i]);
      if (!adjacent(p, next) || !skeleton.at<uint8_t>(next)) continue;
      ++degree;
      const int next_id = index(next);
      const double step = options.resolution * (dx[i] && dy[i] ? std::sqrt(2.0) : 1.0);
      const double next_cost = cost[id] + step;
      if (next_cost >= cost[next_id]) continue;
      cost[next_id] = next_cost;
      parent[next_id] = id;
      queue.emplace(next_cost, next_id);
    }
    if (degree == 1 && id != root) ends.push_back(id);
  }
  // A closed loop can have no terminal pixel.
  if (ends.empty() && farthest != root) ends.push_back(farthest);
  std::sort(ends.begin(), ends.end(), [&](int a, int b) { return cost[a] > cost[b]; });

  const auto poseFree = [&](const Eigen::Vector2d &position, double heading) {
    const Eigen::Vector2d offset = options.offset * Eigen::Vector2d(std::cos(heading), std::sin(heading));
    return available(cell(position + offset)) && available(cell(position - offset)) &&
        footprint_free(position, heading);
  };
  const auto validPrefix = [&](const std::vector<Eigen::Vector2d> &points) -> size_t {
    double heading = yaw;
    for (size_t i = 1; i < points.size(); ++i)
    {
      const Eigen::Vector2d delta = points[i] - points[i - 1];
      if (delta.norm() < 1e-8) continue;
      // Estimate heading over 30 cm so one-cell steps do not demand artificial
      // 45-degree rotations inside an otherwise straight narrow corridor.
      const double next_heading = centerlineHeading(points, i, heading);
      const double turn = std::remainder(next_heading - heading, 2.0 * M_PI);
      const int rotations = std::max(1, static_cast<int>(std::ceil(std::abs(turn) / 0.1)));
      for (int j = 0; j <= rotations; ++j)
        if (!poseFree(points[i - 1], heading + turn * j / rotations)) return i;
      const int samples = std::max(1, static_cast<int>(std::ceil(delta.norm() / (0.5 * options.resolution))));
      for (int j = 1; j <= samples; ++j)
        if (!poseFree(points[i - 1] + delta * (static_cast<double>(j) / samples), next_heading)) return i;
      heading = next_heading;
    }
    return points.size();
  };

  std::vector<CenterlineBranch> branches;
  for (int end : ends)
  {
    std::vector<Eigen::Vector2d> points;
    for (int id = end; id != root; id = parent[id]) points.push_back(world(pixel(id)));
    for (int id = root; id != index(start); id = connection[id]) points.push_back(world(pixel(id)));
    points.push_back(robot);
    std::reverse(points.begin(), points.end());
    if (pathLength(points) < options.min_length) continue;
    auto smooth = points;
    for (int iteration = 0; iteration < 3; ++iteration)
    {
      auto next = smooth;
      for (size_t i = 1; i + 1 < smooth.size(); ++i)
        next[i] = 0.25 * smooth[i - 1] + 0.5 * smooth[i] + 0.25 * smooth[i + 1];
      smooth.swap(next);
    }
    smooth.resize(validPrefix(smooth));
    points.resize(validPrefix(points));
    if (pathLength(smooth) >= pathLength(points)) points.swap(smooth);
    if (pathLength(points) < options.min_length) continue;
    CenterlineBranch branch;
    branch.points = std::move(points);
    branch.length = pathLength(branch.points);
    branch.clearance = std::numeric_limits<double>::infinity();
    for (const auto &point : branch.points)
      branch.clearance = std::min(branch.clearance, static_cast<double>(distance.at<float>(cell(point))));
    const Eigen::Vector2d direction = lookahead(branch.points) - robot;
    const double angle = std::abs(std::remainder(std::atan2(direction.y(), direction.x()) - yaw, 2.0 * M_PI));
    branch.score = std::min(branch.length, 3.0) + 0.4 * branch.clearance - 1.5 * angle;
    if (!previous_path.empty())
      branch.score -= std::min(1.0, (lookahead(branch.points) - lookahead(previous_path)).norm());
    branches.push_back(std::move(branch));
  }
  std::sort(branches.begin(), branches.end(), [](const auto &a, const auto &b) { return a.score > b.score; });
  std::vector<CenterlineBranch> distinct;
  for (auto &branch : branches)
  {
    if (std::any_of(distinct.begin(), distinct.end(), [&](const auto &other) {
          return (branch.points.back() - other.points.back()).norm() < 0.4;
        })) continue;
    distinct.push_back(std::move(branch));
    if (distinct.size() == options.max_branches) break;
  }
  return distinct;
}
}  // namespace scan_planner
