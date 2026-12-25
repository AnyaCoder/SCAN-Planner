#pragma once

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace scan_planner
{
// Dynamic-height kinematic simulation. Clip static triangles to the current
// body slab for horizontal checks and query support surfaces for virtual goals.
class Go2Collision
{
  using Point = Eigen::Vector2d;
  using Vertex = Eigen::Vector3d;
  struct Polygon
  {
    Eigen::AlignedBox2d bounds;
    std::vector<Point> vertices;
  };
  struct Footprint
  {
    Eigen::AlignedBox2d box;
    std::array<Point, 2> centers;
  };
  using Triangle = std::array<Vertex, 3>;
  std::vector<Triangle> triangles_;
  std::vector<Polygon> polygons_;
  double base_z_, bottom_, top_, radius_, offset_, shift_, down_, up_, height_;
  double step_height_;

  Footprint footprint(double x, double y, double yaw, double margin = 0.0) const
  {
    const Point axis(std::cos(yaw), std::sin(yaw));
    const Point origin = Point(x, y) + shift_ * axis;
    const Point center_offset = offset_ * axis;
    const Point extent =
        center_offset.cwiseAbs() + Point::Constant(radius_ + margin);
    return {
        Eigen::AlignedBox2d(origin - extent, origin + extent),
        {origin + center_offset, origin - center_offset},
    };
  }

  static Polygon makePolygon(const std::vector<Vertex>& clipped)
  {
    Polygon poly;
    poly.vertices.reserve(clipped.size());
    for (const auto& vertex : clipped)
    {
      poly.vertices.push_back(vertex.head<2>());
      poly.bounds.extend(poly.vertices.back());
    }
    return poly;
  }

  static bool polygonCollides(
      const Polygon& poly, const Eigen::AlignedBox2d& box,
      const std::array<Point, 2>& centers, double radius2)
  {
    if (!box.intersects(poly.bounds))
      return false;
    for (const auto& center : centers)
    {
      if (poly.bounds.squaredExteriorDistance(center) > radius2)
        continue;
      // A disc hits an edge, or its center lies inside the convex polygon.
      // Vertical triangles can project to a point or a segment.
      bool positive = false, negative = false;
      Point a = poly.vertices.back();
      for (const auto& b : poly.vertices)
      {
        const Point edge = b - a, rel = center - a;
        const double cross = edge.x() * rel.y() - edge.y() * rel.x();
        positive |= cross > 0;
        negative |= cross < 0;
        const double length2 = edge.squaredNorm();
        const double t = length2 > 0
            ? std::clamp(rel.dot(edge) / length2, 0.0, 1.0) : 0.0;
        if ((rel - t * edge).squaredNorm() <= radius2)
          return true;
        a = b;
      }
      if (positive != negative)
        return true;
    }
    return false;
  }

  static std::vector<Vertex> clip(const std::vector<Vertex>& input, double z, int sign)
  {
    std::vector<Vertex> output;
    if (input.empty()) return output;
    Vertex a = input.back();
    for (const auto& b : input)
    {
      const bool inside = sign * (b.z() - z) >= 0;
      if (inside != (sign * (a.z() - z) >= 0))
        output.push_back(a + (b - a) * ((z - a.z()) / (b.z() - a.z())));
      if (inside) output.push_back(b);
      a = b;
    }
    return output;
  }

  static std::vector<Vertex> clipTriangle(
      const Triangle& triangle, double bottom, double top)
  {
    return clip(
        clip({triangle[0], triangle[1], triangle[2]}, bottom, 1),
        top, -1);
  }

  void loadBinary(std::ifstream& file, const std::vector<double>& transform)
  {
    // Astra MP3DSCN1 v2 (astra/sim/mp3d/bundle.py), little endian.
    char magic[8];
    uint32_t version{}, header{}, count{}, materials{};
    file.read(magic, sizeof(magic));
    for (auto ptr : {&version, &header, &count, &materials})
      file.read(reinterpret_cast<char*>(ptr), sizeof(*ptr));
    if (!file || std::string(magic, 8) != "MP3DSCN1" || version != 2 ||
        header != 64 || count == 0 || transform.size() != 12)
      throw std::runtime_error("Invalid MP3D collision scene or transform");
    file.seekg(64LL + 24LL * materials);
    const Eigen::Map<const Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> matrix(transform.data());
    for (uint32_t i = 0; i < count; ++i)
    {
      float raw[9];
      if (!file.read(reinterpret_cast<char*>(raw), sizeof(raw)))
        throw std::runtime_error("Truncated MP3D collision scene");
      std::array<Vertex, 3> v;
      for (int j = 0; j < 3; ++j)
        v[j] = matrix * Eigen::Map<const Eigen::Vector3f>(raw + 3*j).cast<double>().homogeneous();
      addTriangle(v[0], v[1], v[2]);
    }
  }

  void slabFor(double base_z, double& bottom, double& top) const
  {
    // Stair treads and risers within one step budget are terrain the legged
    // base may cross; only geometry above that band remains a body obstacle.
    const double bottom_clearance = std::max(0.08, step_height_);
    bottom = base_z - down_ + bottom_clearance;
    top = std::min(base_z + up_, bottom + height_);
  }

  void addTriangleToSlab(const Triangle& triangle)
  {
    if (std::max({triangle[0].z(), triangle[1].z(), triangle[2].z()}) < bottom_ ||
        std::min({triangle[0].z(), triangle[1].z(), triangle[2].z()}) > top_)
      return;
    const auto clipped = clipTriangle(triangle, bottom_, top_);
    if (clipped.empty())
      return;
    polygons_.push_back(makePolygon(clipped));
  }

  void loadRoom(std::ifstream& file)
  {
    // Default go2_room.obj uses positive vertex indices and convex faces.
    std::vector<Vertex> vertices;
    size_t faces = 0;
    for (std::string line; std::getline(file, line);)
    {
      std::istringstream stream(line);
      std::string tag;
      stream >> tag;
      if (tag == "v")
      {
        Vertex v;
        if (!(stream >> v.x() >> v.y() >> v.z()))
          throw std::runtime_error("Invalid room vertex");
        vertices.push_back(v);
      }
      else if (tag == "f")
      {
        std::vector<Vertex> face;
        for (std::string token; stream >> token && token[0] != '#';)
          face.push_back(vertices.at(std::stoul(token) - 1));
        if (face.size() < 3) throw std::runtime_error("Invalid room face");
        for (size_t j = 2; j < face.size(); ++j)
          addTriangle(face[0], face[j-1], face[j]);
        ++faces;
      }
    }
    if (!faces) throw std::runtime_error("Empty collision scene");
  }

 public:
  struct Motion
  {
    enum class Mode
    {
      kCombined,
      kRotationOnly,
      kTranslationOnly,
      kStopped,
    };

    double dx{0.0};
    double dy{0.0};
    double angle{0.0};
    Mode mode{Mode::kStopped};
  };

  Go2Collision(double base_z, double radius, double offset, double down, double up,
               double shift = 0.0, double height = 0.40,
               double step_height = 0.0)
      : base_z_(base_z), radius_(radius), offset_(offset), shift_(shift),
        down_(down), up_(up), height_(height), step_height_(step_height)
  {
    if (!std::isfinite(base_z) || !std::isfinite(radius) ||
        !std::isfinite(offset) || !std::isfinite(down) ||
        !std::isfinite(up) || !std::isfinite(height) ||
        !std::isfinite(shift) || !std::isfinite(step_height) ||
        !(radius > offset && offset >= 0 && down > 0.08 && up >= 0 &&
          height > 0 && step_height >= 0))
      throw std::runtime_error("Invalid Go2 footprint");
    slabFor(base_z_, bottom_, top_);
  }

  void load(const std::string& path, const std::vector<double>& transform)
  {
    triangles_.clear();
    polygons_.clear();
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open collision scene " + path);
    if (path.size() >= 4 && path.substr(path.size()-4) == ".bin")
      loadBinary(file, transform);
    else
      loadRoom(file);
  }

  void addTriangle(const Vertex& a, const Vertex& b, const Vertex& c)
  {
    if (!a.allFinite() || !b.allFinite() || !c.allFinite())
      throw std::runtime_error("Non-finite collision geometry");
    const Triangle triangle{a, b, c};
    triangles_.push_back(triangle);
    addTriangleToSlab(triangle);
  }

  void setBaseZ(double base_z)
  {
    if (!std::isfinite(base_z))
      throw std::runtime_error("Non-finite Go2 base height");
    if (std::abs(base_z - base_z_) < 1e-6)
      return;
    base_z_ = base_z;
    slabFor(base_z_, bottom_, top_);
    polygons_.clear();
    for (const auto& triangle : triangles_)
      addTriangleToSlab(triangle);
  }

  bool collides(double x, double y, double yaw, double margin = 0) const
  {
    const Footprint current = footprint(x, y, yaw, margin);
    const double radius = radius_ + margin;
    const double radius2 = radius * radius;
    for (const auto& poly : polygons_)
    {
      if (polygonCollides(
              poly, current.box, current.centers, radius2))
        return true;
    }
    return false;
  }

  bool collidesAtBaseZ(
      double x, double y, double yaw, double base_z, double margin = 0.0) const
  {
    if (!std::isfinite(base_z))
      return true;
    double bottom = 0.0, top = 0.0;
    slabFor(base_z, bottom, top);
    const Footprint current = footprint(x, y, yaw, margin);
    const double radius = radius_ + margin;
    const double radius2 = radius * radius;
    for (const auto& triangle : triangles_)
    {
      if (std::max({triangle[0].z(), triangle[1].z(), triangle[2].z()}) < bottom ||
          std::min({triangle[0].z(), triangle[1].z(), triangle[2].z()}) > top)
        continue;
      const auto clipped = clipTriangle(triangle, bottom, top);
      if (clipped.empty())
        continue;
      const Polygon poly = makePolygon(clipped);
      if (polygonCollides(
              poly, current.box, current.centers, radius2))
        return true;
    }
    return false;
  }

  bool supportHeight(
      double x, double y, double reference_z, double& surface_z) const
  {
    if (!std::isfinite(x) || !std::isfinite(y) ||
        !std::isfinite(reference_z))
      return false;

    constexpr double kMinVerticalNormal = 0.5;
    bool found = false;
    double best_distance = std::numeric_limits<double>::infinity();
    for (const auto& triangle : triangles_)
    {
      const Vertex& a = triangle[0];
      const Vertex& b = triangle[1];
      const Vertex& c = triangle[2];
      if (x < std::min({a.x(), b.x(), c.x()}) ||
          x > std::max({a.x(), b.x(), c.x()}) ||
          y < std::min({a.y(), b.y(), c.y()}) ||
          y > std::max({a.y(), b.y(), c.y()}))
        continue;

      const Eigen::Vector2d ab = (b - a).head<2>();
      const Eigen::Vector2d ac = (c - a).head<2>();
      const double determinant =
          ab.x() * ac.y() - ab.y() * ac.x();
      if (std::abs(determinant) < 1e-10)
        continue;

      const Eigen::Vector3d normal = (b - a).cross(c - a);
      if (normal.norm() < 1e-10 ||
          std::abs(normal.z()) / normal.norm() < kMinVerticalNormal)
        continue;

      const Eigen::Vector2d offset(x - a.x(), y - a.y());
      const double u =
          (offset.x() * ac.y() - offset.y() * ac.x()) /
          determinant;
      const double v =
          (ab.x() * offset.y() - ab.y() * offset.x()) /
          determinant;
      if (u < -1e-6 || v < -1e-6 || u + v > 1.0 + 1e-6)
        continue;

      const double z = a.z() + u * (b.z() - a.z()) +
                       v * (c.z() - a.z());
      const double distance = std::abs(z - reference_z);
      if (distance < best_distance ||
          (std::abs(distance - best_distance) < 1e-9 &&
           z > surface_z))
      {
        surface_z = z;
        best_distance = distance;
        found = true;
      }
    }
    return found;
  }

  bool stepUpLanding(
      double x, double y, double yaw,
      double direction_x, double direction_y,
      double& landing_x, double& landing_y, double& landing_z) const
  {
    const double direction_norm =
        std::hypot(direction_x, direction_y);
    if (!std::isfinite(direction_norm) || direction_norm < 1e-9 ||
        step_height_ <= 0.0)
      return false;

    direction_x /= direction_norm;
    direction_y /= direction_norm;
    double current_surface_z = base_z_ - height_;
    double observed_surface_z = 0.0;
    if (supportHeight(
            x, y, current_surface_z, observed_surface_z))
      current_surface_z = observed_surface_z;

    const double reach = radius_ + offset_;
    constexpr double kSearchStep = 0.025;
    const int sample_count = std::max(
        1, static_cast<int>(std::ceil(reach / kSearchStep)));
    for (int i = 1; i <= sample_count; ++i)
    {
      const double distance =
          std::min(reach, static_cast<double>(i) * kSearchStep);
      const double candidate_x = x + direction_x * distance;
      const double candidate_y = y + direction_y * distance;
      double candidate_surface_z = 0.0;
      if (!supportHeight(
              candidate_x, candidate_y,
              current_surface_z + step_height_,
              candidate_surface_z))
        continue;

      const double rise = candidate_surface_z - current_surface_z;
      if (rise <= 0.02 || rise > step_height_ + 1e-9)
        continue;
      const double candidate_base_z =
          candidate_surface_z + height_;
      if (collidesAtBaseZ(
              candidate_x, candidate_y, yaw, candidate_base_z))
        continue;

      landing_x = candidate_x;
      landing_y = candidate_y;
      landing_z = candidate_base_z;
      return true;
    }
    return false;
  }

  bool blockedVertical(double x, double y, double yaw, double dz) const
  {
    if (!std::isfinite(dz))
      return true;
    if (std::abs(dz) < 1e-9)
      return false;
    const double contact_escape_distance =
        std::max(0.10, step_height_);
    if (collides(x, y, yaw))
    {
      // A height correction advances by only a few millimetres per control
      // tick. If the current slab touches a stair edge, that tick cannot reach
      // the first collision-free height directly. Allow motion toward a free
      // height found within a bounded recovery corridor.
      constexpr double kEscapeSampleStep = 0.01;
      const int escape_samples = static_cast<int>(
          std::ceil(contact_escape_distance / kEscapeSampleStep));
      for (int i = 1; i <= escape_samples; ++i)
      {
        const double distance = std::min(
            contact_escape_distance, i * kEscapeSampleStep);
        const double sample_z =
            base_z_ + std::copysign(distance, dz);
        if (!collidesAtBaseZ(x, y, yaw, sample_z))
          return false;
      }
      return true;
    }

    double current_bottom = 0.0, current_top = 0.0;
    slabFor(base_z_, current_bottom, current_top);
    // Consecutive target slabs must overlap by at least half their height so
    // their union covers the complete vertical sweep without z gaps.
    const double sample_step =
        std::max(0.01, 0.5 * (current_top - current_bottom));
    const int count =
        std::max(1, static_cast<int>(std::ceil(std::abs(dz) / sample_step)));
    for (int i = 1; i <= count; ++i)
    {
      const double sample_z = base_z_ + dz * i / count;
      if (collidesAtBaseZ(x, y, yaw, sample_z))
        return true;
    }
    return false;
  }

  bool blocked(double x, double y, double yaw, double dx, double dy, double angle) const
  {
    return blockedImpl(
        x, y, yaw, dx, dy, angle,
        [this](double px, double py, double pyaw, double margin) {
          return collides(px, py, pyaw, margin);
        });
  }

  bool blockedAtBaseZ(
      double x, double y, double yaw, double dx, double dy, double angle,
      double base_z) const
  {
    return blockedImpl(
        x, y, yaw, dx, dy, angle,
        [this, base_z](double px, double py, double pyaw, double margin) {
          return collidesAtBaseZ(px, py, pyaw, base_z, margin);
        });
  }

  Motion resolveMotion(
      double x, double y, double yaw, double dx, double dy, double angle) const
  {
    constexpr double kEpsilon = 1e-9;
    if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(angle))
      return {};

    const bool has_translation = std::hypot(dx, dy) > kEpsilon;
    const bool has_rotation = std::abs(angle) > kEpsilon;
    if (!has_translation && !has_rotation)
      return {};
    if (!blocked(x, y, yaw, dx, dy, angle))
      return {dx, dy, angle, Motion::Mode::kCombined};
    if (has_translation && stepMotionClear(x, y, yaw, dx, dy, angle))
      return {dx, dy, angle, Motion::Mode::kCombined};

    // A combined command must not turn both channels into a deadlock. Finish
    // an otherwise safe rotation first, then fall back to translation alone.
    if (has_rotation && !blocked(x, y, yaw, 0.0, 0.0, angle))
      return {0.0, 0.0, angle, Motion::Mode::kRotationOnly};
    if (has_translation && !blocked(x, y, yaw, dx, dy, 0.0))
      return {dx, dy, 0.0, Motion::Mode::kTranslationOnly};
    return {};
  }

 private:
  template <typename CollidesAt>
  bool blockedImpl(
      double x, double y, double yaw, double dx, double dy, double angle,
      const CollidesAt& collides_at) const
  {
    // Bound travel of each disc center and cover each interval at its midpoint.
    const double travel =
        std::hypot(dx, dy) +
        (offset_ + std::abs(shift_)) * std::abs(angle);
    if (!std::isfinite(travel))
      return true;
    if (travel == 0.0)
      return false;
    const int n = std::max(1, static_cast<int>(std::ceil(travel / 0.01)));
    // If numerical drift or an external command has already placed the
    // footprint in contact, allow a command that demonstrably exits the
    // contact. Otherwise the simulator can never recover from that state.
    bool escaped_initial_contact = !collides_at(x, y, yaw, 0.0);
    for (int i = 0; i < n; ++i)
    {
      const double f = (i + 0.5) / n;
      const double sample_x = x + f * dx;
      const double sample_y = y + f * dy;
      const double sample_yaw = yaw + f * angle;
      if (!escaped_initial_contact)
      {
        if (!collides_at(sample_x, sample_y, sample_yaw, 0.0))
          escaped_initial_contact = true;
        continue;
      }
      if (intervalBlockedImpl(
              x + f*dx, y + f*dy, yaw + f*angle,
              dx/n, dy/n, angle/n, travel / (2*n), collides_at))
        return true;
    }
    // A command that never reaches a collision-free sample is still pushing
    // into the obstacle and must remain blocked.
    return !escaped_initial_contact;
  }

  // Refine near misses only. A full 5 mm midpoint bound can otherwise
  // consume all side clearance when moving parallel to a wall.
  template <typename CollidesAt>
  bool intervalBlockedImpl(
      double x, double y, double yaw, double dx, double dy,
      double angle, double bound, const CollidesAt& collides_at) const
  {
    if (!collides_at(x, y, yaw, bound))
      return false;
    // A swept-bound hit only means that the conservative midpoint margin
    // needs refinement. At the finest interval, report the exact footprint
    // collision instead of treating every near miss as blocked.
    if (bound <= 0.0001)
      return collides_at(x, y, yaw, 0.0);
    if (collides_at(x, y, yaw, 0.0))
      return true;
    const auto halfBlocked = [&](double f) {
      return intervalBlockedImpl(
          x + f*dx, y + f*dy, yaw + f*angle,
          dx/2, dy/2, angle/2, bound/2, collides_at);
    };
    return halfBlocked(-0.25) || halfBlocked(0.25);
  }

  bool stepMotionClear(
      double x, double y, double yaw, double dx, double dy,
      double angle) const
  {
    if (step_height_ <= 0.0)
      return false;
    constexpr double kStepSample = 0.01;
    const int sample_count =
        std::max(1, static_cast<int>(std::ceil(step_height_ / kStepSample)));
    // Character-controller style step offset: a blocked horizontal sweep may
    // continue if a small vertical lift clears it without hitting headroom.
    // The height follower remains responsible for the normal base-height
    // trajectory; this only distinguishes climbable risers from high walls.
    for (int i = sample_count; i >= 1; --i)
    {
      const double lift =
          std::min(step_height_, static_cast<double>(i) * kStepSample);
      if (blockedVertical(x, y, yaw, lift))
        continue;
      if (!blockedAtBaseZ(
              x, y, yaw, dx, dy, angle, base_z_ + lift))
        return true;
    }
    return false;
  }
};
}  // namespace scan_planner
