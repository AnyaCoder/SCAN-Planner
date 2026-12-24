#pragma once

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace scan_planner
{
// Fixed-height kinematic simulation. Clip static triangles once to the body
// slab. The resulting convex polygons include vertical walls (line segments).
class Go2Collision
{
  using Point = Eigen::Vector2d;
  using Vertex = Eigen::Vector3d;
  struct Polygon
  {
    Eigen::AlignedBox2d bounds;
    std::vector<Point> vertices;
  };
  std::vector<Polygon> polygons_;
  double bottom_, top_, radius_, offset_, shift_;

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
  Go2Collision(double base_z, double radius, double offset, double down, double up,
               double shift = 0.0, double height = 0.40)
      : bottom_(base_z - down + 0.08), top_(std::min(base_z + up, bottom_ + height)),
        radius_(radius), offset_(offset), shift_(shift)
  {
    if (!std::isfinite(shift) || !(radius > offset && offset >= 0 && down > 0.08 && up >= 0 && height > 0))
      throw std::runtime_error("Invalid Go2 footprint");
  }

  void load(const std::string& path, const std::vector<double>& transform)
  {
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
    if (std::max({a.z(), b.z(), c.z()}) < bottom_ ||
        std::min({a.z(), b.z(), c.z()}) > top_) return;
    auto clipped = clip(clip({a,b,c}, bottom_, 1), top_, -1);
    if (clipped.empty()) return;
    Polygon poly;
    for (const auto& v : clipped)
    {
      poly.vertices.push_back(v.head<2>());
      poly.bounds.extend(poly.vertices.back());
    }
    polygons_.push_back(std::move(poly));
  }

  bool collides(double x, double y, double yaw, double margin = 0) const
  {
    const Point axis(std::cos(yaw), std::sin(yaw));
    const Point p = Point(x, y) + shift_ * axis;
    const Point offset = offset_ * axis;
    const double radius = radius_ + margin;
    const double radius2 = radius * radius;
    const Point extent = offset.cwiseAbs() + Point::Constant(radius);
    const Eigen::AlignedBox2d box(p - extent, p + extent);
    const std::array<Point, 2> centers{p + offset, p - offset};
    for (const auto& poly : polygons_)
    {
      if (!box.intersects(poly.bounds)) continue;
      for (const auto& center : centers)
      {
        if (poly.bounds.squaredExteriorDistance(center) > radius2) continue;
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
          if ((rel - t * edge).squaredNorm() <= radius2) return true;
          a = b;
        }
        if (positive != negative) return true;
      }
    }
    return false;
  }

  bool blocked(double x, double y, double yaw, double dx, double dy, double angle) const
  {
    // Bound travel of each disc center and cover each interval at its midpoint.
    const double travel = std::hypot(dx, dy) + (offset_ + std::abs(shift_)) * std::abs(angle);
    if (!std::isfinite(travel)) return true;
    if (travel == 0) return false;
    const int n = std::max(1, static_cast<int>(std::ceil(travel / 0.01)));
    // If numerical drift or an external command has already placed the
    // footprint in contact, allow a command that demonstrably exits the
    // contact. Otherwise the simulator can never recover from that state.
    bool escaped_initial_contact = !collides(x, y, yaw);
    for (int i = 0; i < n; ++i)
    {
      const double f = (i + 0.5) / n;
      const double sample_x = x + f * dx;
      const double sample_y = y + f * dy;
      const double sample_yaw = yaw + f * angle;
      if (!escaped_initial_contact)
      {
        if (!collides(sample_x, sample_y, sample_yaw))
          escaped_initial_contact = true;
        continue;
      }
      if (intervalBlocked(x + f*dx, y + f*dy, yaw + f*angle,
                          dx/n, dy/n, angle/n, travel / (2*n))) return true;
    }
    // A command that never reaches a collision-free sample is still pushing
    // into the obstacle and must remain blocked.
    return !escaped_initial_contact;
  }

 private:
  // Refine near misses only. A full 5 mm midpoint bound can otherwise
  // consume all side clearance when moving parallel to a wall.
  bool intervalBlocked(double x, double y, double yaw, double dx, double dy,
                       double angle, double bound) const
  {
    if (!collides(x, y, yaw, bound)) return false;
    // A swept-bound hit only means that the conservative midpoint margin
    // needs refinement. At the finest interval, report the exact footprint
    // collision instead of treating every near miss as blocked.
    if (bound <= 0.0001) return collides(x, y, yaw);
    if (collides(x, y, yaw)) return true;
    const auto halfBlocked = [&](double f) {
      return intervalBlocked(x + f*dx, y + f*dy, yaw + f*angle,
                             dx/2, dy/2, angle/2, bound/2);
    };
    return halfBlocked(-0.25) || halfBlocked(0.25);
  }
};
}  // namespace scan_planner
