#pragma once

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "lio_sc_pgo/scancontext/KDTreeVectorOfVectorsAdaptor.h"

namespace lio_sc_pgo
{

using SCPointType = pcl::PointXYZI;
using KeyMat = std::vector<std::vector<float>>;
using InvKeyTree = KDTreeVectorOfVectorsAdaptor<KeyMat, float>;

float xy2theta(float x, float y);
Eigen::MatrixXd circshift(const Eigen::MatrixXd & matrix, int num_shift);
std::vector<float> eig2stdvec(const Eigen::MatrixXd & eig_matrix);

class SCManager
{
public:
  SCManager(
    double lidar_height = 0.0,
    double max_radius = 80.0,
    double distance_threshold = 0.2,
    int exclude_recent = 30);

  Eigen::MatrixXd makeScancontext(
    const pcl::PointCloud<SCPointType> & scan_down) const;
  Eigen::MatrixXd makeRingkeyFromScancontext(
    const Eigen::MatrixXd & descriptor) const;
  Eigen::MatrixXd makeSectorkeyFromScancontext(
    const Eigen::MatrixXd & descriptor) const;

  int fastAlignUsingVkey(
    const Eigen::MatrixXd & vkey1,
    const Eigen::MatrixXd & vkey2) const;
  double distDirectSC(
    const Eigen::MatrixXd & scan_context1,
    const Eigen::MatrixXd & scan_context2) const;
  std::pair<double, int> distanceBtnScanContext(
    const Eigen::MatrixXd & scan_context1,
    const Eigen::MatrixXd & scan_context2) const;

  void makeAndSaveScancontextAndKeys(
    const pcl::PointCloud<SCPointType> & scan_down);

  // Searches only descriptors that existed at query_index, excluding the most
  // recent exclude_recent_ frames. Returns the candidate keyframe index and
  // the Scan Context yaw shift in radians.
  std::pair<int, float> detectLoopClosureID(std::size_t query_index);

  // Drop descriptors and ring keys that have been marginalized from the
  // bounded pose-graph window.
  void popOldest(std::size_t count);

  void setSCdistThres(double distance_threshold);
  void setMaximumRadius(double max_radius);
  std::size_t size() const;

private:
  static constexpr int kRings = 20;
  static constexpr int kSectors = 60;
  static constexpr int kCandidatesFromTree = 3;
  static constexpr double kSearchRatio = 0.1;
  static constexpr double kUnitSectorAngleDegrees =
    360.0 / static_cast<double>(kSectors);

  double lidar_height_;
  double max_radius_;
  double distance_threshold_;
  int exclude_recent_;

  std::vector<Eigen::MatrixXd> polarcontexts_;
  KeyMat ringkey_vectors_;
};

}  // namespace lio_sc_pgo
