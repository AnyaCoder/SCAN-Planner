#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/foxy/setup.bash

build_base=${SCAN_BUILD_BASE:-/opt/scan/build}
install_base=${SCAN_INSTALL_BASE:-/opt/scan/install}

if [[ ${SCAN_AUTO_BUILD:-1} == 1 ]]; then
  mkdir -p "$build_base" "$install_base"
  colcon build \
    --base-paths /workspace/src/planner /workspace/sim \
    --packages-select \
      scan_planner_msgs \
      plan_env \
      path_searching \
      uniform_bspline \
      bspline_opt \
      traj_utils \
      scan_planner \
      sim_bridge \
    --build-base "$build_base" \
    --install-base "$install_base" \
    --symlink-install \
    --cmake-args \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_TESTING=OFF \
      -DSCAN_BUILD_VISUAL_TOOLS=OFF
fi

if [[ -f "${install_base}/setup.bash" ]]; then
  source "${install_base}/setup.bash"
fi

exec "$@"
