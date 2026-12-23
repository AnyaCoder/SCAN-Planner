# SCAN-Planner Foxy simulation container

This Compose environment runs the unmodified SCAN-Planner core packages in
Ubuntu 20.04 with ROS 2 Foxy:

- `scan_planner_msgs`
- `plan_env`
- `path_searching`
- `bspline_opt`
- `traj_utils`
- `scan_planner`

The virtual environment does not implement its own path planner. The container
builds and runs the same planner, occupancy map, B-spline optimizer and
closed-loop controller used by the robot stack.

`sim_bridge/virtual_scan_sensor` consumes the host GPU ray caster and follows
the real `/LIO/clouds_lidar` contract: 5 Hz, `body` frame, Mid-360 0.5 m blind
range and 3:1 FAST-LIO point filtering, calibrated L1 merge, body-frame
`z <= 1.0 m`, `x/y/z/intensity`, and the current explicit 10 m output cap.
The complete real-robot scan record and cache limitations are in
`~/Astra/astra/sim/patterns/SCAN_METHOD.md` (on A4000:
`/data/AnyaCoder/Astra-runtime/astra/sim/patterns/SCAN_METHOD.md`).

The base image comes from Huawei Cloud SWR. The build prefers the Tsinghua TUNA
mirror for Ubuntu and ROS 2 packages. Because Foxy is end-of-life and TUNA's
Foxy package files currently return HTTP 404, the build probes one known Foxy
package and falls back only to the Tencent mirror when TUNA's software pool is
unavailable. The ROS signing key still comes from TUNA.

## Build and start

```bash
cd /data/AnyaCoder/SCAN-Planner/foxy_ws/sim
export DOCKER_HOST=unix:///data/AnyaCoder/docker-foxy/docker.sock
docker compose build
docker compose up -d
```

On A4000 this Compose project uses a user-owned Docker daemon whose image,
volume, and BuildKit data live under `/data/AnyaCoder/docker-foxy`. Exporting
`DOCKER_HOST` keeps that environment separate from the system Docker daemon.

The first `up` builds the six ROS packages into the `scan_build` and
`scan_install` named volumes. Later starts reuse the Colcon cache.

Enter the environment:

```bash
docker compose exec foxy bash
source /opt/scan/install/setup.bash
```

Verify the installed executables:

```bash
ros2 pkg executables scan_planner
```

Override mirrors or the ROS domain when needed:

```bash
SCAN_SIM_BASE_IMAGE=... \
SCAN_SIM_UBUNTU_MIRROR=... \
SCAN_SIM_ROS_MIRROR=... \
  SCAN_SIM_ROS_FALLBACK_MIRROR=... \
docker compose build
```
