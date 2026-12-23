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

MP3D runs consume the normalized episode manifest produced by Astra's importer.
The manifest is the single source for the start pose and scene transform:

- Astra loads the manifest when `ASTRA_SIM_EPISODE` is set.
- The host GPU cloud service receives the manifest's scene cache and
  `world_from_scene` transform.
- The virtual stack receives the same manifest and initializes
  `go2_kinematic_sim` with its normalized start position and yaw.
- `virtual_scan_sensor` also publishes a coherent live pose snapshot to
  `sim/run/agent_pose.bin`; Astra reads that same file for its camera and
  point-cloud views while RViz moves the virtual robot.

The data mount keeps absolute scene-cache paths identical inside the
container. On A4000, for the pilot episode:

```bash
cd /data/AnyaCoder/SCAN-Planner/foxy_ws/sim
export SCAN_SIM_EPISODE=/data/AnyaCoder/Astra-runtime/astra/sim/worlds/mp3d/zsNo4HB9uLZ_episode_1.json
export DOCKER_HOST=unix:///data/AnyaCoder/docker-foxy/docker.sock

python3 serve_gpu_cloud.py \
  --episode "$SCAN_SIM_EPISODE" \
  --server /data/AnyaCoder/Astra-runtime/astra/sim/build/gpu_cloud_server \
  --library /data/AnyaCoder/Astra-runtime/astra/sim/_gpu_lidar.so \
  --patterns /data/AnyaCoder/Astra-runtime/astra/sim/patterns \
  --socket /data/AnyaCoder/SCAN-Planner/foxy_ws/sim/run/gpu_cloud.sock \
  --device 6 &

docker compose up -d
docker compose exec foxy bash -lc '
  source /opt/ros/foxy/setup.bash
  source /opt/scan/install/setup.bash
  exec ros2 launch /workspace/sim/launch/virtual_stack.launch.py \
    episode:="/data/AnyaCoder/Astra-runtime/astra/sim/worlds/mp3d/zsNo4HB9uLZ_episode_1.json"
'
```

Without `SCAN_SIM_EPISODE`, the existing zero start pose is unchanged.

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
