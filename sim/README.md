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
The virtual launch uses `$SCAN_SIM_DATA_ROOT/astra/sim/scenes/go2_room.obj`
for the default room and the episode scene cache for MP3D. The kinematic
node reclips triangles to the current body slab after height changes and
checks both swept cylinders before integrating commands, including lateral,
turning, and vertical motion. If a combined command is blocked, safe rotation
and safe translation are checked independently before stopping motion.
When horizontal translation is blocked, the simulator searches along the
movement direction for the nearest supported higher tread within the existing
`max_step_height + terrain_step_tolerance` budget and snaps only to a
collision-free landing. A blocked horizontal sweep also probes the smallest
hypothetical lift that clears it, then commits that lift together with the
horizontal motion so the actual collision slab matches the probe. If a height
correction still reaches a side wall, `escapeWithoutReverseAtBaseZ` searches only
the forward semicircle in 15-degree steps for the shortest direct exit before
committing the lift. No candidate has a backward component, so a wall spanning
the front blocks the correction instead of backing the base up, and existing
contacts are never moved automatically.
The simulator overrides the planner profile in
`sim/config/virtual_runtime.yaml`. The planner, RViz markers and motion
checks share a radius of 0.215 m and center offset of 0.20 m. The
simulator shifts the base origin by −0.035 m, placing the centers at
+0.165 and −0.235 m along the base x axis. The front
disc covers the calibrated camera and folded front legs. The rear disc
covers the bent rear knees in the standing pose. The overlap is 0.158 m
wide at the narrowest point, covering the 0.0935 m URDF trunk box.
Legs can extend outside these discs while walking. The rounded ends give
an overall length of 0.83 m and maximum width of 0.43 m. Allow extra
clearance for the 5 cm grid and steering. Near obstacles the simulator
refines the swept intervals to reduce false stops. The contact slab is
−0.32 to +0.08 m relative to the base, leaving 8 cm for floor variation.
The planning inflation and RViz markers retain their 0.50 m height.
Standalone launches without
`collision_scene` keep free integration.

From the Foxy workspace root, run the ROS-independent geometry checks with

```bash
mkdir -p build
g++ -std=c++17 -O3 -I/usr/include/eigen3 sim/tests/test_go2_collision.cpp -o build/test_go2_collision
build/test_go2_collision ~/Astra/astra/sim/scenes/go2_room.obj
```

## Workstation viewer

The simulated Astra page runs at `http://10.126.56.7:10002/` on the A4000
with `ASTRA_WEB_HOST=10.126.56.7` and `--port 10002`. The workstation's
`127.0.0.1:10002` belongs to the physical robot. Run these commands from
the Foxy workspace root with the virtual bridge listening on the A4000.
Keep all three processes in the same isolated domain.

Restart the complete virtual viewer stack with one command:

```bash
./tools/start_virtual_rviz.sh
```

The script restarts the A4000 GPU cloud service, virtual SCAN stack and Astra,
then starts the domain-87 bridge client, Astra candidate publisher and RViz.
It starts RViz through `rviz.launch.py` so the `2.5D Goal Pose` tool receives
the planner's body-height and grid-resolution parameters, and it fails if the
virtual pose and Astra pose diverge. Override
`SCAN_A4000_HOST`, `SCAN_VIRTUAL_ROS_DOMAIN_ID`, or pass a remote episode
manifest path when needed.

```bash
source /opt/ros/foxy/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=87 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/.config/ros2/cyclonedds.xml"
unset ROS_LOCALHOST_ONLY
/usr/bin/python3 tools/scan_wifi_bridge.py --client --host 10.126.56.7 --port 9000 --topics rviz &
ASTRA_STATE_URL=http://10.126.56.7:10002/state /usr/bin/python3 ~/Astra/tools/astra_rviz_candidates.py &
rviz2 -d "$PWD/src/planner/plan_manage/launch/default_real.rviz"
```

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
