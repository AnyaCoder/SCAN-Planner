#!/usr/bin/env bash
# shellcheck disable=SC1090,SC1091
set -Eeuo pipefail

# Restart the A4000 virtual SCAN stack and its isolated workstation viewer.
# The physical-robot stack stays on the workstation's default ROS domain.

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
ASTRA_ROOT=${SCAN_ASTRA_ROOT:-$(cd -- "$LOCAL_WS/../.." && pwd)/Astra}
LOCAL_LOG_DIR=${SCAN_VIRTUAL_LOG_DIR:-/tmp/scan_planner_virtual}
LOCAL_DOMAIN=${SCAN_VIRTUAL_ROS_DOMAIN_ID:-87}
LOCAL_DDS_CONFIG=${SCAN_LOCAL_DDS_CONFIG:-$HOME/.config/ros2/cyclonedds.xml}
REMOTE_HOST=${SCAN_A4000_HOST:-AnyaCoder@10.126.56.7}
REMOTE_WS=${SCAN_A4000_WORKSPACE:-/data/AnyaCoder/SCAN-Planner/foxy_ws}
REMOTE_RUNTIME=${SCAN_A4000_RUNTIME:-/data/AnyaCoder/Astra-runtime}
REMOTE_DOCKER_HOST=${SCAN_A4000_DOCKER_HOST:-unix:///data/AnyaCoder/docker-foxy/docker.sock}
REMOTE_GPU=${SCAN_A4000_GPU:-6}
REMOTE_MANIFEST=${1:-$REMOTE_WS/sim/run/resume_episode.json}
CONTAINER_MANIFEST=$REMOTE_MANIFEST

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

[[ -f /opt/ros/foxy/setup.bash ]] || die "缺少 ROS 2 Foxy"
[[ -f "$LOCAL_WS/install/local_setup.bash" ]] || die "缺少 $LOCAL_WS/install/local_setup.bash"
[[ -f "$LOCAL_DDS_CONFIG" ]] || die "缺少 DDS 配置: $LOCAL_DDS_CONFIG"
[[ -n "${DISPLAY:-}" ]] || die "当前终端没有 DISPLAY"

case "$REMOTE_MANIFEST" in
  "$REMOTE_WS"/*)
    CONTAINER_MANIFEST="/workspace/${REMOTE_MANIFEST#"$REMOTE_WS"/}"
    ;;
  *)
    die "episode manifest 必须位于 $REMOTE_WS 下"
    ;;
esac

printf '[1/4] 重启 A4000 GPU 云服务、虚拟 SCAN 栈和 Astra...\n'
ssh -o BatchMode=yes "$REMOTE_HOST" bash -s -- \
  "$REMOTE_WS" "$REMOTE_RUNTIME" "$REMOTE_DOCKER_HOST" \
  "$REMOTE_GPU" "$REMOTE_MANIFEST" "$CONTAINER_MANIFEST" <<'REMOTE'
set -Eeuo pipefail
workspace=$1
runtime=$2
docker_host=$3
gpu=$4
manifest=$5
container_manifest=$6
run_dir="$workspace/sim/run"

export DOCKER_HOST="$docker_host"
docker compose -f "$workspace/sim/compose.yaml" up -d --no-build foxy

while read -r pid; do
  [[ -n "$pid" ]] || continue
  pgid=$(ps -o pgid= -p "$pid" | tr -d ' ')
  [[ -n "$pgid" ]] && kill -TERM -- "-$pgid" 2>/dev/null || true
done < <(pgrep -f '^/usr/bin/python3 /opt/ros/foxy/bin/ros2 launch /workspace/sim/launch/virtual_stack\.launch\.py' || true)

while read -r pid; do
  [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true
done < <(pgrep -f "^$runtime/astra/sim/build/gpu_cloud_server" || true)

for _ in $(seq 1 30); do
  pgrep -f '^/usr/bin/python3 /opt/ros/foxy/bin/ros2 launch /workspace/sim/launch/virtual_stack\.launch\.py' >/dev/null || break
  sleep 0.2
done

rm -f "$run_dir/gpu_cloud.sock"
cd "$workspace/sim"
nohup /usr/bin/python3 serve_gpu_cloud.py \
  --episode "$manifest" \
  --server "$runtime/astra/sim/build/gpu_cloud_server" \
  --library "$runtime/astra/sim/_gpu_lidar.so" \
  --patterns "$runtime/astra/sim/patterns" \
  --socket "$run_dir/gpu_cloud.sock" \
  --device "$gpu" \
  >"$run_dir/gpu_cloud-current.log" 2>&1 </dev/null &
gpu_pid=$!
printf '%s\n' "$gpu_pid" >"$run_dir/gpu_cloud-current.pid"

for _ in $(seq 1 50); do
  if [[ -S "$run_dir/gpu_cloud.sock" ]]; then
    break
  fi
  if ! kill -0 "$gpu_pid" 2>/dev/null; then
    tail -n 80 "$run_dir/gpu_cloud-current.log" >&2
    exit 1
  fi
  sleep 0.2
done
[[ -S "$run_dir/gpu_cloud.sock" ]] || {
  tail -n 80 "$run_dir/gpu_cloud-current.log" >&2
  exit 1
}

docker exec -d scan-planner-foxy-sim-foxy-1 bash -lc \
  "source /opt/ros/foxy/setup.bash
   source /opt/scan/install/setup.bash
   cd /workspace
   exec ros2 launch /workspace/sim/launch/virtual_stack.launch.py episode:='$container_manifest' wifi_bridge:=1 >> /workspace/sim/run/virtual_stack-current.log 2>&1"

for _ in $(seq 1 75); do
  if docker exec scan-planner-foxy-sim-foxy-1 pgrep -f \
      '^/usr/bin/python3 /workspace/tools/scan_wifi_bridge\.py --server' >/dev/null 2>&1; then
    exit 0
  fi
  sleep 0.2
done
tail -n 100 "$run_dir/virtual_stack-current.log" >&2
exit 1
REMOTE

if [[ ${SCAN_SKIP_ASTRA_RESTART:-0} != 1 ]]; then
  read -r scene_id episode_id < <(
    ssh -o BatchMode=yes "$REMOTE_HOST" /usr/bin/python3 - "$REMOTE_MANIFEST" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    manifest = json.load(stream)
print(manifest["scene_id"], manifest["episode_id"])
PY
  )
  [[ -n "${scene_id:-}" && -n "${episode_id:-}" ]] || \
    die "无法从 episode manifest 读取 scene_id/episode_id"
  "$ASTRA_ROOT/tools/start-sim-astra" "$scene_id" "$episode_id"
fi

printf '[2/4] 重启虚拟桥接和候选点发布...\n'
for pid in $(pgrep -f \
    '^/usr/bin/python3 /home/anyacoder/SCAN-Planner/foxy_ws/tools/scan_wifi_bridge\.py --client --host 10\.126\.56\.7 ' || true); do
  kill -TERM "$pid" 2>/dev/null || true
done
for pid in $(pgrep -f \
    '^/usr/bin/python3 -u /home/anyacoder/Astra/tools/astra_rviz_candidates\.py$' || true); do
  kill -TERM "$pid" 2>/dev/null || true
done

for pid in $(pgrep -f \
    '^(/usr/bin/python3 /opt/ros/foxy/bin/ros2 launch scan_planner rviz\.launch\.py|/opt/ros/foxy/lib/rviz2/rviz2 )' || true); do
  if tr '\0' '\n' <"/proc/$pid/environ" 2>/dev/null | \
      grep -qx "ROS_DOMAIN_ID=$LOCAL_DOMAIN"; then
    kill -TERM "$pid" 2>/dev/null || true
  fi
done
sleep 0.5

mkdir -p "$LOCAL_LOG_DIR"
setsid -f bash -c "
  source /opt/ros/foxy/setup.bash
  source '$LOCAL_WS/install/local_setup.bash'
  export ROS_DOMAIN_ID=$LOCAL_DOMAIN
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
  export ROS_LOCALHOST_ONLY=0
  export DISPLAY=$DISPLAY
  exec /usr/bin/python3 '$SCRIPT_DIR/scan_wifi_bridge.py' \
    --client --host '${REMOTE_HOST#*@}' --port 9000 --topics rviz
" >"$LOCAL_LOG_DIR/wifi_bridge.log" 2>&1 </dev/null

setsid -f bash -c "
  source /opt/ros/foxy/setup.bash
  source '$LOCAL_WS/install/local_setup.bash'
  export ROS_DOMAIN_ID=$LOCAL_DOMAIN
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
  export ROS_LOCALHOST_ONLY=0
  export ASTRA_STATE_URL=http://'${REMOTE_HOST#*@}':10002/state
  exec /usr/bin/python3 -u '$ASTRA_ROOT/tools/astra_rviz_candidates.py'
" >"$LOCAL_LOG_DIR/candidates.log" 2>&1 </dev/null

printf '[3/4] 通过 rviz.launch.py 启动 RViz...\n'
setsid -f bash -c "
  source /opt/ros/foxy/setup.bash
  source '$LOCAL_WS/install/local_setup.bash'
  export ROS_DOMAIN_ID=$LOCAL_DOMAIN
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
  export ROS_LOCALHOST_ONLY=0
  export DISPLAY=$DISPLAY
  export LD_LIBRARY_PATH=/usr/local/lib:\${LD_LIBRARY_PATH:-}
  cd '$LOCAL_WS'
  exec ros2 launch scan_planner rviz.launch.py rviz_config:=real
" >"$LOCAL_LOG_DIR/rviz.log" 2>&1 </dev/null

set +u
source /opt/ros/foxy/setup.bash
source "$LOCAL_WS/install/local_setup.bash"
set -u
export ROS_DOMAIN_ID="$LOCAL_DOMAIN"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
export ROS_LOCALHOST_ONLY=0
export ASTRA_STATE_URL="http://${REMOTE_HOST#*@}:10002/state"
ros2 daemon stop >/dev/null 2>&1 || true

for _ in $(seq 1 40); do
  if pgrep -f '^/opt/ros/foxy/lib/rviz2/rviz2 -d .*default_real\.rviz' >/dev/null; then
    break
  fi
  sleep 0.5
done
pgrep -f '^/opt/ros/foxy/lib/rviz2/rviz2 -d .*default_real\.rviz' >/dev/null || {
  tail -n 80 "$LOCAL_LOG_DIR/rviz.log" >&2
  die "RViz 未能启动"
}

for _ in $(seq 1 20); do
  if timeout 3 ros2 param get /rviz2 grid_map.body_height 2>/dev/null | \
      grep -q 'Double value is:'; then
    break
  fi
  sleep 0.5
done
timeout 5 ros2 param get /rviz2 grid_map.body_height | grep -q '0.4' || \
  die "RViz 未加载 grid_map.body_height"
timeout 5 ros2 param get /rviz2 grid_map.resolution | grep -q '0.05' || \
  die "RViz 未加载 grid_map.resolution"

printf '[4/4] 验证虚拟数据流...\n'
/usr/bin/python3 - <<'PY'
import json
import math
import os
import sys
import time
from urllib.request import ProxyHandler, build_opener

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import MarkerArray

rclpy.init()
node = Node("astra_virtual_rviz_startup_check")
counts = {"tf": 0, "cloud": 0, "map": 0, "candidates": 0}
markers = {"count": 0}
odometry = {"pose": None}
http = build_opener(ProxyHandler({}))
best_effort = QoSProfile(
    depth=5,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)


def update(name):
    def callback(message):
        counts[name] += 1
        if name == "candidates":
            markers["count"] = sum(
                len(marker.points)
                for marker in message.markers
                if marker.ns == "astra_candidates"
            )
    return callback


node.create_subscription(TFMessage, "/tf", update("tf"), 10)
node.create_subscription(
    PointCloud2, "/LIO/clouds_lidar", update("cloud"), best_effort)
node.create_subscription(
    PointCloud2, "/grid_map/occupancy", update("map"), best_effort)
node.create_subscription(
    MarkerArray, "/astra/candidates", update("candidates"), 10)
node.create_subscription(
    Odometry,
    "/LIO/odom_vehicle",
    lambda message: odometry.__setitem__(
        "pose",
        (
            message.pose.pose.position.x,
            message.pose.pose.position.y,
            message.pose.pose.position.z,
        ),
    ),
    best_effort,
)

deadline = time.monotonic() + 12.0
while time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=0.2)
    if (
        counts["tf"] >= 10
        and counts["cloud"] >= 3
        and counts["map"] >= 1
        and counts["candidates"] >= 2
        and markers["count"] > 0
        and odometry["pose"] is not None
    ):
        break

pose_error = math.inf
if odometry["pose"] is not None:
    with http.open(
        os.environ["ASTRA_STATE_URL"],
        timeout=5.0,
    ) as response:
        state = json.load(response)
    live_pose = (state.get("live") or {}).get("pose") or {}
    astra_pose = (
        float(live_pose.get("x", math.nan)),
        float(live_pose.get("y", math.nan)),
        float(live_pose.get("z", math.nan)),
    )
    pose_error = max(
        abs(left - right)
        for left, right in zip(odometry["pose"], astra_pose)
    )

print(
    "   消息: "
    + " ".join(f"{name}={value}" for name, value in counts.items())
    + f" marker_count={markers['count']} pose_error={pose_error:.4f}"
)
failed = not (
    counts["tf"] >= 10
    and counts["cloud"] >= 3
    and counts["map"] >= 1
    and counts["candidates"] >= 2
    and markers["count"] > 0
    and pose_error <= 0.35
)
node.destroy_node()
rclpy.shutdown()
if failed:
    sys.exit(1)
PY

printf '虚拟环境和 RViz 已启动。\n'
printf '  Astra: http://%s:10002/\n' "${REMOTE_HOST#*@}"
printf '  ROS domain: %s\n' "$LOCAL_DOMAIN"
printf '  日志: %s\n' "$LOCAL_LOG_DIR"
