#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"
REMOTE_HOME=${SCAN_REMOTE_HOME:-/home/unitree}
REMOTE_ROOT=${SCAN_REMOTE_ROOT:-$REMOTE_HOME/SCAN-Planner}
REMOTE_GRAPH_WS=${SCAN_REMOTE_GRAPH_WS:-/unitree/module/graph_pid_ws}
REMOTE_FASTLIO_WS=${SCAN_REMOTE_FASTLIO_WS:-$REMOTE_HOME/fastlio_ws}
REMOTE_DDS_CONFIG=${SCAN_REMOTE_DDS_CONFIG:-$REMOTE_HOME/.config/ros2/cyclonedds.xml}
SAVE_MAP_ON_STOP=${SCAN_SAVE_MAP_ON_STOP:-0}
KEEP_VLM_SERVICES=${SCAN_KEEP_VLM_SERVICES:-0}
KEEP_VISUAL_JEV=${SCAN_KEEP_VISUAL_JEV:-0}
STOP_GO2_CORE=0

for arg in "$@"; do
  case "$arg" in
    --stop-go2) STOP_GO2_CORE=1 ;;
    -h|--help)
      cat <<'EOF'
用法: stop_scan_stack.sh [--stop-go2]

默认只停止工作站侧组件和 Go2 的临时辅助服务；Go2 上一组常驻导航服务
（Livox、FAST-LIO2、lio_bridge、SCAN、速度桥、Wi-Fi 桥、L1）继续运行。
只有显式传入 --stop-go2 才会停止这些常驻 systemd 服务。

环境变量:
  SCAN_SAVE_MAP_ON_STOP=1   与 --stop-go2 同用时先调用 /map_save
EOF
      exit 0
      ;;
    *) printf '未知参数: %s\n' "$arg" >&2; exit 2 ;;
  esac
done

remote_stop_group() {
  local name=$1
  local pattern=$2
  local script
  script=$(cat <<'REMOTE'
set -uo pipefail
own=$$
ownpg=$(ps -o pgid= -p "$$" | tr -d ' ')

mapfile -t pgids < <(
  ps -eo pid=,pgid=,args= | awk \
    -v own="$own" \
    -v ownpg="$ownpg" \
    -v pattern="$PATTERN" \
    '$1 != own && $2 != ownpg && $0 ~ pattern {print $2}' | sort -u
)

if ((${#pgids[@]} == 0)); then
  printf '  %s: 无运行进程\n' "$NAME"
  exit 0
fi

printf '  %s: PGID %s\n' "$NAME" "${pgids[*]}"
for pgid in "${pgids[@]}"; do
  kill -TERM -- "-$pgid" 2>/dev/null || true
done

sleep 1
for pgid in "${pgids[@]}"; do
  if kill -0 -- "-$pgid" 2>/dev/null; then
    printf '  %s: PGID %s 未退出，发送 SIGKILL\n' "$NAME" "$pgid"
    kill -KILL -- "-$pgid" 2>/dev/null || true
  fi
done
REMOTE
)

  # shellcheck disable=SC2029
  ssh "$GO2_HOST" "NAME=$(printf '%q' "$name") PATTERN=$(printf '%q' "$pattern") bash -s" \
    <<<"$script"
}

remote_save_map() {
  local script
  script=$(cat <<REMOTE
set +u
source /opt/ros/foxy/setup.bash
source "$REMOTE_GRAPH_WS/install/local_setup.bash" 2>/dev/null || true
source "$REMOTE_FASTLIO_WS/install/local_setup.bash" 2>/dev/null || true
source "$REMOTE_ROOT/install/local_setup.bash" 2>/dev/null || true
set -u
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$REMOTE_DDS_CONFIG
export LD_LIBRARY_PATH=/usr/local/lib:\${LD_LIBRARY_PATH:-}
if ! pgrep -f 'fastlio_mapping|fast_lio mapping\.launch\.py' >/dev/null 2>&1; then
  exit 0
fi
mkdir -p "$REMOTE_ROOT/maps"
timeout 60 ros2 service call /map_save std_srvs/srv/Trigger {}
REMOTE
)
  ssh "$GO2_HOST" bash -s <<<"$script"
}

printf '停止工作站 RViz...\n'
stop_local_pgids "RViz" 'rviz2 .*default.*\.rviz|ros2 launch scan_planner rviz\.launch\.py'

printf '停止工作站 Publish Point 记录器...\n'
stop_local_pgids "Publish Point recorder" 'clicked_waypoint_recorder\.py'

printf '停止工作站 TCP 状态桥...\n'
stop_local_pgids "ProFocus" 'python(3(\.[0-9]+)?)? .*profocus\.node( |$)'
stop_local_pgids "Wi-Fi TCP client" 'scan_wifi_bridge\.py --client'

printf '停止工作站 YOLO 叠框...\n'
stop_local_pgids "YOLO overlay" 'yolo_overlay_node( |$)'

printf '停止工作站前置相机...\n'
front_camera_stop

printf '停止工作站语义分割...\n'
"$SCRIPT_DIR/stop_semantic_scene.sh"

printf '停止工作站 VLM 节点...\n'
if [[ "$KEEP_VLM_SERVICES" == "1" ]]; then
  printf '  保留 VLM、Mission Manager 和 llama.cpp 隧道\n'
else
  stop_local_pgids "Mission Manager" 'mission_manager\.py'
  stop_local_pgids "VLM pixel shadow" 'vlm_pixel_shadow\.py'
  stop_local_pgids "llama.cpp SSH tunnel" \
    'ssh .* -L 8001:127\.0\.0\.1:8001 AnyaCoder@10\.126\.62\.90'
fi

printf '停止 Go2 临时辅助服务...\n'
if ! ssh -o ConnectTimeout=5 "$GO2_HOST" true; then
  printf '错误: 无法 SSH 连接 %s；远端服务未清理\n' "$GO2_HOST" >&2
  exit 1
fi

if [[ "$KEEP_VISUAL_JEV" == "1" ]]; then
  printf '保留 Visual Jev 服务。\n'
else
  GO2_WIFI_HOST="$GO2_WIFI_HOST" "$SCRIPT_DIR/start_visual_jev.sh" --stop || true
  "$SCRIPT_DIR/start_visual_jev_a4000.sh" --stop || true
fi

# 辅助推理、可视化和旧 relay 不属于共享常驻导航链路。
remote_stop_group "YOLO detection server" 'detection_http\.py'
remote_stop_group "Monocular depth" 'mono_depth_server\.py'
remote_stop_group "YOLO detector" '[y]olo_trt'
remote_stop_group "RViz (Go2)" \
  'rviz2 .*default.*\.rviz|ros2 launch scan_planner rviz\.launch\.py'
remote_stop_group "旧 Wi-Fi DDS relay" \
  'native_wifi_relay_cpp\.new --(source|wifi)'

if (( STOP_GO2_CORE == 1 )); then
  printf '停止 Go2 常驻导航服务...\n'
  if [[ "$SAVE_MAP_ON_STOP" == "1" ]]; then
    printf '保存 FAST-LIO2 全局点云...\n'
    remote_save_map || printf '  警告: /map_save 调用失败\n' >&2
  fi
  # shellcheck disable=SC2029
  ssh "$GO2_HOST" "systemctl --user stop ${GO2_CORE_SERVICES[*]}" || \
    printf '错误: Go2 常驻服务未能全部停止\n' >&2
else
  printf '保留 Go2 常驻导航服务；完整停止使用 %s --stop-go2。\n' "$0"
fi

printf '清理完成。\n'
