#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
STOP_SCRIPT="$SCRIPT_DIR/stop_scan_stack.sh"
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"

REMOTE_HOME=${SCAN_REMOTE_HOME:-/home/unitree}
REMOTE_ROOT=${SCAN_REMOTE_ROOT:-$REMOTE_HOME/SCAN-Planner}
REMOTE_GRAPH_WS=${SCAN_REMOTE_GRAPH_WS:-/unitree/module/graph_pid_ws}
REMOTE_FASTLIO_WS=${SCAN_REMOTE_FASTLIO_WS:-$REMOTE_HOME/fastlio_ws}
REMOTE_AUTONOMY_WS=${SCAN_REMOTE_AUTONOMY_WS:-$REMOTE_HOME/autonomy_stack_go2}
REMOTE_LOG_DIR=${SCAN_REMOTE_LOG_DIR:-/tmp/scan_planner_logs}
LOCAL_LOG_DIR=${SCAN_LOCAL_LOG_DIR:-/tmp/scan_planner_local_logs}
LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
ROS_DOMAIN_ID=${SCAN_ROS_DOMAIN_ID:-0}
CLICKED_WAYPOINTS_ENABLE=${SCAN_CLICKED_WAYPOINTS_ENABLE:-auto}
CLICKED_WAYPOINTS_FILE=${SCAN_CLICKED_WAYPOINTS_FILE:-$LOCAL_WS/maps/clicked_waypoints.yaml}
CLICKED_WAYPOINTS_Z=${SCAN_CLICKED_WAYPOINTS_Z:-0.4}
CLICKED_WAYPOINTS_DRIVE=${SCAN_CLICKED_WAYPOINTS_DRIVE:-0}
YOLO_ENABLE=${SCAN_YOLO_ENABLE:-0}
SEMANTIC_ENABLE=${SCAN_SEMANTIC_ENABLE:-0}
VLM_ENABLE=${SCAN_VLM_ENABLE:-1}
JEV_ENABLE=${SCAN_JEV_ENABLE:-${SCAN_JEV_NAVIGATION:-0}}
PROFOCUS_ENABLE=${SCAN_PROFOCUS:-0}
if [[ "$PROFOCUS_ENABLE" == "1" ]]; then
  VLM_ENABLE=0
  CLICKED_WAYPOINTS_ENABLE=0
  export SCAN_PROFOCUS=1
fi
LOCAL_DDS_CONFIG=${SCAN_LOCAL_DDS_CONFIG:-$HOME/.config/ros2/cyclonedds.xml}
REMOTE_DDS_CONFIG=${SCAN_REMOTE_DDS_CONFIG:-$REMOTE_HOME/.config/ros2/cyclonedds.xml}
LOCAL_PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}
REMOTE_PYTHON_EXECUTABLE=${SCAN_REMOTE_PYTHON:-/usr/bin/python3}
BRIDGE_PORT=${SCAN_BRIDGE_PORT:-9000}
VISUAL_JEV_HOST=${SCAN_VISUAL_JEV_HOST:-10.126.56.7}
VISUAL_JEV_SERVER_HOST=${SCAN_VISUAL_JEV_SERVER_HOST:-AnyaCoder@10.126.56.7}
VISUAL_JEV_GPU=${SCAN_VISUAL_JEV_GPU:-0}
VISUAL_JEV_PORT=${SCAN_VISUAL_JEV_PORT:-8771}

export ROS_DOMAIN_ID

CLEANUP_ON_FAILURE=0

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

front_camera_defaults || die "SCAN_CAMERA_ENABLE 只能是 1/0: $CAMERA_ENABLE"
case "$YOLO_ENABLE" in
  1|true|on) YOLO_ENABLED=1 ;;
  0|false|off) YOLO_ENABLED=0 ;;
  *) die "SCAN_YOLO_ENABLE 只能是 1/0: $YOLO_ENABLE" ;;
esac
case "$SEMANTIC_ENABLE" in
  1|true|on) SEMANTIC_ENABLED=1 ;;
  0|false|off) SEMANTIC_ENABLED=0 ;;
  *) die "SCAN_SEMANTIC_ENABLE 只能是 1/0: $SEMANTIC_ENABLE" ;;
esac
case "$VLM_ENABLE" in
  1|true|on) VLM_ENABLED=1 ;;
  0|false|off) VLM_ENABLED=0 ;;
  *) die "SCAN_VLM_ENABLE 只能是 1/0: $VLM_ENABLE" ;;
esac
case "$JEV_ENABLE" in
  1|true|on) JEV_ENABLED=1 ;;
  0|false|off) JEV_ENABLED=0 ;;
  *) die "SCAN_JEV_ENABLE 只能是 1/0: $JEV_ENABLE" ;;
esac
export SCAN_JEV_NAVIGATION=$JEV_ENABLED
cleanup_on_exit() {
  local rc=$?
  if (( rc != 0 && CLEANUP_ON_FAILURE == 1 )); then
    printf '\n启动未完成，正在清理已拉起的服务...\n' >&2
    "$STOP_SCRIPT" || true
  fi
  exit "$rc"
}
trap cleanup_on_exit EXIT

remote_env() {
  cat <<EOF
set -e
source /opt/ros/foxy/setup.bash
source "$REMOTE_GRAPH_WS/install/local_setup.bash"
source "$REMOTE_FASTLIO_WS/install/local_setup.bash"
source "$REMOTE_AUTONOMY_WS/install/local_setup.bash"
source "$REMOTE_ROOT/install/local_setup.bash"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=$ROS_DOMAIN_ID
export CYCLONEDDS_URI=file://$REMOTE_DDS_CONFIG
export LD_LIBRARY_PATH=/usr/local/lib:\${LD_LIBRARY_PATH:-}
EOF
}

remote_run() {
  local body=$1
  local script
  script=$(printf '%s\n%s\n' "$(remote_env)" "$body")
  ssh "$GO2_HOST" bash -s <<<"$script"
}

start_remote() {
  local name=$1
  local workdir=$2
  local command=$3
  local log="$REMOTE_LOG_DIR/$name.log"
  local body
  body=$(cat <<EOF
mkdir -p $(printf '%q' "$REMOTE_LOG_DIR")
setsid -f bash -c $(printf '%q' "cd $(printf '%q' "$workdir") && exec $command") \
  >$(printf '%q' "$log") 2>&1 </dev/null
printf 'started %s\n' $(printf '%q' "$name")
printf 'log %s\n' $(printf '%q' "$log")
EOF
)
  remote_run "$body"
}

start_local() {
  local name=$1
  local command=$2
  local log="$LOCAL_LOG_DIR/$name.log"
  mkdir -p "$LOCAL_LOG_DIR"
  setsid -f bash -c "cd $(printf '%q' "$LOCAL_WS") && exec $command" \
    >"$log" 2>&1 </dev/null
  printf 'started %s\nlog %s\n' "$name" "$log"
}

open_local_terminal() {
  local title=$1
  local body=$2
  local error_file
  error_file=$(mktemp)
  if command -v gnome-terminal >/dev/null 2>&1; then
    # The persistent GNOME Terminal server can keep a stale screen object.
    # A private server is slower to start but reliable after desktop restarts.
    # Run it detached because --disable-factory waits for the terminal to close.
    setsid -f gnome-terminal --disable-factory --title="$title" \
      --working-directory="$LOCAL_WS" -- bash -c "$body" \
      >/dev/null 2>"$error_file" || true
    sleep 0.5
    if ! grep -Fq 'Error creating terminal' "$error_file"; then
      rm -f "$error_file"
      return 0
    fi
    cat "$error_file" >&2 || true
  fi
  if command -v x-terminal-emulator >/dev/null 2>&1; then
    setsid -f bash -c \
      "cd $(printf '%q' "$LOCAL_WS") && exec x-terminal-emulator -e bash -c $(printf '%q' "$body")" \
      >/dev/null 2>"$error_file" || true
    sleep 0.5
    if ! grep -Fq 'Error creating terminal' "$error_file"; then
      rm -f "$error_file"
      return 0
    fi
    cat "$error_file" >&2 || true
  fi
  rm -f "$error_file"
  return 1
}

wait_for_remote_topic() {
  local topic=$1
  local timeout_s=$2
  local body
  body=$(cat <<EOF
deadline=\$((SECONDS + $timeout_s))
while (( SECONDS < deadline )); do
  if timeout 4 ros2 topic list --no-daemon --spin-time 1 2>/dev/null | grep -Fxq -- $(printf '%q' "$topic"); then
    exit 0
  fi
  sleep 1
done
exit 1
EOF
)
  remote_run "$body"
}

wait_for_remote_node() {
  local node=$1
  local timeout_s=$2
  local body
  body=$(cat <<EOF
deadline=\$((SECONDS + $timeout_s))
while (( SECONDS < deadline )); do
  if timeout 4 ros2 node list --no-daemon --spin-time 1 2>/dev/null | grep -Fxq -- $(printf '%q' "$node"); then
    exit 0
  fi
  sleep 1
done
exit 1
EOF
)
  remote_run "$body"
}

wait_for_remote_log() {
  local unit=$1
  local needle=$2
  local timeout_s=$3
  local body
  body=$(cat <<EOF
deadline=\$((SECONDS + $timeout_s))
while (( SECONDS < deadline )); do
  if journalctl --user -u $(printf '%q' "$unit") -b --no-pager -o cat 2>/dev/null |
      grep -Fq -- $(printf '%q' "$needle"); then
    exit 0
  fi
  sleep 1
done
exit 1
EOF
)
  remote_run "$body"
}

ensure_remote_core() {
  local body
  body=$(cat <<EOF
systemctl --user start ${GO2_CORE_SERVICES[*]}
deadline=\$((SECONDS + 20))
while (( SECONDS < deadline )); do
  if ss -ltnH 2>/dev/null | grep -Fq ":$BRIDGE_PORT "; then
    exit 0
  fi
  sleep 1
done
exit 1
EOF
)
  remote_run "$body"
}

wait_for_local_log() {
  local log=$1
  local needle=$2
  local timeout_s=$3
  local deadline=$((SECONDS + timeout_s))
  while (( SECONDS < deadline )); do
    if [[ -f "$log" ]] && grep -Fq -- "$needle" "$log"; then
      return 0
    fi
    sleep 1
  done
  return 1
}

show_remote_unit() {
  local unit=$1
  printf '\n--- %s ---\n' "$unit" >&2
  remote_run "journalctl --user -u $(printf '%q' "$unit") -n 80 --no-pager 2>/dev/null || true" >&2 || true
}

local_rviz_running() {
  pgrep -f 'rviz2 .*default.*\.rviz|ros2 launch scan_planner rviz\.launch\.py|scan_wifi_bridge\.py --client|clicked_waypoint_recorder\.py' >/dev/null 2>&1 || \
    front_camera_relay_running || front_camera_decoder_running
}

clicked_waypoints_enabled() {
  case "$CLICKED_WAYPOINTS_ENABLE" in
    1|true|on) return 0 ;;
    0|false|off) return 1 ;;
    auto) return 0 ;;
    *)
      die "SCAN_CLICKED_WAYPOINTS_ENABLE 只能是 auto/1/0: $CLICKED_WAYPOINTS_ENABLE"
      ;;
  esac
}

check_dds_config() {
  local route local_ip local_iface local_cfg
  route=$(ip -4 route get "$GO2_WIFI_HOST" 2>/dev/null || true)
  local_ip=$(awk '{for (i = 1; i <= NF; ++i) if ($i == "src") {print $(i + 1); exit}}' <<<"$route")
  local_iface=$(awk '{for (i = 1; i <= NF; ++i) if ($i == "dev") {print $(i + 1); exit}}' <<<"$route")

  [[ -n "$local_ip" && -n "$local_iface" ]] || \
    die "找不到到 $GO2_WIFI_HOST 的路由，请先连接 Go2 WiFi"

  local_cfg=$LOCAL_DDS_CONFIG
  [[ -f "$local_cfg" ]] || die "缺少工作站 DDS 配置: $local_cfg"
  grep -Fq -- 'name="lo"' "$local_cfg" || \
    die "工作站 DDS 配置未绑定 lo: $local_cfg"
  if grep -Fq -- 'name="wlan0"' "$local_cfg" || grep -Fq -- 'name="wl' "$local_cfg"; then
    die "工作站 DDS 不得绑定 Wi-Fi，只应绑定 lo: $local_cfg"
  fi

  # shellcheck disable=SC2029
  if ! ssh "$GO2_HOST" \
    "test -f '$REMOTE_DDS_CONFIG' && \
     grep -Fq -- 'name=\"eth0\"' '$REMOTE_DDS_CONFIG' && \
     ! grep -Fq -- 'name=\"wlan0\"' '$REMOTE_DDS_CONFIG'"; then
    die "Go2 DDS 配置必须只绑定 eth0: $REMOTE_DDS_CONFIG"
  fi

  printf 'DDS: Go2 eth0 <-> 工作站 lo；TCP 桥经 Wi-Fi %s (%s) -> %s:%s\n' \
    "$local_iface" "$local_ip" "$GO2_WIFI_HOST" "$BRIDGE_PORT"
  if command -v iw >/dev/null 2>&1 && iw dev "$local_iface" get power_save 2>/dev/null | grep -q on; then
    printf '警告: %s 开启了 Wi-Fi 省电，TCP 延迟会抖动。建议:\n' "$local_iface" >&2
    printf '  nmcli connection modify <Go2连接名> 802-11-wireless.powersave 2 && nmcli connection up <Go2连接名>\n' >&2
  fi
}

go2_campus_state() {
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$GO2_HOST" 'bash -s' \
    2>/dev/null <<'REMOTE' | tail -n 1
set -u
if ! ip -4 -o addr show dev wlan1 2>/dev/null | grep -q 'inet '; then
  printf 'no-link\n'
  exit 0
fi
code="$(curl --interface wlan1 --noproxy '*' --silent --show-error \
  --connect-timeout 4 --max-time 8 -o /dev/null -w '%{http_code}' \
  http://connectivitycheck.gstatic.com/generate_204 2>/dev/null)" || {
  printf 'unreachable\n'
  exit 0
}
if [ "$code" = '204' ]; then
  printf 'online\n'
else
  printf 'unauthenticated\n'
fi
REMOTE
}

check_go2_campus_network() {
  local state
  if ! state="$(go2_campus_state)"; then
    printf '警告: 无法检查 Go2 校园网状态；继续启动 Go2 热点链路。\n' >&2
    return 0
  fi
  if [[ "$state" == "unauthenticated" || "$state" == "unreachable" ]]; then
    printf 'Go2 校园网未认证，触发自动认证...\n'
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$GO2_HOST" \
      'systemctl --user start --no-block bjtu-campus-portal.service >/dev/null 2>&1 || true
       for _ in 1 2 3 4 5 6 7 8 9 10; do
         systemctl --user is-active --quiet bjtu-campus-portal.service || exit 0
         sleep 1
       done' \
      >/dev/null 2>&1 || true
    state="$(go2_campus_state 2>/dev/null || printf 'unreachable')"
  fi
  case "$state" in
    online)
      printf 'Go2 校园网: 已连接并认证\n'
      ;;
    no-link)
      printf '警告: Go2 wlan1 未连接校园网；SCAN 继续使用 Go2 热点。\n' >&2
      ;;
    unauthenticated)
      printf '警告: Go2 校园网尚未认证；SCAN 继续使用 Go2 热点。\n' >&2
      ;;
    *)
      printf '警告: Go2 wlan1 无法访问校园网；SCAN 继续使用 Go2 热点。\n' >&2
      ;;
  esac
}

check_local_workspace() {
  [[ -n "${DISPLAY:-}" ]] || die "当前终端没有 DISPLAY，无法打开 RViz"
  [[ -f /opt/ros/foxy/setup.bash ]] || die "缺少 /opt/ros/foxy/setup.bash"
  [[ -f "$LOCAL_WS/install/local_setup.bash" ]] || \
    die "缺少 $LOCAL_WS/install/local_setup.bash，请先编译 workstation 工作空间"

  # ROS Foxy setup scripts reference optional variables under set -u.
  set +u
  # shellcheck disable=SC1091,SC1090
  source /opt/ros/foxy/setup.bash
  # shellcheck disable=SC1090
  source "$LOCAL_WS/install/local_setup.bash"
  set -u

  [[ -x "$LOCAL_PYTHON_EXECUTABLE" ]] || \
    die "找不到 ROS Python: $LOCAL_PYTHON_EXECUTABLE"
  "$LOCAL_PYTHON_EXECUTABLE" -c 'import rclpy' >/dev/null 2>&1 || \
    die "$LOCAL_PYTHON_EXECUTABLE 无法导入 rclpy；不要用 Miniconda Python 启动 ROS"

  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
  export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}

  local prefix="$LOCAL_WS/install/scan_planner"
  [[ -f "$prefix/share/scan_planner/rviz/default_real.rviz" ]] || \
    die "缺少 default_real.rviz，请先执行 tools 中记录的 colcon build"
  if clicked_waypoints_enabled; then
    [[ -x "$prefix/lib/scan_planner/clicked_waypoint_recorder.py" ]] || \
      die "缺少 clicked_waypoint_recorder.py，请先编译 scan_planner"
  fi
  [[ -x /opt/ros/foxy/bin/rviz2 ]] || die "找不到 rviz2"
}

restart=0
for arg in "$@"; do
  case "$arg" in
    --restart) restart=1 ;;
    -h|--help)
      cat <<'EOF'
用法: start_scan_stack.sh [--restart]

在工作站运行。Go2 的 ROS/DDS 只走 eth0，工作站的 ROS/DDS 只走 lo；
跨机可视化状态和 RViz 目标只通过 Wi-Fi 上的 TCP 桥传输（默认 9000）。
Go2 的雷达、FAST-LIO2、lio_bridge、SCAN、速度桥和 Wi-Fi 桥由
systemd --user 常驻；本脚本只幂等拉起缺失项，不重复启动已经健康的服务。
默认拒绝覆盖已运行的工作站侧组件；使用 --restart 会先清理工作站侧组件。
默认在独立终端打开 Publish Point 路径点记录器，按 s/q 手动保存。
启动前会检查 Go2 校园网；未认证时尝试自动认证，仍不可用只告警，不阻断热点链路。
本脚本不发送 1003 StopMove；停车使用遥控器或 StopMove。

环境变量:
  SCAN_CLICKED_WAYPOINTS_ENABLE=auto   auto/1/0，默认启用
  SCAN_CLICKED_WAYPOINTS_FILE=...      默认 <repo>/maps/clicked_waypoints.yaml
  SCAN_CLICKED_WAYPOINTS_Z=0.4         点击点未到达前使用的固定高度
  SCAN_CLICKED_WAYPOINTS_DRIVE=0       默认只记录；1 才会点选后立即发布目标
  SCAN_CAMERA_ENABLE=1                 1/0，默认把 Go2 前置相机接入 RViz
  SCAN_CAMERA_URL=...                  默认 http://$GO2_WIFI_HOST:8765/frame.jpg
  SCAN_CAMERA_FPS=5                    相机显示帧率，约 94 KB/帧
  SCAN_YOLO_ENABLE=0                   1/0，是否叠加 Go2 YOLO 检测框
  SCAN_OVERLAY_WIDTH=0                 组合画面输出宽度；0 表示保持 1280x720
  SCAN_SEMANTIC_ENABLE=0               1/0，是否启动 SegFormer-B0 室内语义分割
  SCAN_SEMANTIC_FPS=5                  Go2 TensorRT 语义推理和更新频率
  SCAN_VLM_ENABLE=1                    1/0，默认随完整栈启动 VLM 落点节点
  SCAN_JEV_ENABLE=0                    1/0，默认关闭 Jev 和 A4000 Visual Jev
  SCAN_PROFOCUS=1                      使用 ProFocus 和对应的 RViz 审批
  SCAN_LOCAL_WS=...                    本地仓库根目录，默认从脚本位置推导
  SCAN_REMOTE_ROOT=...                 Go2 部署目录，默认 /home/unitree/SCAN-Planner
  SCAN_BRIDGE_PORT=9000                工作站与 Go2 的 TCP 桥端口
  GO2_HOST=...                         SSH 目标，默认 unitree@$GO2_WIFI_HOST
  GO2_WIFI_HOST=...                    Go2 局域网 Wi-Fi 地址，默认 192.168.76.1
EOF
      exit 0
      ;;
    *) die "未知参数: $arg" ;;
  esac
done

command -v ssh >/dev/null 2>&1 || die "找不到 ssh"
[[ -x "$STOP_SCRIPT" ]] || die "找不到可执行的停止脚本: $STOP_SCRIPT"

ssh -o ConnectTimeout=5 "$GO2_HOST" true || die "无法 SSH 连接 $GO2_HOST"
check_dds_config
# shellcheck disable=SC2029
ssh "$GO2_HOST" \
  "mkdir -p $(printf '%q' "$REMOTE_ROOT/tools") $(printf '%q' "$REMOTE_ROOT/maps") $(printf '%q' "$REMOTE_ROOT/perception")"

if (( restart == 1 )); then
  printf '重启模式：先停止工作站侧已有组件...\n'
  "$STOP_SCRIPT"
elif local_rviz_running; then
  die "检测到工作站侧已有组件。先运行 stop_scan_stack.sh，或使用 --restart"
fi

check_local_workspace
CLEANUP_ON_FAILURE=1
ros2 daemon stop >/dev/null 2>&1 || true

printf '\n[1/5] 检查 Go2 校园网与常驻导航链路\n'
check_go2_campus_network
ensure_remote_core || { show_remote_unit go2-wifi-bridge.service; die "Go2 常驻导航服务未就绪"; }
wait_for_remote_topic /livox/lidar 30 || { show_remote_unit go2-livox.service; die "Mid-360 未发布 /livox/lidar"; }
wait_for_remote_topic /livox/imu 30 || { show_remote_unit go2-livox.service; die "Mid-360 未发布 /livox/imu"; }
wait_for_remote_topic /Odometry 40 || { show_remote_unit go2-fastlio.service; die "FAST-LIO2 未发布 /Odometry"; }
wait_for_remote_log go2-fastlio.service "Initialize the map kdtree" 30 || \
  { show_remote_unit go2-fastlio.service; die "FAST-LIO2 地图初始化未完成"; }
wait_for_remote_topic /LIO/odom_vehicle 30 || \
  { show_remote_unit go2-lio-bridge.service; die "bridge 未发布 /LIO/odom_vehicle"; }
wait_for_remote_topic /LIO/clouds_lidar 30 || \
  { show_remote_unit go2-lio-bridge.service; die "bridge 未发布 /LIO/clouds_lidar"; }
wait_for_remote_log go2-lio-bridge.service "rx/s odom=" 30 || \
  { show_remote_unit go2-lio-bridge.service; die "bridge 未收到 LIO 数据"; }
wait_for_remote_node /scan_planner_node 40 || \
  { show_remote_unit go2-scan.service; die "SCAN-Planner 节点未启动"; }
wait_for_remote_topic /grid_map/occupancy 40 || \
  { show_remote_unit go2-scan.service; die "SCAN-Planner 未发布栅格地图"; }
wait_for_remote_log go2-scan.service "wait for goal" 30 || \
  { show_remote_unit go2-scan.service; die "SCAN-Planner 未进入等待目标状态"; }
wait_for_remote_node /cmd_vel_sport_bridge 30 || \
  { show_remote_unit go2-sport-bridge.service; die "cmd_vel_sport_bridge 未启动"; }

printf '[2/5] 启动工作站 Wi-Fi TCP 客户端\n'
start_local wifi_bridge \
  "$LOCAL_PYTHON_EXECUTABLE $SCRIPT_DIR/scan_wifi_bridge.py --client --host $GO2_WIFI_HOST --port $BRIDGE_PORT"
wait_for_local_log "$LOCAL_LOG_DIR/wifi_bridge.log" "Wi-Fi timestamps:" 25 || \
  { tail -n 80 "$LOCAL_LOG_DIR/wifi_bridge.log" >&2 2>/dev/null || true; die "工作站 TCP 桥未连上 Go2"; }
wait_local_topic /tf 25 || die "本地 TCP 桥未发布 /tf"
wait_local_topic /LIO/clouds_lidar 30 || die "本地 TCP 桥未转发 /LIO/clouds_lidar"
wait_local_topic /grid_map/occupancy 30 || die "本地 TCP 桥未转发 /grid_map/occupancy"
printf '[3/5] 启动工作站前置相机与可选感知\n'
if (( CAMERA_ENABLED == 1 )); then
  front_camera_start "$LOCAL_WS" "$LOCAL_PYTHON_EXECUTABLE" "$SCRIPT_DIR" "$LOCAL_LOG_DIR"
  if wait_local_topic "$CAMERA_COMPRESSED_TOPIC" 8; then
    printf '前置相机已接入: %s (%s Hz, 独立进程直连)\n' "$CAMERA_URL" "$CAMERA_FPS"
  else
    printf '警告: 前置相机暂未出图，检查 Go2 的 %s\n' "$CAMERA_URL" >&2
  fi
  if (( JEV_ENABLED == 1 )); then
    printf '启动 A4000 Visual Jev（TensorRT W4A16 整图，GPU %s）\n' "$VISUAL_JEV_GPU"
    VISUAL_JEV_SERVER_HOST="$VISUAL_JEV_SERVER_HOST" \
      VISUAL_JEV_HOST="$VISUAL_JEV_HOST" VISUAL_JEV_GPU="$VISUAL_JEV_GPU" \
      VISUAL_JEV_PORT="$VISUAL_JEV_PORT" \
      "$SCRIPT_DIR/start_visual_jev_a4000.sh" || die "A4000 TensorRT Visual Jev 未就绪"
  else
    printf '已跳过 A4000 Visual Jev（SCAN_JEV_ENABLE=0）\n'
  fi
fi
if (( YOLO_ENABLED == 1 )); then
  if (( CAMERA_ENABLED == 1 )); then
    "$SCRIPT_DIR/start_yolo_overlay.sh"
  else
    printf '警告: SCAN_YOLO_ENABLE=1 但 SCAN_CAMERA_ENABLE=0，跳过 YOLO\n' >&2
  fi
fi
if (( SEMANTIC_ENABLED == 1 )); then
  if (( CAMERA_ENABLED == 1 )); then
    if ! "$SCRIPT_DIR/start_semantic_scene.sh"; then
      printf '警告: 语义分割未启动；不会影响 LiDAR 和导航安全链路。\n' >&2
    fi
  else
    printf '警告: SCAN_SEMANTIC_ENABLE=1 但 SCAN_CAMERA_ENABLE=0，跳过语义分割\n' >&2
  fi
fi
if (( VLM_ENABLED == 1 )); then
  if (( CAMERA_ENABLED == 1 )); then
    if ! SCAN_JEV_NAVIGATION="$JEV_ENABLED" \
        SCAN_REMOTE_SSH="$GO2_HOST" SCAN_REMOTE_ROOT="$REMOTE_ROOT" \
        "$SCRIPT_DIR/start_vlm_pixel_shadow.sh"; then
      printf '警告: VLM 未启动；Front Camera 叠加图可能不可用。\n' >&2
    fi
  else
    printf '警告: SCAN_VLM_ENABLE=1 但 SCAN_CAMERA_ENABLE=0，跳过 VLM\n' >&2
  fi
fi
if [[ "$PROFOCUS_ENABLE" == "1" ]]; then
  profocus_root="$LOCAL_WS/ProFocus"
  depth_dir="$REMOTE_ROOT/perception"
  scp -q "$LOCAL_WS/perception/semantic/mono_depth_server.py" "$GO2_HOST:$depth_dir/semantic/"
  start_remote mono_depth "$depth_dir" \
    "$REMOTE_PYTHON_EXECUTABLE semantic/mono_depth_server.py engines/depth_anything_v2_indoor_small_fp16.engine --host $(printf '%q' "$GO2_WIFI_HOST")"
  if [[ -z "${SCAN_VLM_API_URL:-}" ]]; then
    start_llama_tunnel "$LOCAL_LOG_DIR" || die "llama.cpp 服务未就绪"
  fi
  printf -v profocus_command '%q ' env "PYTHONPATH=$profocus_root${PYTHONPATH:+:$PYTHONPATH}" \
    "${SCAN_PROFOCUS_PYTHON:-$LOCAL_WS/perception/.venv/bin/python}" -m profocus.node \
    --camera-topic "$CAMERA_COMPRESSED_TOPIC" \
    --depth-url "http://$GO2_WIFI_HOST:8768/depth" \
    --sam2-model-dir "$LOCAL_WS/perception/models/sam2.1-hiera-tiny" \
    --sport-host "$GO2_HOST" \
    --url "${SCAN_VLM_API_URL:-http://127.0.0.1:${SCAN_LLAMA_LOCAL_PORT:-8001}/v1/chat/completions}" \
    --model "${SCAN_VLM_MODEL:-unsloth/Qwen3.5-27B-GGUF}"
  start_local profocus "${profocus_command% }"
  wait_local_topic /profocus/status 15 || die "ProFocus 未启动，请查看 $LOCAL_LOG_DIR/profocus.log"
fi
printf '\n[4/5] 打开 Publish Point 路径点记录器终端\n'
if clicked_waypoints_enabled; then
  recorder_args=(
    "$LOCAL_PYTHON_EXECUTABLE"
    "$LOCAL_WS/install/scan_planner/lib/scan_planner/clicked_waypoint_recorder.py"
    --output "$CLICKED_WAYPOINTS_FILE"
    --z "$CLICKED_WAYPOINTS_Z"
  )
  if [[ "$CLICKED_WAYPOINTS_DRIVE" == "1" ]]; then
    recorder_args+=(--drive)
  fi
  printf -v recorder_command '%q ' "${recorder_args[@]}"
  mkdir -p "$(dirname "$CLICKED_WAYPOINTS_FILE")"
  recorder_log="$LOCAL_LOG_DIR/clicked_waypoints.log"
  : > "$recorder_log"
  terminal_body=$(cat <<EOF
set -o pipefail
${recorder_command% } 2>&1 | tee $(printf '%q' "$recorder_log")
status=\${PIPESTATUS[0]}
printf '\n记录器已退出 (code %s)。按回车关闭窗口...\n' "\$status"
read -r _
exit "\$status"
EOF
)
  if ! open_local_terminal "SCAN Publish Point Recorder" "$terminal_body"; then
    printf '警告: 无法打开记录器终端，改为后台记录；本次无法用 s/q 手动保存。\n' >&2
    start_local clicked_waypoints "${recorder_command% } --no-keyboard"
  fi
  wait_for_local_log "$recorder_log" \
    "Click waypoints on /clicked_point" 15 || {
    tail -n 80 "$recorder_log" >&2 2>/dev/null || true
    die "Publish Point 路径点记录器未启动"
  }
  printf '路径点输出: %s（在记录器终端按 s 或 q 保存）\n' "$CLICKED_WAYPOINTS_FILE"
else
  printf '已跳过（SCAN_CLICKED_WAYPOINTS_ENABLE=%s）\n' \
    "$CLICKED_WAYPOINTS_ENABLE"
fi

printf '\n[5/5] 打开工作站 RViz\n'
export VISUAL_JEV_HOST VISUAL_JEV_PORT GO2_WIFI_HOST
export SCAN_CAMERA_URL=$CAMERA_URL
printf '启动完成。远端日志:\n'
printf '  ssh %s journalctl --user -f -u go2-scan.service -u go2-lio-bridge.service -u go2-fastlio.service\n' "$GO2_HOST"
printf '本地 TCP 桥日志: %s/wifi_bridge.log\n' "$LOCAL_LOG_DIR"
if clicked_waypoints_enabled; then
  printf '路径点记录器日志: %s/clicked_waypoints.log\n' "$LOCAL_LOG_DIR"
fi
printf '关闭 RViz 不会停止 Go2 服务；停止工作站侧组件: %s\n\n' "$STOP_SCRIPT"
printf '仅重开 RViz: %s\n\n' "$SCRIPT_DIR/restart_rviz.sh"

CLEANUP_ON_FAILURE=0
RVIZ_LOG="$LOCAL_LOG_DIR/rviz.log"
setsid -f bash -c \
  "cd $(printf '%q' "$LOCAL_WS") && exec ros2 launch scan_planner rviz.launch.py rviz_config:=real" \
  >"$RVIZ_LOG" 2>&1 </dev/null
for _ in {1..20}; do
  if pgrep -f '/opt/ros/foxy/lib/rviz2/rviz2 -d .*default_real\.rviz' >/dev/null 2>&1; then
    printf 'RViz 已在独立会话启动，日志: %s\n' "$RVIZ_LOG"
    exit 0
  fi
  sleep 0.5
done
tail -n 80 "$RVIZ_LOG" >&2 2>/dev/null || true
die "RViz 未能保持运行"
