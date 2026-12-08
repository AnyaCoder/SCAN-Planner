#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/stack_lib.sh
source "$SCRIPT_DIR/stack_lib.sh"

LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
LOCAL_LOG_DIR=${SCAN_LOCAL_LOG_DIR:-/tmp/scan_planner_local_logs}
LOCAL_DDS_CONFIG=${SCAN_LOCAL_DDS_CONFIG:-$HOME/.config/ros2/cyclonedds.xml}
PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}
JEV_NAVIGATION=${SCAN_JEV_NAVIGATION:-1}
LEGACY_SCRIPT=$LOCAL_WS/src/planner/plan_manage/scripts/vlm_pixel_shadow.py
JEV_SCRIPT=$LOCAL_WS/JevNavigation/node.py
SCRIPT=${SCAN_VLM_PIXEL_SCRIPT:-$LEGACY_SCRIPT}
MISSION_SCRIPT=${SCAN_MISSION_SCRIPT:-$LOCAL_WS/src/planner/plan_manage/scripts/mission_manager.py}
ROLLING_TOPDOWN_SCRIPT=${SCAN_ROLLING_TOPDOWN_SCRIPT:-$LOCAL_WS/debug/tools/start_rolling_topdown.sh}
INTERVAL=${SCAN_VLM_PIXEL_INTERVAL:-8}
MAX_DISTANCE=${SCAN_VLM_PIXEL_MAX_DISTANCE:-4.5}
MAX_OUTPUT_TOKENS=${SCAN_VLM_MAX_OUTPUT_TOKENS:-128}
DRIVE=${SCAN_VLM_DRIVE:-1}
INSPECT_YAW_RATE=${SCAN_VLM_INSPECT_YAW_RATE:-1.0}
MISSION_ENABLE=${SCAN_MISSION_ENABLE:-1}
JEV_URL=${SCAN_JEV_URL:-http://10.126.56.7:8771/decide}
JEV_DRY_RUN=${SCAN_JEV_DRY_RUN:-0}
API_BACKEND=${SCAN_VLM_API_BACKEND:-llama_cpp}
API_URL=${SCAN_VLM_API_URL:-}
API_MODEL=${SCAN_VLM_MODEL:-}

die() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

if [[ "$JEV_NAVIGATION" == "1" && -z "${SCAN_VLM_PIXEL_SCRIPT:-}" ]]; then
  SCRIPT=$JEV_SCRIPT
  MISSION_ENABLE=0
fi
[[ -f "$SCRIPT" ]] || die "缺少导航决策节点: $SCRIPT"
if [[ "$MISSION_ENABLE" != "0" && "$DRIVE" != "0" ]]; then
  [[ -f "$MISSION_SCRIPT" ]] || die "缺少 Mission Manager: $MISSION_SCRIPT"
else
  MISSION_ENABLE=0
fi
[[ -f "$LOCAL_DDS_CONFIG" ]] || die "缺少 DDS 配置: $LOCAL_DDS_CONFIG"
mkdir -p "$LOCAL_LOG_DIR"

case "$API_BACKEND" in
  llama_cpp)
    API_URL=${SCAN_VLM_API_URL:-http://127.0.0.1:${SCAN_LLAMA_LOCAL_PORT:-8001}/v1/chat/completions}
    API_MODEL=${SCAN_VLM_MODEL:-unsloth/Qwen3.5-27B-GGUF}
    start_llama_tunnel "$LOCAL_LOG_DIR" || die "llama.cpp 服务未就绪"
    export VLM_API_KEY=local-llama-cpp
    ;;
  remote)
    ssh -o ConnectTimeout=5 -o BatchMode=yes "$GO2_HOST" true || \
      die "无法 SSH 连接 $GO2_HOST"
    api_key=$(
      ssh -o ConnectTimeout=5 -o BatchMode=yes "$GO2_HOST" \
        'source "$HOME/.env" 2>/dev/null || true; printf %s "${VLM_API_KEY:-}"'
    )
    [[ -n "$api_key" ]] || die "Go2 的 ~/.env 中没有 VLM_API_KEY"
    export VLM_API_KEY="$api_key"
    unset api_key
    [[ -n "$API_URL" ]] || die "remote 后端需要 SCAN_VLM_API_URL"
    [[ -n "$API_MODEL" ]] || die "remote 后端需要 SCAN_VLM_MODEL"
    ;;
  *)
    die "SCAN_VLM_API_BACKEND 只能是 llama_cpp 或 remote: $API_BACKEND"
    ;;
esac

set +u
# shellcheck disable=SC1091
source /opt/ros/foxy/setup.bash
# shellcheck disable=SC1090
source "$LOCAL_WS/install/local_setup.bash"
set -u
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$LOCAL_DDS_CONFIG
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}

"$ROLLING_TOPDOWN_SCRIPT"

stop_local_pgids "VLM pixel shadow" 'vlm_pixel_shadow\.py' quiet
stop_local_pgids "Jev navigation" 'JevNavigation/node\.py' quiet
stop_local_pgids "Mission Manager" 'mission_manager\.py' quiet
launcher=(
  "$PYTHON_EXECUTABLE"
  "$SCRIPT"
  --api-url "$API_URL"
  --model "$API_MODEL"
)
if [[ "$JEV_NAVIGATION" == "1" ]]; then
  launcher+=(--jev-url "$JEV_URL" --max-forward-distance "$MAX_DISTANCE")
  if [[ "$JEV_DRY_RUN" == "1" || "$DRIVE" == "0" ]]; then
    launcher+=(--dry-run)
  fi
else
  launcher+=(
    --interval "$INTERVAL"
    --max-target-distance "$MAX_DISTANCE"
    --max-output-tokens "$MAX_OUTPUT_TOKENS"
    --inspect-yaw-rate "$INSPECT_YAW_RATE"
  )
  if [[ "$API_BACKEND" == "llama_cpp" ]]; then
    # Keep the visual decision short and prevent hidden reasoning from delaying
    # the coordinate.
    launcher+=(--reasoning-effort none --disable-thinking)
  fi
  if [[ "$DRIVE" != "0" ]]; then
    launcher+=(--drive)
  fi
fi
launcher_command=$(printf '%q ' "${launcher[@]}")
setsid -f bash -c \
  "exec $launcher_command" \
  >"$LOCAL_LOG_DIR/vlm_pixel_shadow.log" 2>&1 </dev/null
unset VLM_API_KEY

sleep 1
pgrep -f 'JevNavigation/node\.py|vlm_pixel_shadow\.py' >/dev/null 2>&1 || {
  tail -n 80 "$LOCAL_LOG_DIR/vlm_pixel_shadow.log" >&2 2>/dev/null || true
  die "VLM 像素影子节点未启动"
}

if [[ "$MISSION_ENABLE" != "0" ]]; then
  mission_launcher=(
    "$PYTHON_EXECUTABLE"
    "$MISSION_SCRIPT"
    --vlm-status-topic "/vlm_pixel_shadow/status"
    --scan-status-topic "/planning/navigation_status"
    --vlm-approval-topic "/go2/vlm_approval"
  )
  mission_command=$(printf '%q ' "${mission_launcher[@]}")
  setsid -f bash -c \
    "exec $mission_command" \
    >"$LOCAL_LOG_DIR/mission_manager.log" 2>&1 </dev/null
  sleep 1
  pgrep -f 'mission_manager\.py' >/dev/null 2>&1 || {
    tail -n 80 "$LOCAL_LOG_DIR/mission_manager.log" >&2 2>/dev/null || true
    die "Mission Manager 未启动"
  }
fi
if [[ "$DRIVE" == "0" ]]; then
  printf 'VLM 像素节点已启动（不发布运动目标）\n'
elif [[ "$JEV_NAVIGATION" == "1" ]]; then
  printf 'Jev 快慢导航已启动（Jev URL: %s）\n' "$JEV_URL"
else
  printf 'VLM 节点已启动（落点或原地转向必须经 RViz 面板批准）\n'
fi
printf '模型后端: %s (%s, %s)\n' "$API_BACKEND" "$API_MODEL" "$API_URL"
printf '地图标记: /vlm_pixel_shadow\n'
printf '像素标注图: /go2/front_camera/vlm_point_overlay\n'
printf '日志: %s/vlm_pixel_shadow.log\n' "$LOCAL_LOG_DIR"
if [[ "$MISSION_ENABLE" != "0" ]]; then
  printf '任务编排: /mission/control，日志: %s/mission_manager.log\n' "$LOCAL_LOG_DIR"
elif [[ "$JEV_NAVIGATION" == "1" ]]; then
  printf '任务编排: /mission/control，由 JevNavigation 节点处理\n'
fi
