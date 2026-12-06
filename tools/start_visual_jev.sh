#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/stack_lib.sh"
LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
REMOTE_ROOT=${SCAN_REMOTE_ROOT:-/home/unitree/SCAN-Planner}
REMOTE_LOG_DIR=${SCAN_REMOTE_LOG_DIR:-/tmp/scan_planner_logs}
PORT=${VISUAL_JEV_PORT:-8771}
TEXT_BACKEND=${VISUAL_JEV_TEXT_BACKEND:-ort}
if [[ $TEXT_BACKEND == trt ]]; then DEFAULT_BATCH=4; else DEFAULT_BATCH=1; fi
QUESTION_BATCH=${VISUAL_JEV_QUESTION_BATCH:-$DEFAULT_BATCH}
EXPECTED_BACKEND=
if [[ $TEXT_BACKEND == trt ]]; then EXPECTED_BACKEND=tensorrt-w4a16-full-graph; fi
if [[ $TEXT_BACKEND == ort ]]; then EXPECTED_BACKEND=onnxruntime-node-cpu-int4; fi
MODEL_DIR=${VISUAL_JEV_MODEL_DIR:-$REMOTE_ROOT/perception/models/visual_jev_4b_onnx}
if [[ ${1:-} == --status ]]; then
  ssh -o ConnectTimeout=5 "$GO2_HOST" "curl -fsS --max-time 5 http://127.0.0.1:$PORT/health"
  exit
fi
if [[ ${1:-} == --stop ]]; then
  ssh -o ConnectTimeout=5 "$GO2_HOST" bash -s -- "$REMOTE_LOG_DIR/visual_jev.pid" <<'REMOTE'
set -eu
if [ -f "$1" ]; then
  pid=$(cat "$1")
  if [ -r "/proc/$pid/cmdline" ] && tr '\0' ' ' <"/proc/$pid/cmdline" | grep -q 'visual_jev/server.mjs'; then
    kill -TERM "$pid"
  fi
fi
REMOTE
  exit
fi
ssh -o BatchMode=yes -o ConnectTimeout=5 "$GO2_HOST" \
  "test -f $(printf '%q' "$MODEL_DIR/download_revision.json") && test -x $(printf '%q' "$REMOTE_ROOT/perception/visual_jev/runtime/bin/node")"
scp -q "$LOCAL_WS/perception/visual_jev/server.mjs" \
  "$LOCAL_WS/perception/visual_jev/trt_session.mjs" \
  "$LOCAL_WS/perception/visual_jev/model.mjs" \
  "$LOCAL_WS/perception/visual_jev/decision.mjs" \
  "$LOCAL_WS/perception/visual_jev/full_graph.mjs" \
  "$LOCAL_WS/perception/visual_jev/package.json" \
  "$LOCAL_WS/perception/visual_jev/example_request.json" \
  "$GO2_HOST:$REMOTE_ROOT/perception/visual_jev/"
scp -q "$LOCAL_WS/perception/visual_jev/trt/bridge.py" "$GO2_HOST:$REMOTE_ROOT/perception/visual_jev/trt/"
if (( QUESTION_BATCH > 1 )); then
  graph="$LOCAL_WS/perception/models/visual_jev_4b_onnx/text_cpu_batched.onnx"
  if [[ ! -f $graph || $LOCAL_WS/perception/visual_jev/prepare_graph.py -nt $graph ]]; then
    python3 "$LOCAL_WS/perception/visual_jev/prepare_graph.py" --target cpu \
      "$LOCAL_WS/perception/models/visual_jev_4b_onnx/text.onnx" "$graph"
  fi
  scp -q "$graph" "$GO2_HOST:$MODEL_DIR/"
fi
ssh "$GO2_HOST" bash -s -- "$REMOTE_ROOT" "$MODEL_DIR" "$REMOTE_LOG_DIR" "$PORT" "$TEXT_BACKEND" "$QUESTION_BATCH" "$EXPECTED_BACKEND" <<'REMOTE'
set -eu
root=$1 model=$2 logs=$3 port=$4 backend=$5 batch=$6 expected=$7
mkdir -p "$logs"
health=$(curl -fsS --max-time 2 "http://127.0.0.1:$port/health" 2>/dev/null || true)
if [ -n "$health" ]; then
  case "$health" in
    *"\"backend\":\"$expected\""*) exit 0 ;;
  esac
  if [ -z "$expected" ]; then exit 0; fi
  pidfile="$logs/visual_jev.pid"
  if [ ! -f "$pidfile" ]; then
    echo "Visual Jev is already running with a backend other than $expected and has no managed PID." >&2
    exit 1
  fi
  old_pid=$(cat "$pidfile")
  if [ ! -r "/proc/$old_pid/cmdline" ] || ! tr '\0' ' ' <"/proc/$old_pid/cmdline" | grep -q 'visual_jev/server.mjs'; then
    echo "Visual Jev reports the wrong backend, and PID $old_pid is not its server process." >&2
    exit 1
  fi
  kill -TERM "$old_pid"
  for _ in $(seq 1 30); do
    if ! curl -fsS --max-time 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
    sleep 1
  done
  if curl -fsS --max-time 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "Visual Jev did not release port $port after stopping the wrong backend." >&2
    exit 1
  fi
fi
cd "$root"
setsid env VISUAL_JEV_MODEL_DIR="$model" VISUAL_JEV_PORT="$port" VISUAL_JEV_TEXT_BACKEND="$backend" VISUAL_JEV_QUESTION_BATCH="$batch" \
  "$root/perception/visual_jev/runtime/bin/node" \
  "$root/perception/visual_jev/server.mjs" >"$logs/visual_jev.log" 2>&1 </dev/null &
printf '%s\n' "$!" >"$logs/visual_jev.pid"
REMOTE
for ((i=0; i<180; ++i)); do
  result=$(ssh -o ConnectTimeout=5 "$GO2_HOST" "curl -fsS --max-time 2 http://127.0.0.1:$PORT/health" 2>/dev/null || true)
  if [[ $result == *'"ready":true'* ]]; then
    if [[ -n $EXPECTED_BACKEND && $result != *"\"backend\":\"$EXPECTED_BACKEND\""* ]]; then
      printf '错误: Visual Jev 后端不是要求的 %s，实际状态: %s\n' \
        "$EXPECTED_BACKEND" "$result" >&2
      "$SCRIPT_DIR/start_visual_jev.sh" --stop || true
      exit 1
    fi
    printf '%s\n' "$result"
    exit 0
  fi
  sleep 1
done
ssh "$GO2_HOST" "tail -n 40 $(printf '%q' "$REMOTE_LOG_DIR/visual_jev.log")" >&2
exit 1
