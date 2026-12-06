#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/stack_lib.sh"
LOCAL_WS=${SCAN_LOCAL_WS:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
REMOTE_ROOT=${SCAN_REMOTE_ROOT:-/home/unitree/SCAN-Planner}
cd "$LOCAL_WS"
python3 perception/visual_jev/prepare_graph.py --target trt --packed-linear \
  perception/models/visual_jev_4b_onnx/text.onnx \
  perception/models/visual_jev_4b_onnx/text_trt_q4.onnx
read -ra VISION_GRID <<< "${VISUAL_JEV_VISION_GRID:-1 20 36}"
python3 perception/visual_jev/prepare_graph.py --target trt --native-linear \
  --vision-grid "${VISION_GRID[@]}" \
  perception/models/visual_jev_4b_onnx/vision.onnx \
  perception/models/visual_jev_4b_onnx/vision_trt_native.onnx
python3 perception/visual_jev/prepare_full_graph.py \
  --vision perception/models/visual_jev_4b_onnx/vision_trt_native.onnx \
  --text perception/models/visual_jev_4b_onnx/text_trt_q4.onnx \
  --option-rows perception/models/visual_jev_4b_onnx/option_rows.f16 \
  --grid "${VISION_GRID[@]}" \
  --output perception/models/visual_jev_4b_onnx/visual_jev_q4.onnx
python3 debug/tests/visual_jev/test_visual_jev_trt_plugin.py \
  --prepare-only --fixtures debug/visual_jev
python3 debug/tests/visual_jev/test_visual_jev_q4.py \
  --root "$LOCAL_WS" --prepare-only --fixtures debug/visual_jev/q4_fixtures
ssh -o BatchMode=yes -o ConnectTimeout=5 "$GO2_HOST" \
  "mkdir -p $(printf '%q' "$REMOTE_ROOT/perception/visual_jev/trt") $(printf '%q' "$REMOTE_ROOT/debug/tests/visual_jev") $(printf '%q' "$REMOTE_ROOT/debug/visual_jev/q4_fixtures")"
rsync -a --exclude __pycache__ perception/visual_jev/trt/ "$GO2_HOST:$REMOTE_ROOT/perception/visual_jev/trt/"
scp -q perception/visual_jev/trt_session.mjs \
  "$GO2_HOST:$REMOTE_ROOT/perception/visual_jev/trt_session.mjs"
rsync -a --partial perception/models/visual_jev_4b_onnx/{visual_jev_q4.onnx,visual_jev_q4.json,text_trt_q4.weights.q4,vision_trt_native.weights.fp16} \
  "$GO2_HOST:$REMOTE_ROOT/perception/models/visual_jev_4b_onnx/"
scp -q debug/tests/visual_jev/test_visual_jev_trt_{plugin.py,bridge.mjs} \
  debug/tests/visual_jev/test_visual_jev_q4.py \
  debug/tests/visual_jev/trt_bridge_utils.py \
  "$GO2_HOST:$REMOTE_ROOT/debug/tests/visual_jev/"
scp -q debug/visual_jev/int4_*.onnx debug/visual_jev/int4_*_reference.npz \
  debug/visual_jev/bridge_reference.json "$GO2_HOST:$REMOTE_ROOT/debug/visual_jev/"
scp -q debug/visual_jev/q4_fixtures/*.onnx "$GO2_HOST:$REMOTE_ROOT/debug/visual_jev/q4_fixtures/"
ssh "$GO2_HOST" bash -s -- "$REMOTE_ROOT" <<'REMOTE'
set -Eeuo pipefail
cd "$1"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
cmake -S perception/visual_jev/trt -B perception/visual_jev/runtime/trt-build \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DVISUAL_JEV_CUDA_ARCH=87 -DCMAKE_BUILD_TYPE=Release
cmake --build perception/visual_jev/runtime/trt-build -j4
python3 debug/tests/visual_jev/test_visual_jev_trt_plugin.py \
  --plugin perception/visual_jev/runtime/trt-build/libvisual_jev_trt.so \
  --fixtures debug/visual_jev > debug/visual_jev/int4_plugin_test.json
perception/visual_jev/runtime/bin/node debug/tests/visual_jev/test_visual_jev_trt_bridge.mjs \
  > debug/visual_jev/resident_bridge_test.json
python3 debug/tests/visual_jev/test_visual_jev_q4.py \
  --root "$PWD" \
  --plugin perception/visual_jev/runtime/trt-build/libvisual_jev_trt.so \
  --fixtures debug/visual_jev/q4_fixtures \
  > debug/visual_jev/q4_plugin_test.json
python3 -u perception/visual_jev/trt/build_engine.py \
  --plugin perception/visual_jev/runtime/trt-build/libvisual_jev_trt.so \
  --model perception/models/visual_jev_4b_onnx/visual_jev_q4.onnx \
  --output perception/models/visual_jev_4b_onnx/visual_jev_q4.engine \
  > debug/visual_jev/full_graph_engine_build.log 2>&1
REMOTE
