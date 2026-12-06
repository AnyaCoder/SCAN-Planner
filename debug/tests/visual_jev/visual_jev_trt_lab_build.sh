#!/usr/bin/env bash
set -Eeuo pipefail
source /data/AnyaCoder/miniconda3/etc/profile.d/conda.sh
conda activate /data/AnyaCoder/miniconda3/envs/implicitcue
cd "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
LAB_ROOT=$(pwd)
export CUDA_HOME=/usr/local/cuda-12.8
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.12/site-packages/tensorrt_libs:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

python debug/tests/visual_jev/test_visual_jev_trt_plugin.py --prepare-only --fixtures results/fixtures
python debug/tests/visual_jev/test_visual_jev_q4.py \
  --root "$LAB_ROOT" --prepare-only --fixtures results/q4_fixtures
cmake -S perception/visual_jev/trt -B build/trt-sm86 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DTENSORRT_INCLUDE_DIR="$LAB_ROOT/include" \
  -DTENSORRT_LIBRARY="$CONDA_PREFIX/lib/python3.12/site-packages/tensorrt_libs/libnvinfer.so.10" \
  -DVISUAL_JEV_CUDA_ARCH=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build/trt-sm86 -j4

python debug/tests/visual_jev/test_visual_jev_trt_plugin.py \
  --plugin build/trt-sm86/libvisual_jev_trt.so \
  --fixtures results/fixtures > results/trt10_plugin_sm86.json
python debug/tests/visual_jev/test_visual_jev_trt_rms.py "$LAB_ROOT" > results/trt10_norm.json
python debug/tests/visual_jev/test_visual_jev_trt_graph_bridge.py "$LAB_ROOT" \
  > results/trt10_graph_bridge.json

python perception/visual_jev/prepare_graph.py --target trt --native-linear \
  models/visual_jev_4b_onnx/text.onnx models/visual_jev_4b_onnx/text_trt_native.onnx
python perception/visual_jev/prepare_graph.py --target cpu \
  models/visual_jev_4b_onnx/text.onnx models/visual_jev_4b_onnx/text_cpu_batched.onnx
python perception/visual_jev/prepare_graph.py --target trt --native-linear --vision-grid 1 20 36 \
  models/visual_jev_4b_onnx/vision.onnx models/visual_jev_4b_onnx/vision_trt_native.onnx
cp models/visual_jev_4b_onnx/vision_trt_native.json models/visual_jev_4b_onnx/vision_native_fp16.json
for tower in text vision; do
  python -u perception/visual_jev/trt/build_engine.py \
    --plugin build/trt-sm86/libvisual_jev_trt.so \
    --model "models/visual_jev_4b_onnx/${tower}_trt_native.onnx" \
    --output "models/visual_jev_4b_onnx/${tower}_native_fp16.engine" \
    > "results/${tower}_engine_build.log" 2>&1
done
python debug/tests/visual_jev/benchmark_visual_jev_vision.py --root "$LAB_ROOT" \
  --inputs-file results/full_engine_inputs.bin --exact-reference > results/vision_benchmark.log
python debug/tests/visual_jev/benchmark_visual_jev_full_engine.py --root "$LAB_ROOT" \
  --inputs-file results/full_engine_inputs.bin --engine text_native_fp16.engine \
  --option-rows models/visual_jev_4b_onnx/option_rows.f16 \
  --vision-features results/vision_gpu_outputs.npz --repeats 6 > results/full_gpu_benchmark.log
python debug/tests/visual_jev/benchmark_visual_jev_torch_decoder.py --root "$LAB_ROOT" \
  --inputs-file results/full_engine_inputs.bin > results/torch_decoder_benchmark.log
python debug/tests/visual_jev/benchmark_visual_jev_http.py --root "$LAB_ROOT" --check-grid-routing \
  > results/http_benchmark.log

python perception/visual_jev/prepare_graph.py --target trt --packed-linear \
  models/visual_jev_4b_onnx/text.onnx models/visual_jev_4b_onnx/text_trt_q4.onnx
python perception/visual_jev/prepare_full_graph.py \
  --vision models/visual_jev_4b_onnx/vision_trt_native.onnx \
  --text models/visual_jev_4b_onnx/text_trt_q4.onnx \
  --option-rows models/visual_jev_4b_onnx/option_rows.f16 \
  --output models/visual_jev_4b_onnx/visual_jev_q4.onnx
python debug/tests/visual_jev/test_visual_jev_q4.py \
  --root "$LAB_ROOT" --fixtures results/q4_fixtures \
  > results/q4_plugin_test.json 2> results/q4_plugin_test.log
python -u perception/visual_jev/trt/build_engine.py \
  --plugin build/trt-sm86/libvisual_jev_trt.so \
  --model models/visual_jev_4b_onnx/visual_jev_q4.onnx \
  --output models/visual_jev_4b_onnx/visual_jev_q4.engine > results/full_q4_build.log 2>&1
python debug/tests/visual_jev/benchmark_visual_jev_full_graph.py --root "$LAB_ROOT" \
  --inputs-file results/full_engine_inputs.bin --check-isolation > results/full_q4_benchmark.log
python debug/tests/visual_jev/benchmark_visual_jev_http.py --root "$LAB_ROOT" --full-graph \
  --repeats 7 --check-grid-routing > results/http_full_graph_benchmark.log
