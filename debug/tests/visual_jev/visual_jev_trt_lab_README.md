# Visual Jev TensorRT / INT4 kernel lab

此目录放在 GPU 主机 `AnyaCoder@10.126.56.7:~/tensorrt_lab/visual_jev/`，
与 ROS 工作区隔离。Python 环境为
`/data/AnyaCoder/miniconda3/envs/implicitcue`，包含 PyTorch 2.8.0+cu128
和 TensorRT 10.13.3.9。

主入口完成插件构建、70 项既有回归、50 项新 Q4 回归，构建 FP16 分段基线与
W4A16 整图，并做同图 CPU、Torch、完整 HTTP 对照。先用 `nvidia-smi` 选空闲卡：

```bash
CUDA_VISIBLE_DEVICES=0 bash debug/tests/visual_jev/visual_jev_trt_lab_build.sh
```

默认服务使用打包 INT4 文本、FP16 视觉；视觉、文本和候选读出连接成一次调用，
视觉网格为 `[1,20,36]`。主要结果为 `results/visual_jev_q4_benchmark.json`、
`results/http_full_graph_benchmark.json`。基线记录为 `results/vision_benchmark.json`、
`results/text_native_fp16_with_gpu_vision_benchmark.json`、
`results/torch_decoder_benchmark.json` 和 `results/http_benchmark.json`。
Node 测量包含 JPEG 解码与原 SDK 预处理，CUDA event 只测 GPU 计算。

复查最初的融合核实验：

```bash
source /data/AnyaCoder/miniconda3/etc/profile.d/conda.sh
conda activate /data/AnyaCoder/miniconda3/envs/implicitcue
CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=8.6 \
  python debug/tests/visual_jev/benchmark_visual_jev_int4.py \
  --repo "$PWD" --device 0 --output results/int4_a4000.json
```

脚本即时编译实验用的 `fused_int4.cuh`，按 Visual Jev 的实际
`(K,N,block)` 组合和行数 1、8、64、180 比较融合核、原先“解包整层
加 GEMM”路径及预解包 GEMM。CUDA Graph 重放用于压低 Python 调用开销；
每次记录误差、中位耗时和速度比。

插件结果写到 `results/trt10_plugin_sm86.json`、`results/trt10_norm.json` 与
`results/trt10_graph_bridge.json`，编译目录为 `build/trt-sm86/`。

GPU 主机为 RTX A4000（SM86）、CUDA 12.8。基准发现 WMMA 融合核在实际层
多行输入下明显慢于 cuBLAS 驻留权重路径，数值保存在 `results/`。
旧打包图插件保留首次解包和设备驻留权重，用于比较；新 W4A16 插件使用融合
分块 GEMM，寄存器中解包缩放，不创建整层 FP16 文本权重。打包 nibble 保留，
scale 舍入到 FP16。改编的 Marlin 版本与许可见 `perception/visual_jev/trt/marlin/`。
文本独立 Q4 引擎约 2.06 GB，视觉和文本合并整图为 2.92 GB。GPU 整图约 94 ms，
含传输约 110 ms，两题概率对原 CPU 最大差异 0.00402。
1、2、4、32 题都一次 enqueue，Graph 重放和问题隔离检查通过。
同量化权重、HF Qwen3VLTextModel / SDPA / CUDA Graph 的前缀约 53.59 ms、
双题约 32.50 ms；原生 TRT 对应约 49 ms、28 ms，视觉塔约 11.5 ms。
Go2 目标仍为 TensorRT 8.5 / Orin SM87。

目录内的 `models/` 保存固定版本与转换图，`results/` 保存 JSON、图像输入及日志，
`build/` 保存插件与 PyTorch 扩展产物。Go2 需使用本机 TRT 8.5 重新生成引擎。
