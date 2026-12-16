# Visual Jev 机载决策服务

模型为 `eduardoworrel/Visual-Jev-4B-ONNX-S1S2`，固定 revision
`4e63cd761843e2d7cff49dc222823a7abcfd7f5f`。原 Visual Jev 4B LoRA
已经合并进 Qwen3-VL-4B；文本权重为 INT4 RTN、block 32。
原文件已完整下载、校验并部署至 Go2 的
`/home/unitree/SCAN-Planner/perception/models/visual_jev_4b_onnx/`。

## 当前 Scan 栈：A4000 TensorRT 服务

Jev 默认关闭。设置 `SCAN_JEV_ENABLE=1`（或兼容的 `SCAN_JEV_NAVIGATION=1`）
后，`start_scan_stack.sh` 会在前置相机启用时，把已构建的整图引擎启动在
A4000 `10.126.56.7`，使用 TensorRT 10.13 和空闲 GPU 0。模型和插件已在服务器：

```text
/data/AnyaCoder/tensorrt_lab/visual_jev/models/visual_jev_4b_onnx/visual_jev_q4.engine
/data/AnyaCoder/tensorrt_lab/visual_jev/build/trt-sm86/libvisual_jev_trt.so
```

可从工作站单独启动、查看或停止服务：

```bash
./tools/start_visual_jev_a4000.sh
./tools/start_visual_jev_a4000.sh --status
./tools/start_visual_jev_a4000.sh --stop
```

服务监听 `8771`。RViz 按需从 `http://192.168.76.1:8765/frame.jpg` 抓取前置
相机 JPEG，以 `image_base64` 发送给 A4000；右侧面板显示候选判断和概率，
左侧 Front Camera 继续显示相机，不在右侧重复显示画面。

## Go2 独立服务与接口

2026-12-05 实机读取：Orin NX 16GB，L4T R35.3.1、CUDA 11.4.315、
TensorRT 8.5.0.2。Node 22.23.5 ARM64 与依赖放在本目录的
`runtime/`、`node_modules/`，版本见 `package.json`。

从工作站仓库根目录运行；当前狗热点地址为 `192.168.76.1`：

```bash
GO2_HOST=unitree@192.168.76.1 ./tools/start_visual_jev.sh
GO2_HOST=unitree@192.168.76.1 ./tools/start_visual_jev.sh --status
GO2_HOST=unitree@192.168.76.1 ./tools/start_visual_jev.sh --stop
```

机载端口为 `8771`。`GET /health` 返回实际后端，`POST /decide`
接收问题，`GET /latest.json` 返回最近决策。默认读取
`http://127.0.0.1:8765/frame.jpg`，也可通过 `image_base64` 提供 JPEG。
每个问题给出 2–16 个候选，返回候选概率与 logits，支持一次提交多个问题。

```bash
curl -sS http://192.168.76.1:8771/decide \
  -H 'Content-Type: application/json' \
  --data-binary @perception/visual_jev/example_request.json
```

服务日志为 `/tmp/scan_planner_logs/visual_jev.log`。
`tools/start_visual_jev.sh` 用于独立启动 Go2 CPU INT4 服务；它不由当前 Scan 栈
默认启动。CPU 路径使用原始 4-bit ONNX 权重，不依赖 TensorRT 引擎，速度低于
TensorRT 整图后端。Go2 当前没有整图 `.engine` 和 TRT 插件；要在 Go2 启动 TRT
后端，需先单独运行 `tools/build_visual_jev_trt.sh`。
模型只做场景选择判断，不会发布导航目标或触发狗的运动。
CPU 默认使用 4 个线程、逐题后缀；`VISUAL_JEV_QUESTION_BATCH=4`
启用 CPU 问题打包。`VISUAL_JEV_TEXT_BACKEND=trt` 优先选择一次调用的 W4A16
完整图；整图包含本次请求的全部问题。`trt-staged` 选择原生 FP16 分段基线。
已有服务需要先停止，再启动以应用后端变更。

## 代码分工

| 文件 | 职责 |
| --- | --- |
| `server.mjs` | HTTP、相机 JPEG、请求校验与状态 |
| `model.mjs` | 固定模型加载、tokenizer 核验与后端选择 |
| `decision.mjs` | 图像特征、共享前缀、问题打包与候选读出 |
| `full_graph.mjs` | 整图输入、一次调用与候选结果封装 |
| `prepare_graph.py` | CPU/TensorRT 图转换与公共子表达式合并 |
| `q4_weights.py` | 外部权重读取、INT4 重排与 FP16 基线导出 |
| `prepare_full_graph.py` | 连接视觉、独立问题注意力、特征注入和选项读出 |
| `trt_session.mjs`、`trt/bridge.py` | 常驻 TensorRT 进程与设备张量引用 |
| `trt/matmul_nbits.cu` | TensorRT 动态 INT4 插件、解包缓存与 cuBLAS 调用 |
| `trt/rms_norm.cu` | FP32 RMSNorm、LayerNorm 与残差融合 |
| `trt/q4_gemm.cu`、`trt/marlin/` | 保留 INT4 存储的分块融合矩阵乘 |
| `trt/build_engine.py` | 动态形状配置、引擎与 timing cache 构建 |
| `download_model.py` | 固定版本下载与 SHA-256 校验 |

预处理、embedding、M-RoPE 和选项读出复用固定版本的 `@s1s2/web`。
多题后缀紧密拼接，通过 `branch_ids` 构建块状注意力，每题只读取共享前缀
和本题历史。位置编码在每题起点重置，候选 hidden state 按各题最后一个 token 读取。
CPU 图在预填充或单题时调用原生融合 GQA，多题时使用展开注意力。

## 性能修改

默认构建保留文本的打包 INT4 权重，使用融合 W4A16 GEMM。离线只重排 nibble
和 scale：运行时以异步流水读取打包权重，在寄存器中解包、缩放，再用 FP16
Tensor Core 做乘法、FP32 累加。没有整层 FP16 文本权重或解包缓存。
Marlin 内核改为支持每 32 个 K 元素一组的 scale；原始 FP32 scale 在导出时舍入
到 FP16，负值保留。128 元素的源分组可以将同一 scale 重复至四个子组。
源码、版本和 Apache-2.0 许可见 `trt/marlin/NOTICE.md`。

完整引擎连接 `视觉→图像特征 ScatterND→前缀和所有问题→选项打分`，本次请求只
执行一次 enqueue；同形状重放整张 CUDA Graph。前缀 token 使用 `branch_ids=-1`，
每题只能读前缀与自己的历史；位置编码在每题起点重置。图内直接返回候选概率和
logits，Node 不收发视觉特征、hidden state 或 KV。视觉塔保持原生 FP16 MatMul。
文本独立 Q4 引擎为 2.06 GB，视觉和文本合并的整图为 2.92 GB；原生 FP16 分段
基线分别为文本 7.30 GB、视觉 0.85 GB。A4000 引擎用于服务器测试，Go2 重新构建 SM87 引擎。

INT4 动态插件保留为打包图的执行路径：首次解包并缓存 FP16 权重，后续直接调用
cuBLAS；重复使用 handle 和 stream，跨流读取通过 CUDA event 衔接。原 WMMA
融合核在真实层尺寸下慢 12–20 倍，实验实现和对照保存在 `debug/tests/visual_jev/`。

归一化插件将残差和 sum-of-squares 保持为 FP32，修复 FP16 平方溢出导致整行
hidden state 归零的问题。视觉 LayerNorm 使用两遍 FP32 均值与方差。
单图视觉塔将 24 个注意力循环展开，默认编译网格 `[1,20,36]`，对应相机图像
预处理后的 320×576 像素、180 个图像 token。其他网格使用原始 CPU 视觉图，
再次输入匹配网格会恢复 TensorRT 整图。图像 token 直接填视觉特征，不读取占位
embedding；FP16 embedding 使用 65536 项查表转成 FP32，实际输入与原路径逐字节一致。

GQA 以 `[batch, kv_heads, query_groups, sequence, head_dim]` 做广播，
去掉每层 K/V 的四倍 `Tile`。TensorRT 桥在前缀推理后保留设备端缓存，
后缀直接引用原地址，最后释放。桥复用设备缓冲，按形状和地址缓存 CUDA Graph，
通过 TensorRT 8.5 起提供的 named tensor I/O 与 `enqueueV3` 执行。

## 已测结果与当前状态

| 检查 | 结果 |
| --- | --- |
| Go2 原始 INT4 CPU，相机两个问题 | 30.846 秒；office 0.97386、无人 0.96326 |
| Go2 分项 | 视觉 7.937 秒、前缀 14.142 秒、后缀 7.984 秒 |
| 第一版 TensorRT INT4 插件，Go2 | FP32/FP16 × 动态行数 1、7、13，共 6 项通过 |
| 第一版 Node/Python TensorRT 桥，Go2 | 两种动态长度通过，最大误差 4.77e-6 |
| 分组注意力与原算子对照，工作站 | 4 组，最大误差 7.46e-7 |
| 无填充三题打包与独立原算子对照 | 最大误差 1.20e-6；跨问题影响为 0 |
| 完整模型四题，对照原运行器 | 答案一致；候选概率最大差异 0.000688 |
| 重构后的 HTTP 服务，相同保存图 | 两题输出与原运行器完全相同，单次 8.571 秒，工作站 CPU |
| 原融合 INT4 核，A4000 SM86 | 真实层尺寸 8–180 行时比驻留权重 GEMM 慢 12–20 倍，已从生产插件移除 |
| 驻留权重 GEMM，A4000 SM86 | `(K,N)=(2560,4096…9728)` 等实际层，稳态约 52–162 µs |
| INT4 插件，A4000 / TRT 10.13 | 26 组通过，含负 scale、实际层尺寸、动态 M、FP32/FP16 |
| RMSNorm / LayerNorm / 残差插件 | 36 组通过，含 FP16 平方会溢出的大幅值输入 |
| CUDA Graph 与设备引用 | 8 组通过，含改数据、改形状、缓存串接与释放 |
| 原生 TensorRT 文本，234-token 前缀 | GPU 热运行约 49 ms |
| 原生 TensorRT 文本，双题打包 101 tokens | GPU 热运行约 28 ms |
| 相同量化来源 FP16 权重，HF Torch 2.8 SDPA + CUDA Graph | 前缀 53.59 ms，双题 32.50 ms |
| TensorRT 视觉，720 patches | GPU 热运行约 11.5 ms |
| 视觉与文本均使用 GPU，同一保存图 | 两题答案一致，概率最大差异 0.00450 |
| 完整 Node JPEG→HTTP，A4000 | 最终复测首轮 1.161 秒；随后四轮 0.452–0.705 秒，中位 0.566 秒 |
| 新 W4A16 融合插件 | 50 组通过：实际 K/N、负 scale、动态 M、Graph 重放 |
| 视觉＋文本＋读出一次整图，335 tokens | 引擎 2.916 GB，GPU 热运行约 94 ms，含传输约 110 ms |
| 完整图数值对照 | 两题答案一致，概率最大差异 0.00402 |
| 改动另一道题 / 改变图像 | 第一题逐值不变 / 输出随图像变化 |
| 完整图动态问题数 | 1、2、4、32 题均一次调用，答案与独立题一致 |
| 完整图 JPEG→HTTP，含 embedding 查表 | 七轮：首轮 0.730 秒，热运行 0.310–0.414 秒，中位 0.389 秒 |
| TensorRT 8.5 头文件 + CUDA 11.8 / SM87 | RMSNorm、原 INT4、新 Q4 插件编译通过 |
| 新 Q4 插件，CUDA 11.4.152 + TRT 8.5 头文件 / SM87 | 编译通过，匹配 Go2 的 CUDA 11.4 版本线 |

CPU 四题打包的重复测量没有稳定加速：4 线程后缀中位数，逐题 5.91 秒，
打包 6.33 秒。因此 CPU 默认保留逐题路径。工作站耗时与 Go2 分开记录，
单次 HTTP 耗时不作为稳定加速比。

GPU 计算时间来自 CUDA event；完整 HTTP 时间包含 JPEG 解码、原始 SDK 预处理、
embedding、IPC 与候选读出。Torch 对照使用真实 HF Qwen3VLTextModel、相同 INT4
来源展开的 FP16 权重、相同位置与问题，DeepStack 采用与 ONNX 相同的零填充表示。
这组 FP16 解码计算 TensorRT 快约一成，测量未包含 Torch 视觉塔。
新 W4A16 整图 GPU 计算约 94 ms，原分段 FP16 三段计算合计约 89 ms；
一次调用省去阶段间传输与第二遍权重读取，完整服务的收益按 HTTP 单独记录。
相同 embedding 查表下，两组七轮服务热运行中位数为整图 388.5 ms、
FP16 分段 504.0 ms。新结果在 `debug/visual_jev/trt_q4_full/`；32 题
这一轮 GPU 约 934.8 ms，仍然只调用一次完整图。

原始视觉 MatMulNBits 的 `accuracy_level=4` 使用 INT8 中间激活。改用 FP32 激活
参照时，TRT image_features 平均绝对误差为 0.01775，原始 INT8 激活路径为 0.03788。
完整 W4A16 图的 office 概率为 0.98484、无人为 0.99038；同图原始 CPU 为
0.98082、0.99082。该图的数值对照用于检查转换，未覆盖更多场景。
Go2 电池耗尽后尚未运行这版完整 GPU 引擎；服务器 A4000 延迟单独记录。
原始 JSON、特征与环境记录在工作站 `debug/visual_jev/trt_a4000/`。

## 构建与复测

工作站 Python 需要 `numpy`、`onnx`；本地对照还需要 `onnxruntime`。
Go2 使用系统 TensorRT、CUDA 和 NumPy。

```bash
# 本地逻辑与完整模型对照
python3 debug/tests/visual_jev/test_visual_jev_attention.py
node debug/tests/visual_jev/test_visual_jev_decision.mjs

# 上电后：同步核心和图，编译、测试插件及设备缓存，再构建整图
GO2_HOST=unitree@192.168.76.1 ./tools/build_visual_jev_trt.sh
```

构建脚本重排文本 INT4 权重、准备视觉 FP16 常量并连接完整图，同步插件和转换图，
在 Go2 运行原 INT4 插件、Q4 插件的 50 项动态形状回归和设备缓存测试后构建完整引擎。
`VISUAL_JEV_VISION_GRID='1 20 36'` 选择视觉网格；问题数动态 1–32，
整图 token profile 最大 4096。构建日志为 `debug/visual_jev/full_graph_engine_build.log`。

GPU 实验与日志保存在 `AnyaCoder@10.126.56.7:~/tensorrt_lab/visual_jev/`；
该 Conda 环境安装了 TensorRT 10.13.3.9，用于 A4000 完整推理。部署目标仍是
Go2 系统 TensorRT 8.5.0.2。实验目录的单一构建与测量入口为
`debug/tests/visual_jev/visual_jev_trt_lab_build.sh`，运行前通过 `CUDA_VISIBLE_DEVICES` 选择空闲卡。

默认产物为 `visual_jev_q4.engine` 及网格描述 `visual_jev_q4.json`。
FP16 分段基线使用 `text_native_fp16.engine`、`vision_native_fp16.engine` 和
`vision_native_fp16.json`。Python 路径通过 `VISUAL_JEV_PYTHON` 指定，插件路径通过
`VISUAL_JEV_TRT_PLUGIN` 指定，默认使用 Go2 系统 Python 和本目录编译产物。
模型、运行库与生成的诊断结果均在 Git 忽略目录内。

相关 Python 文件使用 Black 统一为 100 列、Python 3.8 语法，Ruff 检查通过。
整理后重跑 50 项 Q4 回归和整图问题隔离检查，候选概率与整理前逐值一致；
完整服务这一轮热运行中位数为 398 ms，动态 1、2、4、32 题检查通过。
工作站工具安装在 `runtime/lint/`，可复查：

```bash
perception/visual_jev/runtime/lint/bin/ruff check --target-version py38 --config line-length=100 \
  perception/visual_jev/*.py perception/visual_jev/trt/*.py debug/tests/visual_jev/*.py
perception/visual_jev/runtime/lint/bin/black --check --line-length 100 --target-version py38 \
  perception/visual_jev/*.py perception/visual_jev/trt/*.py debug/tests/visual_jev/*.py
```

## 常驻服务连续 100 次测量

32 张历史 Go2 前相机原始 JPEG，包含 30 张 1920×1080 标定采集图和两张
1280×720 办公室画面；搭配五组不同问题，每次两题，共 100 组不重复的图像／问题
组合。同一服务预热 20 次后，用 HTTP 长连接连续串行请求 100 次，中间没有重启。

服务器 A4000 实测成功 100/100，全部一次整图、全部 Graph 重放。端到端均值
575.34 ms、中位数 565 ms、P95 574.30 ms、P99 601.83 ms，GPU 中位数
93.99 ms、P95 96.17 ms。最慢第 77 次为 2169 ms，其中 CPU 预处理
1458.21 ms，GPU 为 95.79 ms，该次保留在统计中。前、后 20 次端到端中位数
分别为 567 ms 和 562 ms。

原始 1920×1080 图对应的 97 次请求中位数为 565 ms，1280×720 图对应的
3 次请求中位数为 367 ms；原始 JPEG 解码与预处理计入端到端时间。
完整配对、输出与逐次计时在 `debug/visual_jev/stress_100_results/report.md` 和相邻
JSON/JSONL；服务器在 `results/service_100/` 保存同样记录。

复测入口为 `debug/tests/visual_jev/benchmark_visual_jev_service.py`：

```bash
# GPU lab，使用已有的 32 张图片及 100 个配对请求
CUDA_VISIBLE_DEVICES=4 python debug/tests/visual_jev/benchmark_visual_jev_service.py \
  --root "$PWD" --dataset results/stress_100_inputs --output results/service_100
```
