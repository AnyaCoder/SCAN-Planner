# ProFocus · Go2 办公室导航

从 `~/SCAN-Planner/foxy_ws` 运行。Go2 连接工作站 USB 网卡的 `Go2-PC` 热点，
SSH 到 `192.168.77.2`。工作站和 Go2 均需编译更新后的 Foxy `scan_planner`。
Go2 的 `~/SCAN-Planner/perception/engines/depth_anything_v2_indoor_small_fp16.engine`
使用 TensorRT 8.5 为本机编译，输入是 `pixel_values`，输出是 `predicted_depth`。

```bash
SCAN_PROFOCUS=1 ./tools/start_scan_stack.sh --restart
```

Go2 自己开 AP 时，工作站连接 `Go2-Explore`。使用工作站配置好的 VLM 转发时运行
`systemctl --user start go2-vlm-upstream.service`，再给启动命令设置
`GO2_WIFI_HOST=192.168.76.1` 和
`SCAN_VLM_API_URL=http://127.0.0.1:18001/v1/chat/completions`。
Go2 上的客户端也需要访问该 VLM 时，再启动 `go2-vlm-ap.service`。
Go2 前置相机由狗上的 `go2-front-camera.service` 提供。相机服务单独停止后，
在 Go2 上运行 `systemctl --user start go2-front-camera.service` 恢复相机。

在 RViz 的 ProFocus 面板输入任务并启动。面板显示狗头朝上的 10 m 点云图、
出口编号和模型依据。俯视图使用最近 5 秒的双 LiDAR 融合点云，并用每帧 TF
配准。地面为灰色，障碍颜色随点密度加深，去除地面以上 1.2 m 的回波。
全景采集、前往路点、逐段回退和终点确认在 RViz 审批。停止任务时取消当前
SCAN 目标或 Unitree Sport 转向，等待里程计确认停稳。

## 代码结构

- `node.py` 管理 ROS 话题、传感器数据与 SCAN 和 Sport 指令。
- `mission.py` 编排全景观测、语义查询和选路，`search.py` 维护导航图与 BD-MCTS 排序。
- `protocol.py` 定义任务、候选生成和 ROS 接口共用的操作类型。
- `candidates.py` 从 RGB 和深度提出路点并调用 SCAN 的地面反投影代码。
  `vision.py` 处理图像证据和 RViz 叠图。

## 论文实现

- **语义地图与主动感知**。Go2 在每个停靠点原地左转八次，每次转 45°，停稳后采集一帧。
  八帧按起始朝向和相对方位组成该停靠点的全景观测。模型并行检测八个视图，
  CameraInfo 与 TF 用于把检测框的方位换算到停靠点的起始朝向。
  Go2 对同一相机帧去畸变后的画面运行 Depth Anything V2 Indoor Small。
  工作站 SAM2.1 Tiny 用检测框提示生成掩膜。将掩膜像素从原始鱼眼坐标映射到
  校正后的深度图，取深度中位数作为物体远近线索。
  补看从这八帧中选一个视图和一个区域，感知模型回答区域问题。
  感知模型接收问题和裁剪图。编排模型根据任务、轨迹、语义地图及本轮问答决定是否继续查询，
  并结合候选方位对比通向不同候选点的区域。
  候选点评分使用任务、轨迹、带方位的问答及候选点位置，对应论文式 (7)。
  三个推理阶段默认共用本地 Qwen llama.cpp 服务。
- **候选点与 BD-MCTS**。VLM 每个视角最多提出一个地面像素点，输入为同帧校正的 RGB
  和单目深度图。用相机标定、TF 和 VLM Shadow 的地面拟合与 LiDAR 射线精修把像素换成世界坐标。
  SCAN 使用局部地图试规划，返回可达邻居和 A* 路径长度。视觉候选没有可达的新路点时，
  从已知空闲区域和未观测区域的交界补候选。批准路点后，SCAN 规划执行轨迹。
  物体、裁剪区域和候选路点使用同一停靠点的方位基准。决策模型接收当前停靠点的
  完整语义观测和短名单，通过路径上的路点编号读取文本记忆，对应论文式 (13)。
  新叶的语义评分初始化为 `Q`，访问数为 0。扩展后沿根到当前路点更新均值。
  候选按访问加权路径价值减去归一化导航图最短路距离排序，默认距离权重 0.25，
  保留三项，每个父节点最多两项。最终决策按编号选路并引用沿路观测。
  再次提出已有路点时把连边记入导航图，搜索树保留原父节点。导航图最短路用于
  距离惩罚和安排移动。执行失败的连边从导航图移除，任务继续观察和选择路线。
  每站对当前全部未访问邻居判断镜面路线，重新发现的旧路点也参与判断。
  已有路点保留价值统计，新路点用本次语义评分初始化。
  到达首个未展开的路点后开始新一轮观测。
  轨迹记录使用 SCAN 回执后的实测位置，搜索树按规划路点的编号保存语义观测。
- **运动执行**。位移通过 SCAN 的 `/planning/mission_goal`，由 Go2 发布带目标编号的回执。
  RViz 批准全景采集后，八个转向直接调用 Unitree Sport，以狗端 IMU 航向反馈完成。

## 模型准备

工作站的 `foxy_ws/perception/.venv` 需要安装 ONNX Runtime。模型使用
[`onnx-community/sam2.1-hiera-tiny-ONNX`](https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/tree/814a066640debee5a91e70aa401fb8e17e030503/onnx)
的 `vision_encoder_int8.onnx`、`prompt_encoder_mask_decoder_int8.onnx` 及各自的
`.onnx_data`，放在 `perception/models/sam2.1-hiera-tiny`。从 `foxy_ws` 在装有
`onnx` 的 Python 环境运行以下命令，生成适配 CPU 的模型文件。

```bash
PYTHONPATH=ProFocus python3 -m profocus.prepare_sam2 perception/models/sam2.1-hiera-tiny
```
