# 当前施工：长程任务导航

更新日期：2026-12-06

## Visual Jev 4B INT4 机载部署与加速

工作站启动 SCAN 服务时会在前置相机启用的情况下自动启动 A4000 上的
TensorRT W4A16 整图服务。RViz 右侧复用审批面板，移除俯视图区域，增加
问题/候选编辑；按需从 Go2 前置相机抓取 JPEG 并发送给 A4000，显示 Jev
判断与概率。左侧已有 Front Camera 显示保留，右侧不再显示相机画面。
判断只显示结果，不下发导航或运动指令。

固定社区 ONNX 模型 revision `4e63cd761843e2d7cff49dc222823a7abcfd7f5f`，
原始文件完成 SHA-256 校验并部署 Go2。Node/ONNX Runtime CPU 服务在机载
8771 端口完成前相机两个问题的问答，端到端 30.846 秒。实机系统读取为
L4T R35.3.1、CUDA 11.4.315、TensorRT 8.5.0.2。

指定的 implicitcue 环境与 `~/tensorrt_lab/visual_jev/` 已跑通完整 GPU 引擎。
默认构建保留打包 INT4 文本权重，融合核在寄存器中解包、缩放，再做 FP16 Tensor
Core 乘法与 FP32 累加；没有整层 FP16 文本权重缓存。文本引擎 2.06 GB，视觉、
文本和选项读出合并的一次调用整图为 2.92 GB。FP16 分段基线文本为 7.30 GB、
视觉约 0.85 GB。归一化插件使用 FP32 残差和平方归约，修复 FP16
溢出导致整行 hidden state 归零。视觉单图循环展开为注意力，按 `[1,20,36]`
网格编译。默认服务一次 enqueue 完成视觉、全部问题和读出，重放整张 CUDA Graph；
Node 只收候选概率与 logits。其他视觉网格使用原 CPU 图。

A4000 / TensorRT 10.13.3.9 上，同一保存相机图的视觉塔约 11.5 ms、234-token
前缀约 49 ms、101-token 双题打包约 28 ms，GPU 计算合计约 89 ms。
相同量化来源 FP16 权重的 HF Torch 2.8 / SDPA / CUDA Graph 对照为前缀
53.59 ms、双题 32.50 ms，TRT 解码延迟降低约一成。完整 JPEG→HTTP 热运行
约半秒，两题答案与原始 CPU 一致，概率最大差异 0.00450。

新 W4A16 完整图 GPU 热运行约 94 ms、含传输约 110 ms，JPEG→HTTP 七轮首轮
0.730 秒、其余 0.310–0.414 秒，中位 0.389 秒。两题答案一致，概率最大差异
0.00402。1、2、4、32 题均一次调用；改第二题不影响第一题，改图像会改变输出。
新增 50 项 Q4 回归通过，覆盖负 scale、实际矩阵、动态 M 与 Graph 重放。
FP16 embedding 改查表，实际模型输入与旧路径逐字节一致。额外 K/N 分块未带来
收益，实验配置已移除。新 Q4 插件通过 TRT 8.5 头文件、CUDA 11.8 / SM87 编译。
进一步用 CUDA 11.4.152 与 TRT 8.5 头文件编译 SM87，新 Q4 插件通过，
与 Go2 CUDA 11.4 版本线一致。相同 embedding 查表下，分段 FP16 服务热运行
中位数为 504.0 ms，整图为 388.5 ms，降低约 23%。
安装 Ruff 0.17.6 与 Black 26.10.1，23 个相关 Python 文件完成格式整理并通过
静态检查；去掉未使用导入与变量，将基准中的循环回调显式绑定到当前张量。
整理后 50 项 Q4 与 5 项注意力对照通过，整图候选概率与整理前逐值一致；
HTTP 热运行复测中位数 398 ms，1、2、4、32 题仍均为一次调用。

追加常驻服务的 100 次连续测量：32 张原始 Go2 相机图、五组问题，每次两题，
100 组不重复图像／问题配对。预热 20 次后连续串行请求，成功 100/100、Graph
重放 100/100；端到端中位数 565 ms、P95 574.30 ms、P99 601.83 ms，GPU
中位数 93.99 ms。第 77 次出现 2169 ms 长尾，CPU 预处理 1458.21 ms、GPU
95.79 ms，保留于统计。前、后 20 次中位数为 567/562 ms。97 次原图为
1920×1080，3 次为 1280×720。报告与逐次记录在
`debug/visual_jev/stress_100_results/`；新增基准通过 Ruff/Black，分位数与 NumPy 交叉核对。

INT4 打包插件保留首次解包缓存与 cuBLAS 路径；原慢 WMMA 实验移至 debug。
26 组 INT4、36 组归一化、8 组 Graph/设备引用回归通过。两个插件通过 TRT 8.5
头文件与 CUDA 11.8 / SM87 编译。GQA 去掉四倍 KV Tile，问题使用块状注意力打包，
KV 常驻 GPU，桥复用设备缓冲和 CUDA Graph。CPU 默认逐题。服务按 HTTP、模型、
决策和 TRT 桥分工，图像占位 embedding 直接填视觉特征，输入与原路径逐字节一致。

机器人电池耗尽后尚未运行这版完整机载 GPU 引擎，A4000 结果单独记录。
Visual Jev 的测试与基准统一放在 `debug/tests/visual_jev/`。机载构建在工作站生成
Q4 ONNX 样例，再由 Go2 的 TensorRT 8.5 编译并执行 50 项 Q4 动态形状和 CUDA Graph
回归；运行侧只依赖 TensorRT、CUDA 与 NumPy。
Go2 构建入口为 `tools/build_visual_jev_trt.sh`；当前 A4000 服务入口为
`tools/start_visual_jev_a4000.sh`，Go2 独立服务入口为 `tools/start_visual_jev.sh`。
详细记录见
[perception/visual_jev/README.md](perception/visual_jev/README.md)。

## FAST-LIO 内存增长修复

20:42:29 Go2 内核因内存耗尽杀掉 `fastlio_mapping`，当时匿名驻留内存约
9.6 GiB。此前稠密保存补丁每帧追加完整配准点云，仅在保存时降采样；重复
扫描也会持续增长。重启后约 2 分钟为 425 MiB，约 11 分钟已到 1.56 GiB。
保存缓冲已改为按现有 5 cm 体素增量累计点数和 XYZ、强度质心，保留
完整保存地图及 `/map_save` 接口，不增加启动参数。Go2 仅构建 FAST-LIO
的 `fastlio_mapping` 目标并通过原脚本重启，导航窗口和雷达定位参数沿用原值。
三项离线回归通过；Go2 对照十万点的 PCL 降采样结果，最大误差约
1.2e-7，六千帧重复扫描的体素数及驻留内存均未增长。重启前已保存并备份
当次地图与旧地图。新版本运行约两分半时驻留内存约 149 MiB，双雷达、
里程计、规划及 RViz 已恢复。运行约 23 分钟时驻留内存约 181 MiB，后续
更长时间和更大范围的地图仍需使用中观察。

保存实现已统一到 `fast_lio_dense_map_save.patch`，删除叠加的临时补丁和
安装特殊分支；移除未使用的 `pcd_save.interval`、旧分帧保存计数器及过时
注释。保留三项独立内存与质心回归，删除未接入自动测试的一次性对照代码。
与桥接回归合计六项通过，固定上游版本上的补丁应用及重复安装检查通过。
整理后的 Go2 `fastlio_mapping` 目标编译通过，清理过程保持服务运行。

## 中心线实验撤销

按用户要求移除本轮实时几何中心线实验，包括算法、状态、话题、Wi-Fi 桥、
RViz 显示、测试及流程文档，并撤回为该实验补充的射线起点更新。
窗口与栅格配置沿用原值。
工作站与 Go2 仅构建 `plan_env` 和 `scan_planner_node` 目标，均通过；桥接回归
3 项通过。撤销版本已同步并局部重启导航、两端桥和
工作站 RViz，雷达、FAST-LIO 与 lio_bridge 进程保持运行。工作站实时图中
已无本轮中心线及自由空间话题。
此前为部署实验新增的局部重启参数已撤回，启动与停止脚本恢复原有接口。

## RViz 显示检查

对照原作者 `wuyi2121/SCAN-Planner`，不是 `AnyaCoder` 的远程仓库：

- [main / default.rviz](https://github.com/wuyi2121/SCAN-Planner/blob/b645d902d9a323a5f26e1da7d691d651fea916be/src/planner/plan_manage/launch/default.rviz)：
  占用图、膨胀图默认关闭，二者 `Decay Time` 均为 0，颜色为 Z 轴 `AxisColor`。
- [ros2-community / default.rviz](https://github.com/wuyi2121/SCAN-Planner/blob/d0b921c9b05a6d291d144d60882b2e0e88d2c0e0/src/planner/plan_manage/launch/default.rviz)：
  两层默认开启，`Decay Time` 均为 0，均按 Z 高度自动确定色带范围。
- 当前真机加载 `default_real.rviz`。其中 `Occupancy` 曾设置为 3600 秒，
  会在 RViz 中累积一小时的地图快照；滑窗移动或障碍衰减后，旧快照仍会显示。
  该设置来自此前路点编辑提交 `5922491`，上游没有这个设置。
  现已恢复为 0 并重开 RViz，只显示最新地图快照。
- 撤销前静止抽样：边界为 10 m × 10 m × 5 m；1437 个占用点、88804 个
  膨胀点均在当前边界内，越界点为 0。发布端按滑窗索引遍历，彩色旧区域
  的残留来自显示累积。白色 `Current Scan` 是实时原始融合回波，其显示没有
  按占用地图边界裁剪，因此窗口外仍可能出现白色实时点。
- 橙红色来自 `AxisColor / Z` 的高度色带，低处为红／橙色。膨胀层沿用向上
  0.1 m、向下 0.4 m 的原有配置，底部体素也会被着成橙红色。两层各自自动
  计算高度范围，所以同一高度在两层中可能颜色不同，范围变化也会改变颜色。
  颜色编码的是高度；是否占用由话题中的点和膨胀缓冲表示。

本轮显示修复只改旧帧保留时间；10 m × 10 m 窗口、5 cm 栅格及原有颜色配置
保持原值。

## 手动目标失败恢复

2D Goal Pose 规划失败后，每次后退一次再规划一次。后退次数不设上限，
沿用现有后方碰撞查询；后方无可退空间时，连续规划失败五次才停止并释放目标。
每次成功后退都会清零连续规划失败次数。任务模式仍使用已有任务恢复流程。
工作站和 Go2 Release 编译通过。隔离 ROS 模拟验证连续四次“一次失败、一次后退”，
后方阻塞后恰好连续失败五次释放目标；0.18 m 半径和固定膨胀显示两项回归通过。
Go2 规划器、控制器已更新重启，雷达和定位保持运行。

## 谨慎模式

RViz 面板提供“谨慎模式”开关，默认开启，规划速度为 0.4 m/s、加速度为
0.3 m/s²；关闭后恢复原有配置的 0.75 m/s、0.5 m/s²。控制器同时限制平移合速度
和速度变化率，模式切换时逐渐减速，紧急停车仍立即执行。
模式通过 `/planning/navigation_command` 的 `cautious on` / `cautious off` 切换，
`/planning/cautious_mode` 发布当前状态。切换同步更新规划器、B 样条优化器和控制器，
执行中的目标触发重规划。启动可用 `SCAN_CAUTIOUS_MODE=0` 或
`ros2 launch scan_planner run.launch.py cautious_mode:=false` 关闭。
限速使用原有 B 样条速度、加速度参数和时间重分配算法，保留原有可行性容差。
首次真机目标暴露出额外收紧容差导致轨迹被连续拒绝，本轮已撤回该容差修改。

工作站和 Go2 的 Release 编译均通过。工作站规划器 33 项检查及三项 TCP 桥回归通过，
Go2 的模式切换集成测试和三项速度、加速度回归通过；测试速度输出使用隔离话题。
新版本已同步到 Go2 并重启规划器、控制器和两端状态桥，实测工作站经 TCP 桥
关闭、再开启模式成功，规划器和优化器当前限值确认为 0.4 m/s、0.3 m/s²。
更新界面时发现 FAST-LIO 已以 `std::bad_alloc` 退出，已用原启动配置恢复定位，
双雷达点云、里程计和地图重新发布；定位重启前的待审批候选已重新观测生成。
工作站继续同时收到前后圆柱 ID 0 和 1，真机运动仍由操作员在 RViz 审批。

## ProFocus 办公室导航

`SCAN_PROFOCUS=1 ./tools/start_scan_stack.sh --restart` 从工作站启动
独立 [ProFocus](ProFocus/README.md) 任务与 RViz 审批面板。SCAN 提供
基于占用地图的路径规划和位移回执。每个停靠点通过 Unitree Sport 连续执行八次
45° 原地左转，每次停稳后取一帧。ProFocus 并行检测八个方向的图像，建立语义地图。
区域查询使用已采集的视图。编排模型判断证据充分后，BD-MCTS 为候选路点排序，
决策模型结合语义地图、查询和轨迹选择下一路点或终点。
检测使用原始视图，补看感知使用问题与对应裁剪。物体与新候选点的方位统一以
同一停靠点的朝向为零。决策通过短名单的路点编号读取沿途文本记忆。
短名单保留尚未到访的路点，包括语义评分为零的路点。短名单为空时，决策可回报探索穷尽。
Go2 按需运行 Depth Anything V2 Indoor Small，工作站用 SAM2.1 Tiny 生成物体掩膜，
掩膜内的单目深度中位数用于比较远近。VLM 逐视角根据对齐的 RGB 和深度图提出地面候选，
复用 VLM Shadow 的地面拟合、相机射线求交和 LiDAR 射线深度精修转为世界坐标。
SCAN 试规划后才把视觉候选接入导航图。没有可达的未访问视觉候选时，从已知空闲栅格和
未观测栅格的交界补充候选。BD-MCTS 的最短路使用 SCAN 返回的路径长度。
执行路线与排序使用同一条最短路。停靠轨迹保存实测位置，区域查询可以比较候选方向。
路点匹配同时参考原目标与实测停靠位置。返程连边由 SCAN 按返程方向试规划后登记。
每个地图前沿按距离依次试规划，找到该前沿的可达观察点后处理下一前沿。
每站观测评估全部未访问的出邻居，包括重新发现的旧路点，镜面判断作用于当前站的路线。
已有路点保留 BD-MCTS 的价值统计，新路点按语义评分初始化。
ProFocus 源码纳入本仓库的 `ProFocus/`，候选生成、图搜索和 ROS 接口分别维护。
邻居查询使用独立请求编号，多个工作站按编号接收各自的 SCAN 回答。
本轮修复通过工作站 Release 编译、现有检查及前沿与镜面路线的离线回放。
SCAN 的路径规划、避障和局部地图使用双 LiDAR。
L1 的 `/utlidar/cloud_base` 使用固定外参直接转换到 Mid-360 的 `body` 系。
重叠地面用于约束外参的高度、横滚和俯仰，融合外参与里程计启动对齐独立。
SCAN 的双圆柱碰撞查询使用固定 0.18 m 半径（直径 0.36 m），圆心沿查询朝向前后偏移
0.18 m。障碍膨胀点云恢复统一固定半径，RViz 显示与规划使用同一份完整膨胀占用缓冲。
工作站和 Go2 Release 编译通过，两项固定半径与膨胀显示回归通过；Go2 已更新重启规划器。
RViz 左下角以 2 Hz 预览前置相机的单目深度，固定色标近亮远暗。
前相机画面按帧将地面候选点的世界坐标投回原始 RGB，并显示路点编号。
现有长程任务和单步模式仍可按原有启动方式使用。
Go2 的 Wi-Fi TCP 桥支持多工作站同时连接，启动时用逗号分隔的
`SCAN_BRIDGE_ALLOW_CLIENT` 指定允许接入的工作站地址。
Marker 的限流、发送队列和重连快照按话题、命名空间和 ID 分别维护，保留同一帧的
前后双圆柱；自膨胀标记的转发间隔为 0.1 秒，工作站发布缓存可容纳多个 Marker。
三项桥接回归通过，两端 TCP 桥已更新重启，工作站实测同时收到圆柱 ID 0 和 1。

工作站和 Go2 的 Foxy 编译已通过，工作站通过 40 项测试、模拟 ROS 审批和
SCAN 协议回放。Go2 经 `Go2-PC` USB 热点运行全链路。ProFocus 直接订阅相机桥的
JPEG，用相机时间戳和 TF 确定方位。RViz 俯视图累积最近 5 秒的融合点云，
按每帧 TF 配准到世界坐标，再以狗头朝上绘制 10 m 范围和出口编号。
使用真机传感器验证了编号候选、模型补看和 RViz 待批动作。实机运动由操作员逐步审批。

当前工作区接入了 RViz 文本任务、停靠轨迹、360° 环视、逐段回退和目标确认。
任务移动、转向、环视和逐段回退经操作员批准。SCAN 发布对应目标的规划和到达事件，Mission Manager
用连续静止里程计样本确认停稳后才记录。环视采集八张按角度排序的相机图，
整圈融合俯视图在内存中生成。

“停止任务”取消当前目标或结束 Sport 转向，停稳后结束任务。任务目标在 Go2
通过续约维持，断线后撤销，任务模式关闭规划失败时的自动后退。原地转向
在审批后先检查 SCAN 双圆柱的旋转扫掠范围，成功后再调用 Sport。
转向被拦截时，任务保留已有停靠记录并重新观察。当前无候选时，RViz 保持
等待重选。贴墙与环视共用狗头朝上的俯视图。VLM 标记通道中心线上的点，
程序将它转换为世界坐标和原地转向角。转向后下一轮可在图上看到上次选中的通道。
任务停靠轨迹和分支状态保留在进程内，启动新任务时重置。
通过 `SCAN_MISSION_ENABLE=0` 可以使用单步导航。

实施计划、接口和真机验收场景见 [MISSION_HARNESS_PLAN.md](MISSION_HARNESS_PLAN.md)。

工作站已完成隔离 ROS 图任务回退和本地 TCP 桥接验证。清理任务导航重复逻辑和
测试后，工作站和 Go2 的规划器测试均通过 33 项。Go2 通过工作站 `Go2-PC`
热点接收更新，已在本机完成 ROS Foxy Release 编译。真机运动验收仍需操作员
在 RViz 逐项批准运动。

## 单步导航基线

保留现有的局部导航闭环：Go2 前置相机是普通场景的路径落点来源，双 LiDAR
生成 10 m x 10 m、5 cm 分辨率的局部俯视图。相机贴近墙面或看不到地面时，
VLM 在俯视图上选通道中心线，程序按当前朝向计算原地转角。操作员批准后，
Go2 通过原生 Unitree Sport 接口原地转向；转完立即清除旧目标，重新抓取相机
和俯视图并回到正常选路。普通前进落点仍由 SCAN-Planner 负责碰撞检查和运动
执行。

单步模式使用当前相机图和局部俯视图，历史保留已审批的世界点和转角。

## 固定边界

1. SCAN-Planner 是碰撞检查、路径规划和运动执行的唯一安全层。
2. VLM 优先从相机选择地面点，不判断机器人是否能通过。
3. 相机贴近墙面、玻璃或找不到地面时，VLM 返回 `topdown`。第二次请求只
   看狗头朝上的俯视图，返回通道中心线上的点或 `blocked: 1`。俯视图上的点
   用于计算朝向，前进落点仍从相机选取。
4. 所有目标点都复用原有鱼眼去畸变、相机 TF、地面拟合和 LiDAR 射线落点代码。
5. 俯视图固定为机器人 IMU 附近的 10 m x 10 m 局部窗口，不使用全局地图替代。
6. 点云持续在 Go2 内存中滚动；只有 VLM 请求或重选时才生成一张新截图。
   VLM 接收保留车体附近回波及原始明暗的俯视图，图上叠加机器人朝向和历史轨迹。
7. 原地转向复用已验证的 Unitree Sport 直通接口，默认 `1.0 rad/s`、
   100 Hz；不发布 SCAN goal，也不使用 `/cmd_vel` 代替原生转向。
8. 历史不保存旧相机图和旧俯视图，只保存已审批落点的时间、世界坐标，以及
   已审批转向的时间与转角。

## 当前流程

1. `start_scan_stack.sh` 启动 LIO、双 LiDAR、SCAN、前置相机和 RViz。
2. `start_vlm_pixel_shadow.sh` 启动滚动点云视图与 VLM 落点节点。
3. 第一段只发送带归一化坐标网格的前置相机图。相机可见地面时返回
   `point: x y`；贴墙、玻璃或没有可见地面时返回 `topdown`。
4. 收到相机点时，程序复用原有反投影：
   `cv2.fisheye.undistortPoints`、相机到世界 TF、`ground_plane()` 地面求交、
   `lidar_target_for_ray()` 邻域 LiDAR 落点，以及 `distance-frame` 下的距离
   限制。
5. 相机选点反投影失败时也自动进入贴墙分支。该请求只发送以狗头朝上呈现的
   10 m x 10 m 俯视图，要求 VLM 标出连续通道的中心线：

   ```text
   point: x y
   ```

6. 程序按通道点与机身中心的偏移计算 `[-180, 180]` 内的有符号转角。
   RViz 显示旋转圆弧和通道点，操作员批准前狗保持停止。
7. 批准后异步调用 `tools/run_sport_turn.sh`。执行期间不发起新的 VLM
   请求，重复批准和重选会被拒绝；执行完成或失败都会解除锁定，旧目标清空，
   随即重新抓取相机图。
8. 转向后的相机图仍按正常流程选择地面前进点，由 SCAN-Planner 规划并执行。
9. 已批准前进世界点继续写入简短历史和轨迹叠加；已批准转角也写入文字历史，
   但不写入世界轨迹点。“清空记忆”同时清除两者。
10. “让 VLM 重选”会立即取消旧生成并重新截取相机与俯视图，旧结果不能覆盖
    新结果。若用户在流式早期坐标出现后批准，后台剩余生成也会失效，不能再次
    覆盖已批准动作。

## 当前已有

- 双 LiDAR 时间同步、外参转换和 IMU 中心坐标。
- 地面灰色、障碍绿色/青色、无回波黑色显示。
- 相机世界点会投影回俯视图，仅用于可视化、审批和轨迹记忆。
- 天花板过滤、自遮挡双圆柱、前进箭头和 10 m 范围裁剪。
- VLM 流式坐标快速显示和 RViz 审批面板。
- RViz 审批面板区分普通 SCAN 落点和原地转向，并显示转向执行结果。
- 已审批世界点历史与对应轨迹、转角历史可视化。
- USB Wi-Fi、热点模式和远程 VLM 启动链路。
- 相机选点、贴墙后俯视转角的独立提示词和实际请求图像记录。
- Unitree Sport 原生原地转向，支持 100–300 Hz 指令和完整 360° 连续角度。
- 调试脚本集中在 `debug/tools/`，按需截图和标定输出分别写入
  `debug/pointcloud_views/`、`debug/calibration/`，正式的启动和控制入口仍
  保留在 `tools/`。

## 已知限制

通用视觉语言模型没有针对本项目的俯视图染色、尺度和双圆柱表示进行训练。
实机近墙场景中，转角可能偏大或偏小，因此仍保留人工审批，不自动闭环。当前
版本只解决平地贴墙后的朝向修正，不平滑处理斜坡、台阶或崎岖地形；这些场景
应继续由几何层和后续局部 2.5D 高程图处理。

## 接口

| 名称 | 类型 | 用途 |
| --- | --- | --- |
| `/vlm_pixel_shadow/status` | `std_msgs/String` | 落点、审批和运动状态 |
| `/vlm_pixel_shadow` | `visualization_msgs/MarkerArray` | 世界坐标目标、轨迹和状态标记 |
| `/go2/front_camera/vlm_point_overlay` | `sensor_msgs/Image` | 相机落点叠加图 |
| `/move_base_simple/goal` | `geometry_msgs/PoseStamped` | 审批后发送给 SCAN 的地图目标 |
| `/go2/vlm_approval` | `std_msgs/String` | `approve`、`reselect`、`clear_memory` |

## 回归要求

```bash
source /opt/ros/foxy/setup.bash
/usr/bin/python3 -m py_compile \
  src/planner/plan_manage/scripts/vlm_common.py \
  src/planner/plan_manage/scripts/vlm_pixel_shadow.py
colcon build --packages-select plan_env path_searching bspline_opt traj_utils scan_planner --symlink-install
colcon test --packages-select plan_env --event-handlers console_direct+ --return-code-on-test-failure
/usr/bin/python3 -m pytest -q src/planner/plan_manage/test
/usr/bin/python3 -m pytest -q debug/tests/test_scan_wifi_bridge.py
```

真机启动与停止使用：

```bash
./tools/start_scan_stack.sh
./tools/start_vlm_pixel_shadow.sh
./tools/stop_scan_stack.sh
```

## 后续工作

- 在真实办公室贴墙场景中验证 VLM 转角方向、俯视图朝向和 Sport 实转结果；
  不做主动碰撞测试。
- 原地转向后验证旧目标清理、相机重抓和 SCAN 新目标的时序。
- 普通前进、后退和 SCAN 路径仍全部交给 SCAN-Planner，不由 VLM 接管路径
  规划和碰撞安全。
