# 当前施工：长程任务导航

更新日期：2026-12-24

当前可运行的自动导航入口是“Jev 快慢导航”。Jev 负责从程序生成的
`HIT/MID` 地面点中选点，程序负责反投影并把点交给 SCAN，VLM 负责管理子任务、
完成条件和慢思考。子任务状态组织参考 ProFocus 的观测、证据和短期记忆方式；
当前 Jev 运行链路不导入 ProFocus，也不运行它的导航图或模型流程。
标题含“历史”的章节记录旧单步 VLM 和已撤回实验。

## 虚拟环境迁移

先前的 `scan_virtual_dog` 在 C++ 服务内另写了一套路点规划和跟踪控制，
与真机 SCAN-Planner 不是同一实现，已从本地源码、构建脚本、systemd 单元和
A4000 部署中删除。虚拟环境不再生成自己的 A* 路径。

迁移版本直接运行本仓库的 `plan_env`、`path_searching`、`bspline_opt`、
`traj_utils`、`scan_planner_node` 和 `closed_loop_controller`。虚拟端只负责
GPU 点云、里程计、相机、TF、关节状态以及 `/cmd_vel` 运动学积分；路径、
碰撞检查、B 样条优化、控制器输出和 `/self_inflation` 均由真机 SCAN 源码产生。
迁移完成前不启用虚拟 SCAN 服务。

虚拟雷达链路按真机 `lio_bridge` 的最终输入契约发布：Mid-360 使用 Body/IMU
系缓存并应用 `0.5 m` 盲区与 `point_filter_num=3`，L1 使用 Base 系缓存和
真机标定外参，合并后在 Body 系过滤 `z <= 1.0 m`，以 5 Hz 发布
`/LIO/clouds_lidar`。当前明确采用 10 m 距离上限。真机扫描结构、现场抽样、
坐标系、缓存字段和缺失的逐点时间均记录在
`~/Astra/astra/sim/patterns/SCAN_METHOD.md`，不伪造缓存中不存在的扫描线时间
或反射强度。

### MP3D episode 接入

HSGM 的 MP3D GLB、R2R/RxR episode JSON 由 Astra 导入为一个共享的
`MP3DSCN1` 几何缓存、`MP3DTEX1` RGBA 贴图缓存和每 episode 一份 manifest。
GLB 是 Z-up，先按右手旋转 `(x,y,z)->(x,z,-y)` 转为 Habitat 坐标，再转为
ROS `+X` 向前、`+Y` 向左、`+Z` 向上的场景坐标。每个 episode 用起点向下
采样可见地面，把地面锚定在 `z=-0.4 m`，机器人 Base 在 `(0,0,0)`，起点
yaw 由原四元数旋转得到。

`gpu_cloud_server` 与 `virtual_stack.launch.py` 读取同一份 manifest：
host 服务用其中的 `world_from_scene` 和 `scene/textures` 缓存渲染点云；
`go2_kinematic_sim` 用其中的归一化起点和 yaw。Compose 以相同绝对路径只读
挂载 `/data/AnyaCoder/Astra-runtime`，避免容器和工作站路径漂移。

首个验收 episode 为 `zsNo4HB9uLZ` episode 1：208,075 三角形、47 材质、
47 贴图；A4000 GPU 实测全景、Go2 鱼眼、高视点均全画面命中，起点前向射线
与 Habitat-Sim 深度对齐。虚拟 SCAN 起点为 `(0,0,0), yaw=60°`，5 Hz
`/LIO/clouds_lidar` 约 4.6k 点，地面约 `z=-0.42 m`；原版规划器生成占用图、
膨胀图和 `self_inflation` 双圆柱。

### 仿真查看

同一个 `sim/run` 下只运行一套虚拟 SCAN，避免两个运动学节点交替写入位姿及 TF。
启动时使用进程文件锁，并兼容检测尚未加锁的旧实例。只切换桥接时保留原有规划器和运动学节点。

工作站桥接客户端、RViz 和候选点发布器使用独立 ROS 域。桥接程序
`tools/scan_wifi_bridge.py` 对 `/self_inflation` 取消按话题限频，按 ID 分开保存
前后圆柱的待发送消息和重连快照。客户端将原 200 ms 的圆柱显示寿命延至
900 ms，断流后仍会过期。规划和碰撞检测不依赖此显示寿命。
仿真启动生成的 episode 参数保存在 `sim/run/sim_episode_parameters.yaml`。
`default_real.rviz` 订阅 `/astra/candidates`，发布器通过
`ASTRA_STATE_URL=http://10.126.56.7:10002/state` 读取仿真数据。
A4000 仿真网页固定使用 `http://10.126.56.7:10002/`。未设置该变量时，
候选点发布器仍读取工作站本地 `127.0.0.1:10002` 的真机数据。
Foxy 在客户端断开后可能仍有排队的订阅回调。服务端遇到已释放句柄的
`InvalidHandle` 时恢复执行器循环，其他执行器错误继续向外传播。

### 虚拟机身接触检查

按前置相机和站立时弯曲的前腿、后膝拟合两端，腰部保留约 15.8 cm 宽，
覆盖 URDF 躯干碰撞盒。虚拟启动时给运动学节点加载同一份 MP3D 几何和变换，默认房间读取
`go2_room.obj`。虚拟规划、RViz 和运动学节点共用 `sim/config/virtual_runtime.yaml`
中的双圆柱水平参数，圆心相对基座向前 0.165 m、向后 0.235 m，半径 0.215 m。
积分前检查两个圆心扫过的范围，接近障碍时细分运动段，碰撞时保持位姿，
里程计速度归零。接触检测垂直范围为
基座以下 0.32 m 至以上 0.08 m，预留 8 cm 地面起伏。采用固定高度，
迈步时部分腿脚可能伸出。未模拟腿部关节碰撞和上下楼。规划膨胀与 RViz
标记保留 0.50 m 高度。真机 planner.yaml 参数保持原样。

静态检查后，场景文件头字段显式初始化，扫掠检查共用左右半段的递归逻辑。
回归覆盖站姿两端、窄腰、薄墙、转身和 44 cm 直走廊。

增量清理移除了未调用的旧膨胀函数、噪声生成器和只写不读的状态字段。
保留旧启动配置使用的 `grid_map.show_occ_time` 参数及 ROS 订阅句柄。
桥接仅为限频话题记录发送时间。Foxy 隔离构建后，`plan_env` 和
`scan_planner` 共 34 项测试、`sim/tests` 下 9 项 Python 测试及独立双柱
碰撞测试通过。涉及 C++ 类布局变化，部署时须一起重建依赖包。

## Go2 可选任务回执接口

Astra 使用独立的可选任务接口，不替换原有手动导航：

- `/planning/mission_goal` 接收 `PoseStamped`，仅在 `navi_mode=1`、已有里程计
  且规划器空闲时接受。
- `/planning/navigation_status` 回传 `goal_accepted`、`plan_rejected`、
  `goal_reached`、`plan_failed`、`goal_cancelled`，并携带目标编号。
- `/planning/navigation_command` 的 `cancel <goal_id>` 停止当前任务；
  `planning/cancel_execution` 只让闭环控制器停止当前轨迹。
- Astra 任务不做猜测式后退恢复；局部规划连续失败达到
  `fsm.max_replan_fail_count` 后立即停止并回传 `plan_failed`，交由 Astra
  重新观察或转向。
- Astra 任务同时监控实际运动序列：在最近 12 秒内，若路径长度、净推进、
  包围半径和转向/绕行量满足无进展循环条件并持续 2 秒，立即停止并回传
  `plan_failed`。获得 0.10 米真实目标进展会清除该计数。
- `/move_base_simple/goal` 及其手动规划、恢复和控制器逻辑保持原样。手动目标
  可接管正在执行的 Astra 任务，但不会发布任务回执。

## Go2 常驻共享服务

Go2 的 `go2-l1`、`go2-livox`、`go2-fastlio`、`go2-lio-bridge`、`go2-scan`、
`go2-sport-bridge`、`go2-wifi-bridge` 由 `systemd --user` 托管并随开机启动，
配置存放在 `systemd/user/`。ROS 话题天然是单生产者、多订阅者；
`scan_wifi_bridge.py --server` 支持多个并发客户端，每个客户端有独立队列和
主题过滤，并直接透传 Go2 原生时间戳。`insta360-camera-net` 作为单一相机
发送端常驻，A4000 的 HTTP 服务负责多消费者读取。

`start_scan_stack.sh` 和 Astra `tools/start-astra` 都只幂等启动缺失的
systemd 单元，不再上传桥脚本或通过 SSH 重复拉起节点。`stop_scan_stack.sh`
默认只停工作站侧组件；只有显式 `--stop-go2` 才会停 Go2 常驻服务。

## FAST-LIO2 + SC-PGO 回环定位

定位链路调整为：

```text
Livox -> FAST-LIO2 -> lio_sc_pgo -> lio_bridge -> SCAN-Planner
```

`lio_sc_pgo` 在 FAST-LIO2 后增加关键帧、Scan Context 候选检索、PCL
point-to-point ICP 几何验证和 GTSAM 固定滞后位姿图优化。
`tools/install_gtsam_foxy.sh` 安装 GTSAM 4.2.0 及其 unstable 库。
FAST-LIO2 仍负责高频局部里程计；SC-PGO 只修正重访造成的累计漂移，
不负责挽救已经发散的局部匹配。

节点输出：

- `/LIO/pgo/odom`：按 FAST-LIO2 帧率输出修正后的连续位姿；
- `/LIO/pgo/health`：输入新鲜度；
- `/LIO/pgo/pose_reset_epoch`：回环修正跳变纪元；
- `/LIO/pgo/status`：关键帧、回环和重置状态；
- `/LIO/pgo/loop_markers`：已接受回环边的 RViz 可视化。

`lio_bridge` 以 `/LIO/pgo/odom` 和 `/cloud_registered_body` 为输入，保留
原有 L1 融合、坐标系转换和速度估计。bridge 增加输入健康组合与看门狗，
只在位姿有限、幅值合理、输入新鲜且没有未声明跳变时发布
`/LIO/odom_vehicle`、`/LIO/odom_imu` 和 `/LIO/clouds_lidar`。SC-PGO 回环
修正先发布重置纪元；bridge 清空速度估计后再接受新坐标系的位姿。

SCAN 增加两条安全约束：

- `/LIO/health=false` 时立即取消当前目标、拒绝新目标，并停止用旧位姿规划；
- `/LIO/pose_reset_epoch` 变化时先取消执行，等新位姿下连续 0.4 秒位移不超过
  4 cm 后，再清空局部占据栅格、轨迹和旧目标，等待重新观察。

FAST-LIO2 增加 `fast_lio_health_gate.patch`：迭代更新没有任何有效点时返回
失败，跳过里程计、TF、当前帧点云和 `map_incremental()`，并发布
`/fastlio/valid=false`。这切断“无有效点 -> IMU 继续递推 -> 错误点继续进地图”
的正反馈。

`lio_sc_pgo` 使用 Scan Context 的 ring-key KD-tree 候选和 sector-key 角度
候选；只有 PCL ICP 收敛且 fitness 不超过阈值时才提交回环。回环因子使用
Cauchy robust noise，位姿图由 GTSAM `IncrementalFixedLagSmoother` 求解。
候选搜索与 ICP 在独立工作线程执行，GTSAM 状态更新与连续里程计输出由状态
互斥锁串行保护。历史窗口受 `max_keyframes` 限制，旧的原始点云、描述子和
GTSAM 变量同步退出窗口。

已用公开的 hdl_graph_slam `hdl_501_filtered.bag` 与 KISS-ICP 输出回放验证：
473 帧输入、55 个关键帧，产生 11 条通过回环并拒绝位姿图冲突候选，473 帧
修正里程计全部转发。该 bag 不包含真值轨迹，只能验证数据流和回环筛选，
不能计算 ATE/RPE。Go2 真机部署与带真值的长期跑图验收在完成同步后执行。

## Go2 校园网自动认证

Go2 的 `wlan1` 使用 NetworkManager 连接 `web.wlan.bjtu`，开机自动关联并在
拿到 IPv4 后添加校园网认证所需路由。`bjtu-campus-portal.timer` 每分钟检查
联网状态，仅在本机离线时由 `bjtu-campus-portal.service` 调用
`tools/bjtu-campus-portal.sh` 重新认证；在线时直接退出。账号和密码保存在 Go2
本机的 `~/.config/bjtu-campus-portal.conf`（权限 `600`），不进入仓库或日志。
工作站启动 SCAN 或 Astra 时会通过 SSH 检查 Go2 `wlan1` 是否已连接并认证校园网：
已获取地址但未认证时触发一次 `bjtu-campus-portal.service`；SCAN 仍不可用时只告警，
继续使用 Go2 热点链路，Astra 则停止启动并提示先完成校园网认证。

## 本轮代码整理与控制接口

Jev 的文字记忆、相机快照与绘制、LiDAR 几何、请求去重、Sport 转向进程分别位于
`JevNavigation/memory.py`、`camera.py`、`geometry.py`、`control.py`、`motion.py`。
`node.py` 负责 ROS 接入和流程调度，`planner.py` 负责候选、统一提示词和模型请求。
共用相机工具位于 `src/planner/plan_manage/scripts/vlm_camera.py`；Jev 直接使用
该模块。RViz 的手动 Jev 请求与图像接入位于 `vlm_approval_panel_jev.cpp`。

手动与自动动作统一由 Jev 控制器执行。RViz 向 `/mission/control` 发送
`execute_manual_action`，携带 `request_id`、`task_epoch`、`frame_stamp_ns` 和
`action_id`（`HIT`、`MID`、`TURN_LEFT`、`TURN_RIGHT`）。节点从判断画面对应的
候选快照读取坐标；快照保留 32 帧的候选元数据，有效期 10 秒。画面与候选使用
同一时间戳，快照缓存只保存候选元数据，最新叠加画面另行保存。

控制请求按 `request_id` 在当前进程最近 1024 条请求内复用处理结果，旧任务代际
的请求直接返回错误；执行请求必须携带请求编号。状态中的 `control_result`
返回请求编号、是否接受及原因。SCAN 回执同时匹配目标编号和执行动作编号，
每个动作只结束一次。动作历史显示时间戳，内部按动作编号原位更新；同秒动作
分别保存。清空记忆与新子任务通过上下文版本使旧模型结果失效。

相机回调只保存最新压缩消息，后台最多每秒解码、绘制两帧；自动快决策复用
同一叠加快照。重复相机消息保持原接收时间，断流期间旧帧保持过期状态。
动作完成后等待新相机帧和新候选，再由程序更新对应动作历史。
Jev 和 VLM 默认关闭；设置 `SCAN_VLM_ENABLE=1` 时才启动 VLM 落点节点。
旧入口按需启动 raw 解码。设置 `SCAN_JEV_ENABLE=1` 或
`SCAN_JEV_NAVIGATION=1` 时启动 Jev 快慢导航，此时链路直接消费压缩图。

本轮 39 项 Python 离线回归通过（含 11 项 Jev 控制与记忆回归），本机
`scan_planner` Release 编译及 C++ `test_motion_limits` 通过。
真机服务保持停止，运动验收沿用操作员审批流程。

## 共享多客户端接入

Go2 TCP 桥固定按多客户端服务使用，同一 9000 端口接受多个工作站，不再按
工作站 IP 限制接入。旧 `SCAN_BRIDGE_ALLOW_CLIENT` 与 `--allow-client`
已删除。启动脚本复用已有 systemd 桥，
本机恢复使用 `tools/restart_rviz.sh`，保留其他客户端及狗上的雷达、定位、规划。
桥同时转发电池状态、GNSS 和 Astra 任务回执，并透传 Go2 原生时间戳。

本机经 USB Wi-Fi 连接 Go2（192.168.76.1），内置 Wi-Fi 保留服务器连接；
本机点云桥、相机转发与 RViz 已重新启动，Jev、VLM 和任务服务保持运行。
本机 .102 与同事 .239 已同时接入。额外两个客户端同时收到实时点云，关闭
其中一个后，另一个继续收到新帧。四项桥接回归与 Shell 检查通过；工作站
8 秒收到 29 帧点云、35 帧 1280×720 相机原图和 12 帧候选叠加图。

## 前视直行辅助线

狗贴左墙直行时，前视叠加使用校正图灭点 `(652.42, 329.50)`、
左边界下端点 `(502.17, 718)` 和镜像右边界下端点 `(802.67, 718)`。
三条线从灭点延伸到底边，左右边界关于灭点竖轴对称，中心线为该竖轴。
节点使用相机内参、畸变参数和 `balance=0.3` 把线段投回原始鱼眼，
持续发布到 `/go2/front_camera/vlm_point_overlay`。

RViz 中只叠加两条红色边界和一条黄色中心线。黄色中心线和红色边界只提供
前向方向参考，`HIT/MID` 不在这三条线上按画面比例插值取样。碰撞判断交给
SCAN。辅助线直接发布到前视画面，并随 `HIT/MID` 图钉显示。
80 cm 是地砖宽度，不作为路径宽度。

## Jev 快慢导航实施

控制器作为总调度，VLM 负责慢思考，Jev 负责快决策，SCAN 负责路径规划和
运动执行。任务开始时，控制器把原任务、当前前视画面和当前进度交给
VLM，VLM 返回当前子任务及完成条件，例如“走出办公室，进入门外走廊后完成”。
随后 Jev 驱动动作循环，每次需要重新理解场景时由 Jev 向控制器提出 VLM
请求。

地面候选为两个。程序从狗的当前位姿沿狗头朝向发出前向射线，与
`/LIO/clouds_lidar` 最近 5 秒的原始三维障碍点云历史寻找真实障碍表面。射线高度取
当前相机光心的世界 z。程序按
`double_cylinder_radius=0.18 m`、`double_cylinder_offset=0.18 m` 的双圆柱
碰撞体计算前进扫掠净空：用三维障碍点到当前高度水平射线的距离判断双圆柱是否
接触，对圆柱内的真实表面求最早接触距离，得到
HIT 距离。狗体到达该点时前圆柱边缘恰好接触真实障碍表面，当前脚印已经接触
障碍时 HIT 取当前位置。启动后先积累 1 秒 LiDAR 历史再发布候选，避免单帧稀疏
点云把 HIT 错放到最大距离。相机高度射线不会扫到地面，不使用障碍高度阈值或
最小前进距离。SCAN 仍使用
`/grid_map/occupancy_inflate` 做安全规划和前进路径检查；原地转向的双圆柱扫掠
直接查询原始占用层，膨胀层只用于 SCAN 路径规划，不会把膨胀体误判为实体碰撞。
Jev 选向只使用原始
障碍表面，避免椅子等物体的膨胀体把可用前向路径压到狗脚边。最大前向距离内
没有障碍时，`HIT` 取最大距离处的边界点。`MID` 是狗当前三维位姿与原始
`HIT` 净空点的中点。`HIT` 和 `MID` 的 x、y 保持前向射线几何结果，随后
分别用 LiDAR 历史拟合出的地面平面计算各自 x、y 下的 z。导航目标和 RViz 图钉都
直接使用这两个地面高度，不把障碍交点的高度带进最终导航点。

黄色中心线、红色边界和灭点标定只作方向参考。`HIT` 固定使用 Marker 槽 0，
`MID` 固定使用槽 1。程序在后台按最新位姿和障碍点云持续更新两个世界点与
RViz 图钉。前视相机以 2 Hz 重绘当前候选，HIT/MID 的净空计算与图钉发布在
独立线程完成，不阻塞相机回调。狗连续静止 0.5 秒后才进入快决策。
辅助线以这两个点的当前
像素投影为锚点对齐狗的真实前向射线，中心线穿过共线的 `HIT/MID`。目标离开
相机视野时只把屏幕像素置空，RViz 中的世界图钉继续显示。

Jev 保存自己的 `user/assistant` 交织文字上下文。每轮 user 消息包含原任务、
当前子任务、完成条件、记忆和候选列表，候选使用自然语言描述编号、动作和距离，
例如“HIT 到达前方障碍交点，2.8 米；MID 走一半，1.4 米；左转 15 度；
右转 15 度”。HIT/MID 只有当前帧投影成功且标签可见时才进入候选，两个转向
动作每轮都进入候选。当前带辅助线和可见地面点图标的 JPEG 只随本轮 user 消息
发送，历史只保存动作选择和结果文字。Jev 返回选中的候选编号、一句理由和
`request_vlm` 标志，动作由程序候选表确定。
Jev 选中后，
选中 HIT/MID 时，控制器把对应地面点发布到 `/planning/mission_goal`，SCAN
规划并执行，同一目标点发布到 RViz；选中转向时，控制器直接调用
`tools/run_sport_turn.sh`，通过 Unitree Sport 原生接口按当前朝向左转或右转
15°。前进目标通过 `/planning/navigation_status` 回传完成、拒绝或失败；转向以
Sport 进程的退出结果记录动作完成或失败。

Jev 返回 `request_vlm=true` 时，控制器在后台启动一次 VLM 请求，同时继续
执行本轮选中的动作。控制器保持一个 VLM 在途请求，VLM 返回后从下一轮 Jev
决策开始使用。VLM 返回相同子任务时沿用当前计划，返回新子任务时替换计划并
开启新的子任务记忆。整个快循环由动作结果持续推进，慢思考作为异步更新通道
接入。VLM 不由固定时间定时调用，调用时机由 Jev 根据当前画面和子任务进展
决定；同一时刻最多保留一个 VLM 请求和一个执行目标。

Jev 的局部上下文由任务与子任务、完成条件、最近 6 条动作及场景结论、操作员短时
记忆、当前相机画面和当前可执行候选组成。进入新子任务时清空近期动作和
Jev 对话，保留任务级状态；操作员短时记忆持续到手动修改或新任务开始。
RViz 显示近期局部动作并提供可编辑短时记忆文本框，例如“左侧贴墙，保持右转后
的方向”。清空局部记忆按钮清除近期动作、Jev 对话和短时记忆文本框，保留原
任务、当前子任务、完成条件和 VLM 子任务状态。贴墙时 Jev 保持已选转向，
当前画面出现可前进空间或该侧受阻后才允许反向选择。

每个已执行动作以 `[历史 HH:MM:SS] 动作` 追加到局部记忆，动作文本只记录
`左转 15 度`、`右转 15 度` 或 `前行 2.35 米`。动作完成后，程序直接检查当前帧
是否生成可见 `MID/HIT` 地面点，Jev 不负责这个判断。没有可见 `MID/HIT` 时，
前进候选为空，不产生前进动作，并把该历史项更新为
`[历史 HH:MM:SS] 左/右转 15 度，仍有障碍，需要继续转弯避开`；存在可见
`MID/HIT` 时更新为
`[历史 HH:MM:SS] 左/右转 15 度，面前有可行区域，推荐前行，不推荐继续转弯`。
同一动作重复检查时原位更新该历史项，下一次 Jev 请求读取最新结论。

每个任务带独立代际编号；启动新任务后，旧任务在途的 Jev、VLM、SCAN 或
SCAN 结果不能写入新任务的记忆或触发动作。目标成功、失败或取消都会结束当前
执行状态并重新进入观察，下一轮从最新相机帧重新生成 `HIT/MID`，避免快慢流程
互相等待或同一目标反复占用执行通道。

### 子任务状态管理

子任务管理借鉴 ProFocus 在每次停靠后重新整理当前观测、历史轨迹和视觉证据的
方式，不引用 ProFocus 的代码。程序保存原任务、当前子任务、完成条件、当前
子任务记忆、已完成子任务摘要、最近实测路线、当前动作和最近一次执行结果。
VLM 使用这些状态和当前画面返回 `continue`、`advance` 或 `complete`。

VLM 不选择 `HIT/MID`。程序根据前向射线、原始障碍点云、双圆柱净空和地面
平面生成两个真实世界点，Jev 从标注了这两个点的当前相机画面中选择一个。
程序把 Jev 选中的点发布到 RViz 并交给 SCAN。实时俯视图方向信息只用于 VLM
判断子任务进展，不代替 Jev 的画面选点。

任务启动、候选集合稳定变化、实际经过新方向、SCAN 动作失败，或者 Jev
设置 `request_vlm` 时，控制器组装一次慢思考请求。请求内容包括原任务、
任务级轨迹摘要、当前子任务、完成条件、追加式子任务记忆、最近实际位姿、
当前前视图和程序候选状态。图片只附着在当前 user 消息，长期上下文只保存
`user/assistant` 文本和里程计实测路点。

任务路线由里程计实测位姿组成，狗每移动 0.3 米记录一次世界坐标、朝向和任务
内经过时间。慢思考上下文携带最近路点、当前位姿、正在执行的 `HIT/MID` 动作
以及本次请求原因，最多保留 500 个实测路点用于任务回顾。候选集合变化、通过
新候选、Jev 请求更新、SCAN 失败和任务启动都会触发慢思考；同时最多保留一个
在途请求，后续请求合并成待处理原因，避免固定周期调用和重复请求。

短期记忆按子任务只追加自然语言记录。每完成一个实际动作，控制器在末尾追加
一条结果；每次 VLM 返回子任务判断时，继续追加完成判断、下一子任务和依据。
例如：

```text
子任务开始：走出办公室。
左转 15 度，结果成功，当前朝向门口。
前进 2.4 米，结果成功，门框位于中心线右侧。
VLM 判断：已经进入门外走廊，子任务完成；下一个子任务是沿走廊找到电梯。
```

每轮 Jev 都读取当前子任务的完整记录，形成连续动作历史。VLM 返回相同子任务
时继续追加；子任务完成或更换时，控制器把旧记录并入任务级轨迹摘要，并为
新子任务建立新的追加式记录。VLM 和 Jev 的文字对话历史随子任务更新清空，
上一子任务的结论留在任务级摘要中。
RViz 显示三条辅助线、`HIT/MID` 两个地面图钉、当前选中目标和实际执行结果，
方便检查候选点、地面高度与 SCAN 目标是否一致。

RViz 流程面板固定显示当前子任务、完成条件、Jev 快决策、VLM 慢思考状态和
SCAN 执行结果。VLM 与 Jev 各自保存按 `user/assistant` 交织的文字上下文。
每次请求只把当前前置相机帧挂到本轮 user 消息，历史消息不保存图片。面板显示
system prompt、完整文字对话、当前图片名称和请求时间。快决策、慢思考返回、
SCAN 结果和分阶段错误写入独立事件记录；上下文面板用于检查本次输入，事件
记录用于检查随时间变化的输出。面板通过“自动导航”和“手动 Jev”两个页签
切换自动任务的流程观察与人工场景判断。

手动 Jev 读取 `/go2/front_camera/vlm_point_overlay` 的最新帧。前视叠加画面以
受限的 2 Hz 重绘；每次重绘都用同一相机帧重新投影地面点，并在同一工作线程发布
`/go2/front_camera/visible_candidates`，两份数据的帧时间戳一致。地面点候选只
包含该帧投影成功、画面中确实出现标签的 `HIT/MID` 地面点，画面外的点不会进入
Jev 选项。`HIT/MID` 按最新位姿和点云持续更新。自动 Jev 的可执行决策只在地面
连续静止 0.5 秒后产生，SCAN 移动期间不会重复下发目标。候选区逐行显示当前
可见的地面点和“左转 15 度”“右转 15 度”两个动作；地面点只有一个时仍有这三个
选项。Visual Jev 的 state 先解释黄色中心线、左右
红色边界、`HIT` 和 `MID`，再让模型在画面中当前可见的地面点或转向动作里
选择。红线之间是前向净空通道；障碍进入或接触通道时，障碍偏左就右转、偏右就
左转，居中的障碍选能露出更宽净空地面的方向。转向用于优先消除通道内的障碍；
`HIT/MID` 与转向共同参与判断，地面点和到达路径清晰且更有利于推进子任务时仍可
选择。转弯后没有新的视觉证据就不反向转回。自动 Jev 和手动 Jev 使用同一判定顺序。
“判断当前前置相机画面”和“执行动作”并排显示，执行按钮在判断返回前
禁用。点击执行后，RViz 把动作编号与判断帧时间戳交给 Jev 控制器。
控制器将 `HIT/MID` 对应的世界坐标发布到 `/planning/mission_goal`，左转或右转
15° 调用 `tools/run_sport_turn.sh`，使用 Unitree Sport 原生接口执行。
手动地面目标只发送一次，目标接收后持续执行，直到收到
`goal_reached`、`plan_failed`、`plan_rejected` 或 `goal_cancelled`。自动和手动
目标都不使用租约或周期续约。

每次任务启动递增任务代际编号。`/mission/status` 和每条流事件都携带该编号，
面板只接收当前代际的事件，新代际建立时清空旧事件记录。旧任务迟到的 Jev、
VLM、SCAN 结果会被节点丢弃，因此不会写入新任务记忆或显示成新任务输出。
慢思考只发送带三条辅助线和 `HIT/MID` 图钉的当前前视叠加图。该图片与面板
显示的当前 user 消息来自同一次请求快照，不进入后续文字上下文。

## Visual Jev 4B INT4 机载部署与加速

Jev 默认关闭；设置 `SCAN_JEV_ENABLE=1`（或兼容的 `SCAN_JEV_NAVIGATION=1`）
后，工作站启动 SCAN 服务时会在前置相机启用的情况下自动启动 A4000 上的
TensorRT W4A16 整图服务。RViz 右侧复用审批面板，移除俯视图区域，增加
问题编辑和当前可见候选；从 `/go2/front_camera/vlm_point_overlay` 取当前
叠加 JPEG 并发送给 A4000，显示 Jev 判断与概率。左侧已有 Front Camera
显示保留，右侧不再显示相机画面。
判断完成后由“执行动作”按钮下发所选地面点或 15° 转向。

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

## 独立 ProFocus 源码与接口缺口

`SCAN_PROFOCUS=1 ./tools/start_scan_stack.sh --restart` 从工作站启动
独立 [ProFocus](ProFocus/README.md) 任务与 RViz 审批面板。节点本身包含停靠点
八方向全景、语义地图、RGB 与单目深度候选、SCAN 路径执行和 BD-MCTS 选路代码。
以下段落记录这条独立链路的设计、旧 Mission Manager 和历史验收结果，不是 Jev
当前实际执行的流程；依赖 SCAN 邻居查询的步骤在当前版本不能执行。

独立节点向 `/planning/candidates` 发送 `reachable_neighbors`，等待 SCAN 返回
试规划结果和探索前沿。提交 `504c876` 已删除该查询接口，所以当前节点会在这里
等待十秒后以“等待 SCAN 邻居查询超时”中止。缺口的范围是候选可达性、路径长度、
返程边和前沿补候选；全景、VLM 逐视角候选、深度和分割代码仍在仓库中。

SCAN 独立任务使用基于占用地图的路径规划和位移回执。每个停靠点通过 Unitree Sport 连续执行八次
45° 原地左转，每次停稳后取一帧。ProFocus 并行检测八个方向的图像，建立语义地图。
区域查询使用已采集的视图。编排模型判断证据充分后，BD-MCTS 为候选路点排序，
决策模型结合语义地图、查询和轨迹选择下一路点或终点。
检测使用原始视图，补看感知使用问题与对应裁剪。物体与新候选点的方位统一以
同一停靠点的朝向为零。决策通过短名单的路点编号读取沿途文本记忆。
短名单保留尚未到访的路点，包括语义评分为零的路点。短名单为空时，决策可回报探索穷尽。
Go2 按需运行 Depth Anything V2 Indoor Small，工作站用 SAM2.1 Tiny 生成物体掩膜，
掩膜内的单目深度中位数用于比较远近。VLM 逐视角根据对齐的 RGB 和深度图提出地面候选，
复用 VLM Shadow 的地面拟合、相机射线求交和 LiDAR 射线深度精修转为世界坐标。
原设计在 SCAN 试规划后才把视觉候选接入导航图；没有可达的未访问视觉候选时，
从已知空闲栅格和未观测栅格的交界补充候选。原设计让 BD-MCTS 的最短路使用
SCAN 返回的路径长度，执行路线与排序使用同一条最短路。这条查询链当前缺失。
停靠轨迹保存实测位置，区域查询可以比较候选方向。路点匹配同时参考原目标与
实测停靠位置。原设计由 SCAN 按返程方向试规划后登记返程边，并逐前沿查找可达
观察点；这两项同样依赖当前缺失的邻居查询。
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
Go2 的 Wi-Fi TCP 桥默认支持多工作站同时连接，共用 9000 端口，
不需要配置工作站地址，旧 IP 限制参数不再生效。
Marker 的限流、发送队列和重连快照按话题、命名空间和 ID 分别维护，保留同一帧的
前后双圆柱；自膨胀标记的转发间隔为 0.1 秒，工作站发布缓存可容纳多个 Marker。
三项桥接回归通过，两端 TCP 桥已更新重启，工作站实测同时收到圆柱 ID 0 和 1。

此前工作站和 Go2 的 Foxy 编译、40 项测试、模拟 ROS 审批和旧 SCAN 协议回放
均已通过。旧版 ProFocus 经 `Go2-PC` USB 热点运行过全链路。ProFocus 直接订阅
相机桥的 JPEG，用相机时间戳和 TF 确定方位。RViz 俯视图累积最近 5 秒的融合点云，
按每帧 TF 配准到世界坐标，再以狗头朝上绘制 10 m 范围和出口编号。
使用真机传感器验证了编号候选、模型补看和 RViz 待批动作。实机运动由操作员逐步审批。

旧 Mission Manager 版本接入了 RViz 文本任务、停靠轨迹、360° 环视、逐段回退
和目标确认。任务移动、转向、环视和逐段回退经操作员批准。SCAN 发布对应目标的
规划和到达事件，Mission Manager 用连续静止里程计样本确认停稳后才记录。环视
采集八张按角度排序的相机图，整圈融合俯视图在内存中生成。

“停止任务”取消当前目标或结束 Sport 转向，停稳后结束任务。旧版本曾在 Go2
通过周期续约在断线后撤销目标；当前已移除 SCAN、Mission Manager 和 ProFocus
三层租约，目标只通过显式停止或取消结束。任务模式关闭规划失败时的自动后退。
原地转向在审批后先检查 SCAN 双圆柱的旋转扫掠范围，成功后再调用 Sport。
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

## 历史单步导航基线

以下内容记录旧单步 VLM 导航和审批链路，仅用于追溯历史实现；当前自动导航入口
是 Jev 快慢导航，执行目标是程序计算的 `HIT/MID`。

该阶段保留局部导航闭环：Go2 前置相机是普通场景的路径落点来源，双 LiDAR
生成 10 m x 10 m、5 cm 分辨率的局部俯视图。相机贴近墙面或看不到地面时，
VLM 在俯视图上选通道中心线，程序按当前朝向计算原地转角。操作员批准后，
Go2 通过原生 Unitree Sport 接口原地转向；转完立即清除旧目标，重新抓取相机
和俯视图并回到正常选路。普通前进落点仍由 SCAN-Planner 负责碰撞检查和运动
执行。

单步模式使用当前相机图和局部俯视图，历史保留已审批的世界点和转角。

## 历史单步固定边界

1. SCAN-Planner 是碰撞检查、路径规划和运动执行的唯一安全层。
2. VLM 优先从相机选择地面点，不判断机器人是否能通过。
3. 相机贴近墙面、玻璃或找不到地面时，VLM 返回 `topdown`。第二次请求只
   看狗头朝上的俯视图，返回通道中心线上的点或 `blocked: 1`。俯视图上的点
   用于计算朝向，前进落点仍从相机选取。
4. 所有目标点都复用原有鱼眼去畸变、相机 TF、地面拟合和 LiDAR 射线落点代码。
5. 俯视图固定为机器人 IMU 附近的 10 m x 10 m 局部窗口，不使用全局地图替代。
6. 点云历史保存在工作站本地内存；只有 VLM 请求或重选时才生成一张新截图，
   Go2 不再运行常驻 rolling topdown 订阅进程。
   VLM 接收保留车体附近回波及原始明暗的俯视图，图上叠加机器人朝向和历史轨迹。
7. 原地转向复用已验证的 Unitree Sport 直通接口，默认 `1.0 rad/s`、
   100 Hz；不发布 SCAN goal，也不使用 `/cmd_vel` 代替原生转向。
8. 历史不保存旧相机图和旧俯视图，只保存已审批落点的时间、世界坐标，以及
   已审批转向的时间与转角。

## 历史单步流程

1. `start_scan_stack.sh` 启动 LIO、双 LiDAR、SCAN、前置相机和 RViz。
2. `start_vlm_pixel_shadow.sh` 启动 VLM 落点节点，俯视图按需在工作站本地渲染。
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

## 历史单步已有能力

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

## 历史单步已知限制

通用视觉语言模型没有针对本项目的俯视图染色、尺度和双圆柱表示进行训练。
实机近墙场景中，转角可能偏大或偏小，因此仍保留人工审批，不自动闭环。当前
版本只解决平地贴墙后的朝向修正，不平滑处理斜坡、台阶或崎岖地形；这些场景
应继续由几何层和后续局部 2.5D 高程图处理。

## 历史单步接口

| 名称 | 类型 | 用途 |
| --- | --- | --- |
| `/vlm_pixel_shadow/status` | `std_msgs/String` | 落点、审批和运动状态 |
| `/vlm_pixel_shadow` | `visualization_msgs/MarkerArray` | 世界坐标目标、轨迹和状态标记 |
| `/go2/front_camera/vlm_point_overlay` | `sensor_msgs/Image` | 相机落点叠加图 |
| `/move_base_simple/goal` | `geometry_msgs/PoseStamped` | 审批后发送给 SCAN 的地图目标 |
| `/go2/vlm_approval` | `std_msgs/String` | `approve`、`reselect`、`clear_memory` |

## 历史单步回归要求

```bash
source /opt/ros/foxy/setup.bash
/usr/bin/python3 -m py_compile \
  src/planner/plan_manage/scripts/vlm_common.py \
  src/planner/plan_manage/scripts/vlm_pixel_shadow.py
colcon build --packages-select plan_env path_searching bspline_opt traj_utils scan_planner --symlink-install
colcon test --packages-select plan_env --event-handlers console_direct+ --return-code-on-test-failure
/usr/bin/python3 -m pytest -q src/planner/plan_manage/test
/usr/bin/python3 -m pytest -q sim/tests
```

真机启动与停止使用：

```bash
./tools/start_scan_stack.sh
./tools/start_vlm_pixel_shadow.sh
./tools/stop_scan_stack.sh
```

Go2 核心服务默认保持常驻；确需完整停机时使用
`./tools/stop_scan_stack.sh --stop-go2`。

## 后续工作

- 在真实办公室贴墙场景中验证 VLM 转角方向、俯视图朝向和 Sport 实转结果；
  不做主动碰撞测试。
- 原地转向后验证旧目标清理、相机重抓和 SCAN 新目标的时序。
- 普通前进、后退和 SCAN 路径仍全部交给 SCAN-Planner，不由 VLM 接管路径
  规划和碰撞安全。
