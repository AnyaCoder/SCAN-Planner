# 实时 LiDAR 局部通道中心线流程

## 输入与输出

面向平地室内走廊、园区通道和有几何边界的道路，从 SCAN 已有双 LiDAR
占用地图连续提取通道中心线。中心线是局部几何参考，目标可达性、轨迹优化、
动态碰撞检查和运动执行继续由 SCAN 现有导航闭环处理。

直接读取 `grid_map.resolution` 和当前滑动地图的原点、范围，沿用：

| 配置 | 当前值 |
| --- | --- |
| 水平窗口 | 10 m × 10 m |
| 垂直地图范围 | 5 m |
| 栅格分辨率 | 0.05 m |
| 二维栅格数量 | 200 × 200 |
| 单圆柱半径 | 0.18 m |
| 前后圆柱中心偏移 | ±0.18 m |

世界坐标、栅格索引和滑动地图共用原有定义。既有相机、VLM 和 ProFocus
俯视图的渲染配置继续使用各自原有参数。

## 正式处理链

```mermaid
flowchart TD
  A[双 LiDAR 点云与里程计] --> B[SCAN 现有射线更新与滑动占用地图]
  B --> C[投影机体高度附近的观测列]
  C --> D[已观测空闲 / 障碍 / 未知]
  D --> E[欧氏距离场与机器人连通域]
  E --> F[按距离保拓扑细化并删除短分支]
  F --> G[骨架图搜索和候选中心线]
  G --> H[平滑与双圆柱逐段校验]
  H --> I[方向与历史连续性排序]
  I --> J[ROS Path / 分支 MarkerArray / 状态]
  J --> K[Wi-Fi 桥与 RViz 实时显示]
```

1. **更新现有地图。** 复用已配准双雷达点云、传感器位姿、射线清空、障碍膨胀、
   障碍衰减及地图滑动。有效扫描同时将射线起点记为空闲，补足原射线遍历不包含
   传感器终点体素所留下的未知格。
2. **投影二维观测。** 在当前机体高度上下各半个 `grid_map.body_height`
   的范围逐列查询原始占用。任一层存在障碍时该列为障碍；没有障碍、至少一层
   被观测时为已观测空闲；完全未观测时为未知。障碍优先于空闲。
3. **计算净空。** 将障碍、未知以及窗口外部统一作为不可用边界，计算欧氏距离场。
   距离阈值使用现有圆柱半径加半个栅格对角线，补偿离散化。
   原始障碍距离与现有膨胀碰撞查询分别使用，圆柱半径没有叠加两次。
4. **连接机器人。** 只从机器人当前栅格搜索连通的空闲区域。对角移动同时检查
   两个相邻正交栅格，避免从障碍角缝穿过。机器人未处于可用观测区域时返回空结果。
5. **提取骨架。** 按距离从小到大删除保持八邻域连通的非端点像素，保留中轴；
   删除与连接处净空相比过短的末端分支，再在图上搜索各端点。闭环没有端点时
   保留到最远骨架点的路径。每个候选都包含机器人到骨架的连接段。
6. **平滑和验证。** 对候选做三次局部加权平滑，平滑后重新校验。以 0.30 m
   前视距离估计朝向，避免单个 5 cm 栅格引起 45° 朝向跳变。
   按不大于半格的间距采样平移段、按不大于 0.1 rad 的间距采样朝向变化。
   每个姿态检查前后圆柱中心处的观测净空，并调用原有
   `GridMap::getInflateOccupancy(position, yaw)`。遇到不通过的段时截断，
   保留已校验前缀；平滑前后的候选中保留较长的有效结果。
7. **排序。** 综合有效长度、最小边界距离、相对当前朝向的转角和相对上一帧的
   路径偏移评分。去除终点距离不足 0.4 m 的重复候选，最多保留八条。
   第一条为优选参考线，其余分支保留供路口判断。
8. **发布和失效处理。** 默认每 0.2 s 更新。点云或里程计超过 0.5 s 未收到，
   或时间回退导致数据无效时，立即清空参考线、分支与历史参考，并发布全未知栅格。
   数据恢复后从当前地图重新计算。新障碍始终参与当帧校验。

实现使用已有 OpenCV 的精确距离变换和本地骨架算法，每周期重新计算当前
4 万个栅格；不额外引入旧版 DynamicVoronoi ROS 包或第二套点云建图流程。

## ROS 接口

全部由 `scan_planner_node` 发布，坐标系沿用 `grid_map.frame_id`，当前为 `world`。

| 话题 | 类型 | 内容 |
| --- | --- | --- |
| `/planning/local_free_space` | `nav_msgs/OccupancyGrid` | `-1` 未知、`0` 已观测空闲、`100` 障碍 |
| `/planning/local_centerline` | `nav_msgs/Path` | 优选参考线，起点为机器人当前位置 |
| `/planning/centerline_branches` | `visualization_msgs/MarkerArray` | 黄色优选线，青色其他分支 |
| `/planning/centerline_status` | `std_msgs/String` | JSON：就绪状态、原因、分支数、尺寸、分辨率、处理耗时及观测年龄 |

`ready: false` 表示当帧没有足够证据输出有效参考线。原因
`stale_or_missing_sensors` 表示观测缺失或过期；`no_connected_centerline`
表示当前观测与碰撞约束下没有足够长的连通中心线。空结果也可能来自点云稀疏，
不能据此把整个场景判断为物理封闭。

Marker 每帧先清理旧分支，并设置有效期；Wi-Fi 桥按整个 MarkerArray 转发，
同时调整各 Marker 的时间戳。实机 RViz 配置默认开启 `Local Centerlines`。
Path 使用实时的易失话题，消费者应检查时间戳和状态后使用。

## 配置与运行

配置位于 `src/planner/plan_manage/config/planner.yaml`：

```yaml
centerline.enabled: true
centerline.update_period: 0.2
centerline.stale_timeout: 0.5
centerline.min_length: 0.5
```

正常启动入口仍为 `./tools/start_scan_stack.sh`。中心线随 SCAN 节点启动，
无需运行额外截图脚本。点云到中心线的处理耗时可通过
`ros2 topic echo /planning/centerline_status` 查看；它不包含雷达采集和网络传输延迟。

## 验证与适用范围

核心几何测试不依赖机器人或 ROS 图，覆盖走廊居中、未知区域断开、窄通道、
双圆柱偏移、原碰撞查询截断、世界坐标平移、岔路和新障碍出现后的重新校验。
隔离 ROS 测试使用模拟三维走廊扫描验证点云到地图再到中心线的全链路，
同时检查原有 200 × 200、5 cm 配置以及断流清空和恢复。

2026-12-05 工作站 Release 编译通过；地图模块 10 项、规划器 34 项和
Wi-Fi 桥 4 项检查全部通过。该结果来自离线与隔离 ROS 测试。

```bash
source /opt/ros/foxy/setup.bash
colcon build --packages-select plan_env path_searching bspline_opt traj_utils scan_planner \
  --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/local_setup.bash
export ROS_DOMAIN_ID=187 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/anyacoder/SCAN-Planner/foxy_ws/tools/cyclonedds_workstation_lo.xml
colcon test --packages-select plan_env scan_planner --event-handlers console_direct+ \
  --return-code-on-test-failure
/usr/bin/python3 -m pytest -q debug/tests/test_scan_wifi_bridge.py
```

本流程评估平地场景的占用与净空。射线观测空闲并不确认地面支撑，悬崖、坑洞、
陡坡和不可行驶地表需要高程、地面支撑或语义层。开阔无边界道路需要补充道路边界，
车道中心需要车道信息。当前中心线通过 ROS 和 RViz 提供参考，运动目标仍由现有
目标选择与执行流程产生。真机延迟、近墙及岔路表现需在现有实机流程中进一步验收。
