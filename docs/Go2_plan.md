# NavGPT-3 接入宇树 Go2 最小实现设计

本文依据当前工作区和 `../unitree_sdk2_python` 源码，记录最小接入范围；当前代码实现见 [GO2.md](GO2.md)，尚未完成真机运动验收。前向相机已确定为 **RealSense D455 RGB-D 相机**，提供彩色和深度流，不再将 RGB 能力列为待确认项。


阶段补充：无 SLAM 时可使用同一任务、同一连续 odom 基准实现地点标注与历史路径导航；
详细方案见 [GO2_ODOM_NAVIGATION_PLAN.md](GO2_ODOM_NAVIGATION_PLAN.md)。两个工具已按补充方案实现并注册，
地点编号与仿真一致；`observe_map` 继续依赖地图能力。本文对应范围按以下补充更新。

## 1. 实现范围

最小闭环：Planner 读取前图 → 显式扫描或相对移动 → 基于连续 odom 标注地点、沿历史路径导航 → 停止并结束任务。有效 SLAM 下再提供地图读取。Go2 使用独立平台分支，保留仿真现有行为。

- D455 RGB 供 Planner 观察，深度供前方障碍检查，SLAM/里程计位姿供闭环控制。`navigate_relative()` 不依赖 RGB 或 VLA。
- 多方向观察只由 `scan_surroundings()` 显式转动机器人采集。取前图、读地图、读历史证据、标注、普通移动反馈均不得隐式扫描。
- 所有运动共用一个控制器和停止入口。首版只做原地转向、向前行走和历史路径跟踪，遇障停车。
- SLAM 作为外部输入接入；D455 和宇树 SDK 本身不提供本项目所需的完整 SLAM。本文不新增 SLAM 算法、ROS 框架或通用插件系统。
- 四视角 VLA 不作为首版依赖；单前向模型按第 6 节接入。任意地图目标导航、巡逻调度、多地图、回环后地点自动重锚定不纳入最小集合。

现场只需补齐连接和标定参数：Go2 网卡与实际状态话题、D455 序列号与采集主机、SLAM 位姿/地图来源、相机安装外参、时间对应关系及运动限值。

## 2. Go2 SDK 接口与边界

SDK 位于 `/home/ys/code/unitree_sdk2_python`，Python 包名为 `unitree_sdk2py`。以下接口已按本地源码核对。

| 用途 | 接口及源码 | 最小用法 |
| --- | --- | --- |
| DDS 初始化 | `core/channel.py`：`ChannelFactoryInitialize(0, network_interface)` | 机器人服务内初始化一次，网卡由配置指定 |
| 高层运动 | `go2/sport/sport_client.py`：`SportClient`、`SetTimeout()`、`Init()`、`Move(vx, vy, vyaw)` | 周期发送前进或转向速度，首版 `vy=0` |
| 停止 | 同文件：`StopMove()` | 完成、取消、异常和任务结束均走此入口，结合状态确认停稳 |
| 状态订阅 | `ChannelSubscriber(topic, SportModeState_)`、`Init(callback, queueLen)` | 缓存最新状态及本机接收时间；话题按实际 Go2 确认，不照搬其他机型示例 |
| 状态字段 | `idl/unitree_go/msg/dds_/_SportModeState_.py` | 使用 `stamp`、`velocity`、`yaw_speed`、`imu_state.rpy`、`error_code`；`position` 不直接当作 SLAM 地图坐标 |
| 宇树视频 | `go2/video/video_client.py`：`VideoClient.GetImageSample()` | 只返回图像字节，没有 D455 深度、内参和 RGB-D 同步接口，本方案不用它采集 D455 |

`Move()` 调用 `_CallNoReply()`，返回成功只说明调用发送成功；`StopMove()` 返回 RPC 状态码。两者均不能代替实际位移或停稳反馈。状态中的 `range_obstacle[4]` 不当作已验证的四向或 360° 测距。

保持 Go2 高层运动服务可用，不接底层电机控制，不混用 `ObstaclesAvoidClient.Move()`。本地 Go2 `SportClient` 没有 `TrajectoryFollow()` 方法，路径跟踪使用 `Move()` 闭环实现。

在机器人服务的 Python 环境安装即可，不给只运行 Planner 的环境增加硬件依赖：

```bash
python -m pip install -e /home/ys/code/unitree_sdk2_python
python -m pip install pyrealsense2
```

SDK 已声明 `cyclonedds==0.10.2`、`numpy`、`opencv-python`。采集主机还需具备对应平台的 RealSense 驱动和设备访问权限。

## 3. D455 与 SLAM 数据

### 3.1 D455 采集

在直接连接 D455 的主机运行一个 `pyrealsense2` 采集循环，工具和控制器读取同一缓存，不按工具调用反复开关设备。

1. 按序列号选择设备，用 `rs.pipeline()` 启用彩色流与 `z16` 深度流；分辨率、帧率采用设备支持的配置。
2. 从同一 frameset 获取两路数据，用 `rs.align(rs.stream.color)` 将深度对齐到彩色，统一输出 RGB 色序；用 `get_depth_scale()` 将深度转换为米。
3. 保留采样时间、时间域、本机单调接收时间、对齐后的内参和相机到机体的安装外参。设备时间先与位姿时间建立对应关系，再按误差上限配对，不能直接相减不同时间域的时间戳。
4. 深度经内参和安装外参转换后，在机体前方行走通道内检查障碍，排除地面并保留会碰撞机体的障碍。零深度、近处盲区、有效覆盖不足和过期数据均按未知处理，不能据此放行运动。

RGB-D 对齐与深度单位处理参照 [RealSense 官方示例](https://github.com/realsenseai/librealsense/blob/master/wrappers/python/examples/align-depth2color.py)。展示/模型输入可缩放 RGB，避障使用与深度匹配的内参。

若现有 SLAM 的 RealSense 驱动已占用相机，直接复用其 RGB、深度和标定输出；直连采集与驱动输出二选一，不启动第二个进程争用设备。

### 3.2 最小数据约定

使用普通数据结构，不另建版本化协议或抽象 Provider 框架。

| 数据 | 必需内容 |
| --- | --- |
| 前向观察 | RGB、对齐深度（米）、采样/接收时间、配对位姿、内参、安装外参 |
| 位姿 | `frame_id`、`map_id`、时间、`x/y/yaw`、有效标志；有地图时提供地图与连续里程计之间的变换 |
| 地图 | `map_id`、时间、分辨率、原点、空闲/占用/未知栅格及对应机器人位姿 |
| 地点与历史 | 节点 ID、名称、地图位姿、轨迹访问索引、前图证据引用 |
| 运动结果 | `status`、实际位移/转角、最终位姿、停止确认、原因；可附一张前图 |

内部用米、弧度；机体 x 前、y 左、z 上，yaw 逆时针为正，`turn_deg` 在工具入口转换。相机光学坐标经安装外参转换，不复用 Habitat 的轴向和四元数转换。

局部控制使用连续里程计，不假定 SDK `position` 与 SLAM 共用原点。无 SLAM 阶段允许地点与历史轨迹绑定同一任务的连续 odom 基准，关闭地图工具；标注和历史路径导航已按补充方案接入。相对移动仍须有有效连续位姿反馈。

首版地点和历史仅在同一任务、同一有效 odom 基准内使用；后续有地图模式再绑定对应地图基准。地图切换、坐标重置或回环后无法维持历史坐标一致时，停止运动并清空旧地点/轨迹，不实现自动重锚定。

## 4. 最小代码改造

新增 `navgpt/robot/` 三个模块：`go2.py` 封装 SDK、状态与闭环控制；`sensors.py` 接入 D455 和外部 SLAM；`api.py` 保存任务/轨迹/地点并提供服务。不另拆授权服务、通用规划层或审计系统。

```text
Planner → MCP Go2 工具 → robot/api.py
                         ├─ sensors.py：D455 RGB-D、SLAM 位姿/地图
                         └─ go2.py：单一控制器 → SportClient
```

沿用现有 `GET /health`、`POST /call/{fn}`，请求为 `{"inputs": {...}}`，响应为 `{"outputs": {...}}`。只提供实际使用的 `go2__` 方法，不实现仿真 reset、teleport 或评分接口。

| 改造位置 | 必要修改 |
| --- | --- |
| `navgpt/planner/tools/mcp_tools.py` | 按平台注册工具，Go2 使用独立工具函数，避开 `_pano()`、仿真距离扫描、`step_hightolow`、`teleport` 和仿真回溯修正；证据辅助函数只读前图/历史 |
| `navgpt/planner/prompts.py` | 首轮取前图和可用地图，说明扫描会转动、反馈最多单前图、回溯沿历史路径；移除全景与四图假设 |
| `navgpt/settings.py`、`planner/config.py` | 增加 `platform=go2` 与服务参数，区别于仿真 backend；Go2 工具不受现有四视角能力表限制 |
| `navgpt/planner/runner.py`、`tools/ablation.py`、`runtimes/` | 工具注册、`expected_tools()`、运行时白名单、预检一致；不强制 VLA、全景或仿真数据集依赖 |
| `navgpt/launch.py` 与任务入口 | 一个机器人服务、一个控制任务，从当前位姿开始，跳过仿真 reset、分片并行与 SR/SPL 评估 |

Go2 分支复用现有图像返回、证据存储和日志，不重构仿真环境 API。基于当前工作区增量修改，不回滚已有内容。

## 5. 工具与运动闭环

### 5.1 观察、地图和标注

- `observe_forward()`：返回一张新鲜前图及时间、朝向；不可用时直接报告，不转动机器人。
- `observe_map()`：只读 SLAM 地图，叠加当前位姿、历史轨迹和地点；定位或地图失效时明确报告，不调用 `_pano()`。
- `annotate_node(name, caption, place=..., clause=...)`：沿用仿真自动地点的整数 ID、名称/描述与条款标注，选择当前或指定地点；返回锚点记录本次标注时站立的有效 odom 位姿，关联已有前图，不隐式采图。
- 历史证据只读已存图像及真实采集时间、位姿，不补拍其他方向。

### 5.2 `navigate_relative(turn_deg, distance_m)`

相对入口朝向先转向，再沿转后朝向前进非负距离；零距离允许纯转向。控制器记录入口位姿，以朝向误差控制 `Move(0, 0, vyaw)`，到达转角容差后停止；取得转后的新深度，再以位姿误差控制 `Move(vx, 0, vyaw)` 完成前进与小幅航向修正。

每周期检查取消、超时、位姿/深度时效、障碍和无进展，不用固定 `sleep` 推算位移。不倒退、不侧移、不自动绕路。完成或异常均走统一停止流程，返回实际执行量及 `succeeded/partial/blocked/cancelled/failed`，超时写入失败原因。运动后可附单前图，附图失败不改写运动结果，也不触发扫描。

### 5.3 `scan_surroundings()`

首版固定采样入口朝向的 `0°、90°、180°、270°`，最后恢复入口朝向，不开放任意扫描参数。复用转向控制器，每次停稳后采新前图，记录时间、实际朝向和位姿。

结果是分时取得的多张前图，不是同时刻全景。中断或受阻时停止，返回已完成帧和最终朝向；取消后不继续恢复朝向。D455 仅覆盖前方，扫描还需机体旋转范围净空；首版限于预先确认净空的受控区域，不将历史地图当作动态侧后方安全保证。

### 5.4 `navigate_to_node(target)`

沿用仿真的地点图与历史路径选路，接受地点编号、名称、坐标选点或最后一次 VLA 实际执行轨迹的关键帧；展开已走过边的真实轨迹，通过先转向再前进闭环跟踪，并到达标注锚点。没有连接、odom 基准失效或路径被阻断时停车报告。Go2 不复用仿真位姿设置，也不生成地图捷径。适配方案见 [无 SLAM 地点工具设计](GO2_ODOM_NAVIGATION_PLAN.md)。

任意地图目标导航确有需求时再实现 `navigate_to_pose()` 和地图规划；巡逻最后一段不能用历史回溯冒充另一条闭环路线。最小集合不注册该工具。

### 5.5 取消、停止与结束

一个服务只允许一个活动运动；取消标志由控制循环直接检查，停止不能排在长工具调用或 VLA 推理之后。异常、任务超时、Planner 心跳超时和输入失效均撤销目标并调用 `StopMove()`；取消后的响应不得重新提交运动。

统一停止流程：禁止继续发送运动速度 → 撤销剩余目标 → `StopMove()` → 用新鲜 `velocity`、`yaw_speed` 连续低于阈值确认停稳。通信错误或反馈超时返回 `stop_unconfirmed`，锁定后续运动，不报告正常完成。人工接管后不自动续跑。服务崩溃或控制链路失联时不能保证 Python 发出停止命令，现场保留人工急停，不假设 SDK 已提供经验证的断链自动停车。

`terminate_episode("here")` 仅在当前位置结束；需要回节点时先显式回溯。停稳后才设置任务结束，重复调用返回当前停止状态。

## 6. 单前向 VLA 的接入边界

当前 `vla_client.py`、`navgpt/vla/api.py`、`agent.py` 使用四视角输入，并把预测航点转换为 Habitat `TELEPORT`。D455 的 RGB 不会使该链路自动兼容单前向输入；首版不注册 `navigate_by_instruction()`，提示词和预检同步去掉该依赖。

已有可用单前向模型时，只补充：前图与指令 → 短程相对航点 → 控制器执行短前缀 → 停止、采新前图、再次推理。航点携带参考图像时间和位姿，转换到连续里程计后跟踪，不复用 Habitat `compose_relative()`，不执行 teleport。推理期间保持停止，过期或取消后的结果丢弃；模型停止建议交回 Planner，仍由终止工具结束任务。

预处理、视角 token、历史和权重须确实支持单前向输入，不能用空图、复制前图或历史扫描图填四路字段。模型选型、训练与多后端兼容不属于本次最小接入。

## 7. 配置与完成条件

只配置运行必需项：服务地址、DDS 网卡/状态话题、D455 设备与流参数、SLAM 输入及坐标变换、速度/角速度限值、控制周期、动作超时、数据最大年龄、障碍余量、到达/停稳容差、任务心跳超时。数值现场确定，不照搬仿真步长或 SDK 示例速度。

启动预检只读连接、RGB-D、位姿时效和服务能力，不自动运动。复用现有日志记录工具、实际轨迹、结果/原因与停止状态即可。

完成条件：前图可读、扫描显式执行、相对移动闭环、有效连续 odom 下标注/历史路径导航可用，有效地图输入下地图读取可用、取消与结束能确认停止，Go2 链路不调用全景或 teleport。本文仅完成设计，未执行真机运动。

## 8. 已有实现、但仍必须完成的验证

连续里程计与时间对应关系：现场确认 SDK position、yaw 的坐标方向、连续性和时间戳行为，验证配置的传输延迟上限。当前时钟映射依赖这些上限成立。
相机与运动参数：实测安装外参、碰撞通道、障碍余量及停止阈值。当前 rotation_clearance_confirmed: false，扫描和含转向动作会被拒绝，需要现场确认净空后配置。
真机闭环验收：验证实际转角/距离、遇障停止、数据过期停止、取消、Planner 心跳丢失和 stop_unconfirmed 后锁定。现有模拟测试不能替代这些验收。
近场盲区与碰撞通道覆盖判定：[深度检查 (line 257)](/home/ys/code/NavGPT-3/navgpt/robot/sensors.py:257)已处理无效深度、像素覆盖率和碰撞射线，但没有完整判断碰撞通道中位于相机近场盲区或视场外的区域。depth_min_m 和中心区域有效率不能代替这项判断。[§3.1 (line 45)](/home/ys/code/NavGPT-3/docs/Go2_plan.md:45)：近处盲区、有效覆盖不足按未知处理，不能放行。