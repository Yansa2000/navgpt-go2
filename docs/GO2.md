# Go2 前向 RGB-D 接入

三个环境的安装和现场配置见 [GO2_REAL_ROBOT.md](GO2_REAL_ROBOT.md)，原始设计见
[Go2_plan.md](Go2_plan.md)。当前包含 SDK 局部里程计、数据采样时效、单前向
VLA 短前缀执行和原有基础/相对动作；已支持基于 odom 的地点标注与历史路径导航；不实现 SLAM 或地图。

## 环境与启动

Planner、Go2、VLA 分别使用独立 Python 环境。Go2 环境只需要
`requirements-go2.txt`、本地 `../unitree_sdk2_python` 和本仓库的无依赖安装，
不需要安装 Torch 或 Planner SDK。VLA 在独立 GPU 服务中加载模型。

```bash
.envs/vla/bin/python -m navgpt.vla --config configs/experiments/go2.yaml --gpu 0
.envs/go2/bin/python -m navgpt.robot --config configs/experiments/go2.yaml
# 另一终端，先用真实场景文件验收 VLA，不运动：
.envs/planner/bin/navgpt accept-go2-vla --config configs/experiments/go2.yaml --cases configs/go2_vla_acceptance.yaml
# 只读预检：
.envs/planner/bin/navgpt preflight --config configs/experiments/go2.yaml
# 现场条件具备后开始任务：
.envs/planner/bin/navgpt run --config configs/experiments/go2.yaml
```

同主机的 `navgpt launch --config ...` 启动或复用一个机器人服务；启用 VLA 时
还会启动或复用一个单 GPU VLA 服务，解释器来自 `python.robot` 和 `python.vla`。
Go2 环境解释器默认是启动命令的解释器，应在 `configs/paths.yaml` 明确指定。
不启动仿真、不读取数据集、不 teleport、不计算仿真 GT 分数、不按 GPU 分片。远程服务应在
对应主机单独启动，再运行 Planner。退出时停止自建服务，`--keep-services` 可保留
进程；已结束、取消或锁定的机器人服务仍需检查后重启，不能自动接受新任务。

所有参数的中文说明已写入 `go2.yaml` 和 `go2.example.yaml`。
网卡、状态话题、相机外参、通道尺寸、速度和停止阈值需现场标定。
`rotation_clearance_confirmed: false` 拒绝转向和扫描；它不是侧后方自动净空检测。
启动和预检只读连接与数据，不站立、不发送运动、不进行 VLA 推理。

## 工具和执行路径

`robot.vla_enabled: true` 时注册八个工具；为 false 时去掉
`navigate_by_instruction`，其余七项保持可用，且预检不要求 VLA 服务。

| 工具 | 行为 |
| --- | --- |
| `observe_node(place=None, offset=0)` | 列出整数 ID 地点或回看指定地点的已有前图，不补拍、不移动 |
| `annotate_node(name, caption, place=None, clause=None)` | 标注地点并保存返程锚点；会话起点锚点固定 |
| `navigate_to_node(target)` | 按 ID、名称、坐标选点或已执行 `wp N`，沿已记录路径导航 |
| `scan_surroundings(turn_deg)` | 按指定方向和角度连续转动，停在终点朝向；期间自动送图，可由相对运动抢占 |
| `navigate_relative(turn_deg, distance_m, lateral_m=0)` | 先转向再平移，使用位姿/深度反馈闭环；新请求确认停车后替换旧动作，倒退须有历史路径覆盖 |
| `navigate_by_instruction(instruction)` | 单前向 VLA 推理、限长前缀执行、停稳再取图，按循环上限返回 Planner |
| `cancel_motion()` | 立即撤销活动目标并确认停车，当前任务不自动恢复 |
| `terminate_episode("here")` | 在当前位置停稳后结束，不提供回到节点的隐含移动 |

前向图和位姿由运行器自动送达，运动工具先返回 `status=running` 和 `action_id`，实际结果随后在自动观测中按 ID 返回。

地点列表每页最多 24 项，使用 `places_next_offset` 继续查询，内部节点和返程路径不受分页限制。
模型接收运动摘要和最多 129 个轨迹坐标点；完整命令、轨迹与预测保存在
`<output.dir>/.go2_service/motion_<task_id>.jsonl`。

运动暂停后最多等待 `feedback_recovery_timeout_s`（示例为 10 秒）恢复新鲜反馈。
转向无进展保护始终启用，示例为 8 秒内至少累计收敛 2 度。
连续五次导航结果为 `failed`、`blocked` 或 `partial` 时，停车并将当前指令标为失败；
观察和标注不计数、不清零，导航成功或新指令清零。物理停稳确认失败仍锁定服务。

HTTP 和 MCP 时限由 `navgpt.robot.policy.tool_timeout_s()` 根据控制、停车、取图预算推导。
RGB-D 必须就绪后才开放指令输入。VLA 推理前确认停稳；超时或取消会撤销当前任务的
排队推理请求，已开始推理的过期结果不会交付控制器。

基础动作、相对移动、地点导航和 VLA 最终共用：

```text
Planner -> MCP Go2 工具 -> /call/go2__<name> -> 同一 Controller
                                              -> ObstaclesAvoidClient.Move(vx, 0, vyaw)
                                              -> 零速度、交还遥控权、反馈确认停稳
```

SSH 和本机 DDS 在每段首次发送速度前确认避障开关已开启，并通过
`UseRemoteCommandFromApi(True)` 接管命令源。避障服务无法开启或接管时拒绝运动。
停车通过同一个客户端发送零速度，并用 `UseRemoteCommandFromApi(False)` 交还遥控权。
SSH 断流、指令超时和人工接管也走该停车路径。避障开关保持开启。

一个运动租约覆盖整次动作序列或 VLA 交接。VLA 推理期间也持有该租约，其他运动
不能并发执行；新的相对运动可抢占旧动作，取消和终止可直接走停止入口，不等待推理。
地点是会话内的 odom 记录，不是 SLAM 地图坐标；图像索引是内部证据 ID。

## 地点标注与历史路径导航

沿用仿真工具的地点图、整数编号和标签功能，位姿来自真实 odom。任务开始产生
地点 0；行进方向以至少 1 m 的实际位移估计，变化达到 45° 且离已有节点
超过 `place_spacing_m` 时自动建点。直路、原地转头和扫描不新增节点。
`place_spacing_m` 是自动转弯节点的最小间距，仍用于坐标选点匹配；
`place_snap_frac` 控制重访吸附，不作为真实到达容差。`place_max_nodes: 0`
表示不限数量，已有编号和位置保持稳定。

```python
# 使用自动送达的当前前向图
annotate_node("入口", "立柱旁的门", clause=1)
navigate_relative(0, 0.2)
observe_node()                  # 只读地点列表，不附图
navigate_to_node("入口")        # 沿记录路径返回标注时站立的位置
observe_node(0)                 # 回看地点 0 已有图像
```

省略 `place` 会在当前位姿创建语义节点，或复用 0.75 m 内的最近节点。
显式 `place` 可选择已有整数地点或 `[x,y]`。标注支持覆盖名称并报告旧名；锚点始终是
本次标注的当前位置，不是上次拍图位置。标注在静止时采集并固定当前配对参考帧，忙碌时返回 busy，
静止反馈或 odom 不可用时拒绝标注。

导航目标支持 ID/数字字符串、名称、在 `place_spacing_m` 范围内匹配已有节点的
`[x,y]`，以及最后一次 VLA 的实际执行关键帧 `"wp N"`。同名选择直线距离最近
的地点，距离相同按 ID；未执行的 VLA 预测不能返回。坐标单位为米，x 初始朝前、
y 初始朝左；不做任意坐标导航或地图规划。

导航展开已走过边的真实采样点，首尾衔接和标注锚点同样实际行走；弯角不能切线
跳过。整个调用共用 `action_timeout_s`，每段使用原控制器、当前深度与停止确认。
`route_m` 是规划路线长度，`retraced_m` 是实际反馈累计行程，最终 `arrived` 还需
锚点位置误差进入到达容差。返回起点时，在已走轨迹的近邻重访处去除长回环，并用
`start_arrival_tolerance_m` 单独校验停稳后的起点距离。停稳观察也返回起点距离和
容差，供 Planner 结合起点图像核对。
超时或取消报告实际
进度，不自动继续。`terminate_episode` 仍只支持 `"here"`，返回与结束需分开调用。

`observe_node()` 列表的整数 ID 现表示地点；早期 Go2“每张图一个观察节点”的
语义已替换。图像另有 `observation_id`，`node_id` 为对应地点（无有效配对可为空）。
没有地点图片会明确报告，不补拍；旧图保留原采样信息。frame 改变、odom 连续性
失效、空闲时发生未授权移动或人工接管后，旧路线不可再导航。人工接管期间可在原
窗口查看历史和实时观测，恢复自主导航时从当前位置建立新路线。无 SLAM 漂移修正，
不承诺精确物理位置复归。

实现依据见 [地点工具设计](GO2_ODOM_NAVIGATION_PLAN.md)。

## 连续里程计与数据时间

默认 `robot.odometry_source: sdk`，机器人服务自动从 Go2 `SportModeState.position`
和 `imu_state.rpy[2]` 建立启动局部坐标：首个有效位姿为原点，首个朝向为局部 x
正方向。位姿来自机器人状态估计反馈，不积分发送速度，不当作 SLAM 地图坐标。
SDK 本身可能漂移，需在实际机型/固件上验证位置和 yaw 的连续性。超过速度/跳变
阈值、时间戳倒退/突跳或时间域变化时锁定数据，停止后检查并重启，不自动重置原点。

设备时钟使用最小观测偏移和配置的交付延迟上界映射到本机单调时钟，并保守计算
采样年龄。重复源时间戳不会刷新缓存；RGB-D 的两帧要求同时间域且差值不超过
`rgbd_max_skew_s`。同时检查源采样年龄、主机接收年龄、位姿和状态时效。
**延迟上界是需要现场确认的假设，此映射不是硬件同步/PTP，也不能证明未满足该
假设的链路没有延迟。** 不直接相减不同设备的原始时钟。

位姿历史支持同参考系内插值及有误差上界的最近邻配对。误差包含源时钟不确定度，
超过 `pose_pair_max_error_s` 时不提供 `paired_pose`。VLA 要求新图有有效配对；
普通观察仍可返回无配对前图并明确标记。`pose_context` 只表示接收时上下文。
`/health` 报告源类型、采样年龄、`pose_pair_ready` 和当前配对误差。

### 连续里程计输入（不含 SLAM）

如需复用外部定位，设置 `odometry_source: external`。此模式不采用 SDK 位置
生成连续位姿，SDK 仍用于速度、错误和停止确认。外部程序必须在真实采样时刻
提供映射到服务主机单调时钟的时间，不得重发旧位姿并刷新采样时间。

```python
import time
from urllib.request import Request, build_opener, ProxyHandler
import json

# x/y/yaw 来自真实的连续里程计，单位米/弧度，yaw 逆时针为正。
sample_time = time.monotonic()  # 仅适用于与服务同主机、在真实采样点记录的时间
body = json.dumps({'inputs': {
    'x': x, 'y': y, 'yaw': yaw, 'frame_id': 'odom-session-1',
    'sampled_monotonic': sample_time, 'valid': True,
}}).encode()
request = Request('http://127.0.0.1:9300/call/go2__update_odometry', data=body,
                  headers={'Content-Type': 'application/json'})
with build_opener(ProxyHandler({})).open(request, timeout=1) as response:
    print(response.read().decode())
```

SDK 模式拒绝此 HTTP 写入口，不能混写两种来源。外部模式拒绝乱序、未来、非有限
和不连续位姿；失效时发送 `valid=false`，坐标重置时更换 `frame_id`。跨主机源需
自行完成时钟映射，本实现不提供跨主机时间同步算法。

## 单前向 VLA 执行桥接

机器人使用 VLA `/info`、`/reset`、`/predict`。`/predict` 只接受单前图与指令，
返回原始累计相对航点、单位约定、任务 ID、请求 ID 和原样返回的参考图像/位姿。
不要求 Habitat GPS/四元数，不创建 teleport 动作；旧 `/act` 保留给仿真使用。
机器人预测会话认领 VLA 服务后，旧 `/act`、`/observe` 请求会被拒绝，避免混写
视觉历史；其他任务的 reset 会使旧任务后续预测失败，而不会自动接管或继续运动。

执行流程：

1. 取得运动租约并确认停稳；每次调用只读核对模型路径、单视角和场景验收状态；首次调用重置任务历史。
2. 采集停稳之后的新前图及有效配对位姿，推理期间持续检查时效、静止、心跳和取消。
3. 校验返回的任务、请求及参考信息；预测图像过期或位姿漂移超过阈值时丢弃结果。
4. 按 `vla_waypoint_index` 选择累计航点作为执行前缀，按 `vla_waypoint_scale` 施加显式标定增益；使用
   相机安装朝向/光心偏移及参考局部位姿转换为连续里程计目标。
5. 单次平移目标由所选累计航点决定；配置转角上限且所需转角超过 `vla_max_turn_rad` 时先只转向，
   停稳后重新推理。不会直接倒退或侧移；后向前缀拒绝执行。
6. 共用控制器进行转向和前进，前进前取得转向后的新 RGB-D；重复至循环
   上限、模型停止建议或异常。模型停止建议交回 Planner，不隐含结束任务。

`continuation_required: true` 表示本次限额交接后仍需 Planner 判断后续路线，
`vla_stop_suggested: true` 只表示模型给出停止证据，需显式调用终止工具。
推理超时、输入失效、取消和参考系变化均不会使用晚到预测重新提交运动。
原始权重仍使用其训练尺度，`vla_waypoint_scale: [1,1,1]` 只是名义不缩放，
不是已完成 Go2 实测标定；真实模型效果和执行尺度还需要真机验证。

## 模型验收

4B 路径沿用 `configs/paths.yaml` 的 `checkpoints.navgpt3-4b`，Go2 配置仅引用该键。
`check-checkpoint` 已支持 Go2。`accept-go2-vla` 使用真实图像序列，通过 VLA
`/acceptance` 检查单路历史、有限航点、前进/左/右/停止行为及实测区间，不调用
运动服务。四种场景通过后，当前服务实例才获得执行资格；重启或修改航点尺度
需要重新验收。预检保持只读。步骤及样例见
[真机文档第 4.5 节](GO2_REAL_ROBOT.md#45-启用-vla-前的模型验收)。

## 停止、输出与验证

配置 `robot.forward_clearance` 后，共用前进控制器会检查每次前进指令对应的几何净空。
先标定前端相机的 `camera_to_body`，机体坐标原点的水平投影取机身占地中心。
配置中的光心 X 偏移为半个机身长（+0.35 m），实际值以测量为准。再填写
`floor_z_m`（平地相对机体原点的高度）、`margin_m`（根据步态、附件和误差留出的余量）
及 `min_depth_m`（实测可用的最近光轴深度）。三个值都以米为单位。
检查范围从当前机身前缘延伸到目标位置的前缘，并按站立宽高与余量扩张。
平地以上 2 cm 内的返回视为地面。检查使用原始深度与无畸变内参。
运行器自动给 Planner 发送 RGB 图；执行层使用深度缓存检查前进净空，无需额外观察工具。
发现障碍返回 `blocked`，盲区、遮挡和缺失深度返回 `unknown`。启用后两种结果都会阻止前进并进入已有停车流程。
光心位于前缘时，紧贴前缘的区域可落入相机近场盲区，即使远处深度有效，整段仍可能返回 `unknown`。
检查覆盖平地前进，原地转向、横移和倒退仍使用各自的运动路径。
当前配置中的外参是安装示例，`forward_clearance` 留待实机标定后启用。
各入口均检查动作时限、取消、数据时效、SDK 错误、航向/横向偏差及无进展。
停止通过 SDK RPC 和新鲜采样速度连续低于阈值确认，失败则返回 `stop_unconfirmed`
并锁定后续运动。转向停止后用深度源采样时间判断新帧，保留 RGB/深度采样偏移，
不使用接收时间放行；缺帧等待受 `frame_timeout_s` 限制。

SDK 订阅 `WirelessController_`：按键命中配置掩码、摇杆超过死区或消息无效时，
暂停自主导航、请求停车并交还遥控权。事件先撤销当前动作，再异步停车，不等待
运动租约。遥控归零后仍需在原窗口提交新指令。Robot 确认停稳、遥控状态允许且
旧工具调用已退出后，重新启动 Planner 会话。`require_remote_feedback=true` 时，
遥控消息缺失或过期拒绝运动和恢复。当前 Go2 配置为 `false`，遥控反馈可选；
如果已收到摇杆归零和按键松开的反馈，之后遥控器停止发送也可在停稳后提交新指令。
若最后一条反馈仍有输入，需要先收到归零反馈。控制就绪状态通过 `control_ready` 报告。
其他控制程序应调用
`POST /call/go2__manual_takeover`，参数 `{"inputs":{"source":"operator application"}}`，
在接管前暂停 Planner。健康状态和任务日志记录接管原因。

Planner 心跳超时、任务超时和驱动异常退出均请求统一停止。
进程崩溃或控制链路失联不能保证 Python 成功发送停车命令，现场保留人工急停。

输出包括实际执行量、连续里程计轨迹、最终位姿、原因、停止确认及可选前图；
附图失败不会改写运动结果。每次任务在 `output.dir/<run>/<task_id>/` 保存
`task.jsonl`、`result.json` 和可选图像。同一会话内切换任务保留服务端地图及地点参考帧；
机器人服务重启后，磁盘记录仍可回看，服务端地图不会自动从磁盘恢复。

### 每条指令的评测与用户核实

Planner 使用 `terminate_episode(where="here", success=true/false)` 显式结束并判断
任务完成情况。工具须返回已结束且确认停稳，才接受这次 Planner 判定；驱动自动停车、
模型文字声称成功、VLA 停止建议均不能替代显式判定。

指令结束后，观测页面的 Planner 对话区域出现“任务核实与报告”卡片，由用户选择
“成功”或“失败”。**最终成功 = Planner 显式结束且判定成功，并且用户核实成功**。
用户选择成功也不能覆盖 Planner 的失败或缺失判定；核实前结果为待核实。
同一会话内每条指令分别统计和核实，不混入下一条指令，也不需要等待报告生成才能
提交下一条。核实结果按指令轮次保存，重复提交相同结果幂等，不允许覆盖不同结果。

核实后由查看器后台工作线程异步生成 HTML 和 JSON 报告，卡片自动显示报告链接。
查看器重启后会恢复已核实但尚未生成报告的任务；生成失败可在卡片上重新生成。
报告生成只读本次指令的评测快照，不请求模型或机器人，不影响停车和心跳。

| 项目 | 口径 |
| --- | --- |
| 完成总时间 | 观测页面服务端接受指令提交至 Planner 成功终止并确认停稳，使用本机单调计时；配置文件指令从 `run` 接受任务开始计时。排除后续总结、用户核实和报告生成。Planner 未判成功时留空，并保留执行至结束时间。 |
| Planner 请求 | 当前 `openai_compatible` 后端对每次真实 HTTP 请求计数并统计往返时间，含失败与重试。Codex/Claude SDK 使用可观测响应窗口，排除工具执行，内部 HTTP 请求和重试不可见，报告明确标注来源。 |
| VLA 推理 | `/predict` 服务端 `agent.act` 的时间，包含图像历史处理、输入准备和模型执行，不含网络、服务端排队或运动。另提供模型执行时间作为子项，包含输入传输和输出回传。 |
| 工具时间 | 每个 Planner 工具调用发起至收到完整结果；各工具分别记录计时样本数、平均、最小和最大值。未返回的调用不伪造耗时样本。 |
| 工具次数与失败 | 总调用次数、每个工具调用次数和失败次数。失败包括 `failed/blocked/partial/cancelled/busy`、MCP 错误、未确认停稳和未返回调用。 |
| 无进展次数 | 控制器触发的前进、横移或转向无进展超时次数，包含一次 VLA 调用内部恢复后继续执行的事件。 |
| Planner token | 提供方 usage 的输入、输出、缓存读取及缓存创建，缓存独立计入总计，已计入输出的 reasoning token 不重复相加。缺失数据标为未取得。 |

VLA 未启用或旧服务未回传遥测时，时间样本为空，平均/最小/最大值为 `null`，
不能解释为 0 秒；VLA 请求数和计时样本数同时保留以显示覆盖情况。
新计时字段需要重启更新后的 VLA 与 Go2 服务。不同层级的包含性耗时不能直接相加。

每条指令另保存下列文件，`N` 从 0 开始，对应 `instruction_round`：

- `evaluation-N.json`：指令结束时冻结的统计、Planner 判定及计时边界。
- `verification-N.json`：用户核实结果与核实时间。
- `report-N.html`、`report-N.json`：用户核实后生成的可读报告与结构化报告。
- `report-error-N.json`：报告生成失败时的诊断，成功重试后移除。

报告接口为 `POST /run/<run>/task/<task>/verification`，JSON 参数
`{"instruction_round": N, "success": true/false}`；报告可通过
`GET /run/<run>/task/<task>/report/N.html` 或 `.json` 查看。

## 实时观测界面

沿用现有查看器，从仓库根目录启动：

```bash
.envs/planner/bin/navgpt view --output-root outputs --host 127.0.0.1 --port 8080
```

打开 `http://127.0.0.1:8080/`，选择 Go2 任务。详情地址为
`/run/<run>/task/<task_id>`。工具调用按发起顺序编号，可展开参数、耗时和返回值。
Planner 的每条消息分别显示在对话中。点击地点图上的节点可查看名称、描述、odom 坐标和已保存的关键帧。
轨迹图是已走路径与地点记录，不包含 SLAM 地图或未访问区域。

如需在网页输入任务指令，启动 Go2 任务时加上 `--web-instruction`，例如：

```bash
.envs/planner/bin/navgpt launch --config configs/experiments/go2.yaml --web-instruction
```

打开终端打印的任务页面，在「用户指令」中输入并提交后，驱动才会检查服务并启动 Planner。
每条指令执行结束并确认停稳后，同一页面继续接收下一条指令。每次提交都会从当前
位置启动一轮 Planner 执行。对话和工具记录保留在同一窗口，点击「结束会话」保存结果。
指令执行期间点击「终止当前指令」可停止本轮 Planner 并请求 Robot 停车，停稳确认后
可在同一窗口输入下一条指令。
也可在机器人服务已启动时使用 `navgpt run` 加同一参数。普通启动直接使用配置里的指令。

任务驱动每秒读取机器人服务的只读 `GET /monitor?task_id=<task_id>`，保存
`monitor.json` 和最近的 `camera.jpg`，查看器每秒刷新。画面独立于 Planner 工具
调用更新，不增加工具调用、不采集 Planner 图像证据，也不发送运动、停车或心跳。
监控返回最新相机和位姿，以及后台最近一次完成的地点图和轨迹。地点图约每秒最多
重建一次，路径和标注无变化时复用；`place_map_age_s` 表示取用于重建的轨迹快照距今
的时间，初次重建完成前为 `null`。
`output.save_frames: true` 时保存实时前向画面与地点已有的图像证据；关闭后仍显示工具调用、轨迹与地点。
关键帧来自与节点关联的观测。起点、自动转弯节点与显式标注地点的参考帧在服务端
单独保留，避免普通图像滑窗淘汰；自动转弯保留首次匹配成功的帧，重复经过不替换。
监控归档失败会在后续轮询重试。缺少图像证据的节点会显示「此地点暂无已保存关键帧」。
断线或源数据过期会在页面提示，旧画面不会作为新帧显示。

更新后需重启机器人服务、任务驱动和查看器。旧任务可以回看通过工具日志匹配到地点的已存图片。
任务结束后保留最终轨迹、节点、关键帧与末帧。页面暂停按钮只暂停观测刷新。
同一会话的每轮轨迹和节点快照保存在 `maps/`，已归档关键帧继续保留。
地点图上可切换“当前任务”和“历史指令”，查看各轮轨迹、节点和关键帧，刷新页面后仍可回看。
同一会话的任务共用一张里程计地图，节点 ID、名称、返程锚点、路径和地点参考帧跨指令保留。
新任务可通过 `observe_node()` 查询旧地点，并用 `navigate_to_node()` 沿已走路线返回。
节点 0 和 `start_distance_m` 始终指向会话最初的起点；历史选项展示各轮结束时的累计地图快照。
暂停和人工接管期间继续记录连续里程计；切换指令不会清除坐标系变化或里程计中断错误，
这些错误会阻止恢复导航。新会话需要重启机器人服务建立新地图。

离线验证覆盖模拟 SDK 状态、源时钟、插值配对、基本动作、VLA 前缀、过期/取消
结果丢弃以及真实本机 HTTP 推理到控制器的交接，不加载权重，不代替真机验收：

```bash
.envs/planner/bin/python -m unittest tests.test_go2_planner tests.test_vla_views tests.test_places
.envs/go2/bin/python -m unittest tests.test_go2_robot tests.test_go2_feedback_bridge tests.test_go2_places
.envs/vla/bin/python -m unittest tests.test_vla_service_views tests.test_go2_feedback_bridge
```
