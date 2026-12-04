# Go2 真机接入与三个环境配置

本文件给出 Planner、Go2、VLA 三个独立 Python 环境的配置流程，以及当前真机
工具的边界。设计依据见 [Go2_plan.md](Go2_plan.md)，服务协议和连续里程计输入
见 [GO2.md](GO2.md)。以下命令从 `NavGPT-3` 仓库根目录执行。

## 1. 当前可运行链路

```text
Planner 环境 ── MCP / HTTP ── Go2 环境 ── Unitree SDK ── Go2
                                  ├── D455 RGB-D
                                  └── SDK 启动局部里程计 / 可选外部位姿

VLA 环境 ── 单前向 /predict ── Go2 服务内桥接 ── 同一闭环控制器
```

| 环境 | 建议目录 | 职责 | 当前 Go2 任务是否启动 |
| --- | --- | --- | --- |
| Planner | `.envs/planner` | 大模型运行时、MCP、任务心跳与日志 | 是 |
| Go2 | `.envs/go2` | SDK、DDS 状态订阅、D455 RGB-D、统一控制器 | 是 |
| VLA | `.envs/vla` | NavGPT3 权重加载和单前向航点预测，需要兼容的 NVIDIA GPU | `vla_enabled: true` 时需要 |

当前 `go2.yaml` 使用第 3.6 节的 SSH 模式，三个 Python 环境在笔记本，机载端复用
既有 C++ 位姿程序和机载 SDK ObstaclesAvoidClient。`go2.example.yaml` 保留本机 DDS 模式示例。
DDS 模式下三个环境也可以分布在机器人计算主机和 GPU 主机上。
D455 直连采集进程应运行在实际连接相机的主机。当前 Go2 分支不需要 Habitat
环境、仿真数据集或仿真场景。SLAM 尚未实现；默认从 SDK 位置和 IMU 建立启动
局部连续里程计，不把它当作地图坐标；也可切换为外部连续位姿输入。

下面统一使用 Python 3.11 的 `venv`，不依赖 shell 激活环境。主机需已提供
`python3.11` 和对应的 `venv` 支持。安装命令按仓库依赖文件编写，未在新建的
三套环境和真机上完整执行安装验收。已有环境的检测结果与直接启动方式见第 6 节，
不需要重复创建或安装。

## 2. Planner 环境

```bash
python3.11 -m venv .envs/planner
.envs/planner/bin/python -m pip install --upgrade pip
.envs/planner/bin/python -m pip install --editable .
.envs/planner/bin/python -m pip check
.envs/planner/bin/python -c 'from navgpt.settings import load; print(load("configs/experiments/go2.example.yaml").run_config().tools)'
```

`pyproject.toml` 安装 Planner 所需的 MCP、HTTP、图像处理和模型运行时依赖，
不安装 Torch、Unitree SDK、CycloneDDS 或 RealSense。

按已有 Planner 配置准备所选模型后端的访问凭据与模型可用性。配置样例中的
`planner.runtime`、`model`、`effort` 可以沿用现有实验设置；更换后端时同时核对
其服务地址、凭据和预算配置。此步骤不涉及给机器人发送运动命令。

Qwen（`openai_compatible`）与 GPT Sol（`codex`）共用
`navgpt/planner/prompts.py` 中的 `go2_briefing` 和同一条初始观察提示；
提示词仅随任务指令和 VLA 是否启用而变化，不按模型分支。
每轮实际使用的文本保存在 `task.jsonl` 的 `session_inputs` 中。
OpenAI 兼容服务遇到网络错误、响应连接中断或请求超时时，会关闭旧 HTTP
客户端并重新连接。`request_timeout_s` 限制单次请求（含响应正文）的总时间；
`request_max_retries` 配置额外重试次数，`request_retry_delay_s` 配置初始退避秒数，
随后逐次翻倍且不超过 30 秒。当前 `go2.yaml` 为 120 秒超时、最多重试 3 次、
退避 1/2/4 秒。重试保留上下文，不重复执行已完成的机器人动作；取消可中断等待。
持续失败则停车并将会话记为错误结束。此机制重建 HTTP 连接，不重启外部 SSH
隧道或模型服务。事件 `planner_retry` 记录错误、退避和重连。
`evaluation-*.json` 的 `completed` 表示本轮会话已结束；任务是否由 Planner
判定完成应查看 `planner_ended`、`planner_success` 和 `session`。

## 3. Go2 环境

### 3.1 安装 Python 依赖和本地 SDK

```bash
python3.11 -m venv .envs/go2
.envs/go2/bin/python -m pip install --upgrade pip
.envs/go2/bin/python -m pip install -r requirements-go2.txt
.envs/go2/bin/python -m pip install --editable ../unitree_sdk2_python
.envs/go2/bin/python -m pip install --no-deps --editable .
.envs/go2/bin/python -m pip check
.envs/go2/bin/python -c 'import cyclonedds, pyrealsense2, unitree_sdk2py; from navgpt.robot.api import Robot; print("Go2 imports OK")'
```

`--no-deps` 用于安装本仓库的服务代码，避免把 Planner 的运行时依赖装进 Go2
环境。`requirements-go2.txt` 提供 NumPy、Pillow、PyYAML 和 RealSense Python
绑定；本地 SDK 的 `setup.py` 额外声明 `cyclonedds==0.10.2`、NumPy 和 OpenCV。
SDK 不提供本方案所需的完整 SLAM，也不负责 D455 RGB-D 采集。

### 3.2 CycloneDDS 构建失败时

若 SDK 安装提示找不到 CycloneDDS，依照本地
[SDK README](../../unitree_sdk2_python/README.md) 构建 0.10.x C 库。
需先具备 C/C++ 编译器、CMake 和 Git；以下仅在缺少可用 C 库时执行：

```bash
mkdir -p .deps
git clone --branch releases/0.10.x https://github.com/eclipse-cyclonedds/cyclonedds .deps/cyclonedds
cmake -S .deps/cyclonedds -B .deps/cyclonedds/build -DCMAKE_INSTALL_PREFIX="$PWD/.deps/cyclonedds/install"
cmake --build .deps/cyclonedds/build --target install
export CYCLONEDDS_HOME="$PWD/.deps/cyclonedds/install"
export LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib:$CYCLONEDDS_HOME/lib64:${LD_LIBRARY_PATH:-}"
.envs/go2/bin/python -m pip install --editable ../unitree_sdk2_python
```

使用该本地 C 库运行服务时，在启动服务的终端保留对应环境变量。

### 3.3 D455 与控制网络

采集主机需安装适配其操作系统和架构的 RealSense 驱动，具备 USB 设备访问权限。
若当前平台没有适配 Python 3.11 的 `pyrealsense2` wheel，需要先准备与驱动匹配
的 Python 绑定；仅安装本仓库不能代替系统驱动。

以下命令只枚举相机，不移动机器人：

```bash
.envs/go2/bin/python -c 'import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()])'
ip -brief address
```

将 D455 序列号和 Go2 DDS 网卡填入现场配置，确认实际状态话题和高层运动服务。
服务不自动站立、不接底层电机控制，也不使用 SDK 视频接口代替 D455。
如果其他采集程序已占用 D455，应先解决设备独占问题；后续使用 SLAM 驱动时
应复用其输出，不能再启动第二个直连采集循环。

### 3.4 当前设备接线和地址

本次现场使用 ROG 笔记本和 Go2 的 aarch64 机载电脑。下表中的地址来自现场输出，
重新连接 Wi-Fi 后需核对笔记本实际获取的地址。

| 设备或接口 | 现场值 | 连接和用途 |
| --- | --- | --- |
| 笔记本 `enx607d09ccd521` | `192.168.100.102/24` | 本次有线接入实测可达机载 `192.168.100.100`，发起 SSH |
| 笔记本 `wlo1` | 先前 Wi-Fi 接入时为 `192.168.100.102/24` | 切换连接方式后核对实际地址 |
| Go2 `wlan0` | `192.168.100.100/24` | 接收笔记本的 SSH 连接 |
| Go2 `br0` | `192.168.123.18/24` | 机载进程接入内部 DDS 网络 |
| 内部邻居 | `192.168.123.161` | 邻居表确认可达，具体发布进程归属待确认 |
| D455F | 序列号 `343622300591` | USB 数据线连接 Go2 机载电脑，机载采集程序读取 RGB-D |

```text
ROG 笔记本                         Go2 机载电脑 aarch64
wlo1 192.168.100.102  ── Wi-Fi ──  wlan0 192.168.100.100
SSH 客户端             TCP 22       SSH 服务
                                    │
                                    ├── br0 192.168.123.18 ── 内部 DDS 网络
                                    │                         rt/sportmodestate
                                    └── USB ── D455F 343622300591
```

相机的数据线连接在运行采集程序的主机上。本次 D455F 实际枚举为 USB 2.1，
`lsusb -t` 显示 480M，原生 `rs-save-to-disk` 已成功取图。
现场保留的 `rs-save-to-disk-output-Color.png` 是此前采集的 640×480 彩色帧。
同目录的 `rs-save-to-disk-output-Depth.png` 保存为 8 位 RGB 图像，供查看深度可视化，
原始 Z16 深度帧通过实时相机链路采集。
配置中的彩色 RGB8 和深度 Z16 同时 `640×480 @ 30 FPS` 仍需实际验证。
更换支持 SuperSpeed 的线或接口后，用 `lsusb -t` 和双流采集结果确认链路。

笔记本经 Wi-Fi 直订阅 `rt/sportmodestate` 的现场结果为零匹配。
Go2 的 `br0` 已加入 DDS 组播 `239.255.0.1`，`wlan0` 未加入该组播。
当前使用 SSH 将机载订阅程序的输出传回笔记本，位姿桥在机载端绑定 `br0`。
笔记本有线直连内部网络时，可按实际可用接口配置同网段空闲地址并重新验证 DDS，
该接法见 [C++ 订阅器说明](../scripts/go2_pose/README.md)。

### 3.5 经 SSH 只读获取官方位姿

下面的命令均在笔记本的仓库根目录执行。机载端需要已有 CMake、C++17 编译器
和构建工具。部署脚本将官方 SDK2 及 C++ 源码放入
`/home/unitree/.cache/navgpt-go2-pose`，在机载编译 aarch64 程序。
笔记本使用系统 Python 运行 SSH 管理脚本，机载端使用 C++ 读取消息。
认证使用 SSH 密钥或终端密码提示。

```bash
ip -br -4 addr show wlo1
ip route get 192.168.100.100
ssh unitree@192.168.100.100 'uname -m; ip -br -4 addr; command -v cmake; command -v c++'

python3 scripts/go2_pose/go2_pose_ssh.py deploy
python3 scripts/go2_pose/go2_pose_ssh.py run
```

`deploy` 默认先在笔记本下载官方 SDK2。笔记本已有源码时使用
`deploy --sdk-source .deps/go2_pose/unitree_sdk2`。路由输出应包含
`dev wlo1 src 192.168.100.102`，机载架构输出应为 `aarch64`。
若路由经过 `Meta` 等隧道，先核对本机的直连路由。

需要显式探测内部邻居时运行以下命令，输出文件保存在笔记本。

```bash
python3 scripts/go2_pose/go2_pose_ssh.py run \
  --interface br0 --peer 192.168.123.161 > /tmp/go2-pose.jsonl
```

程序读取 DDS domain 0 的 `rt/sportmodestate`。ROS 2 工具显示的话题名为
`/sportmodestate`，对应类型为 `unitree_go/msg/SportModeState`。
机载 Foxy 使用 Python 3.8，而现场已有的 `unitree_go` Python 扩展为
`cpython-310-aarch64`，C++ 订阅器直接使用 SDK2 消息类型。
JSON 的 `position_m` 为位置，`rpy_rad` 为 IMU 姿态，
`quaternion_wxyz` 为四元数，`source_stamp_*` 保留固件时间戳。
`pc_receive_monotonic_s` 在 SSH 模式下属于机载电脑的单调时钟。
核对序号和源时间戳持续更新、数值有限及 `error_code`，再评估数据是否适合后续接入。
Ctrl+C 结束接收，机载订阅器随 SSH 输入关闭而退出。

当前代码已通过笔记本编译、回环 DDS 样本和 SSH 脚本流程检查。
用户随后确认机载 C++ 程序已就绪，`go2_pose_ssh.py run` 已成功输出位姿。
高层控制使用机载 ObstaclesAvoidClient，真实避障效果仍需现场验收。

### 3.6 本机 NavGPT 接入 SSH 位姿和高层控制

当前 `configs/experiments/go2.yaml` 使用 `robot.transport: ssh`。
机器人 HTTP 服务、Planner 和 VLA 均在笔记本运行，机载复用现有 C++ 位姿订阅器。
用户已验证 `go2_pose_ssh.py run` 能返回官方位姿。NavGPT 的 SSH 适配器直接读取
相同程序的 JSON 流，复用已有的 SDK 局部里程计、连续性检查和闭环控制器。

```text
笔记本 Planner → 本机 HTTP :9300 → Controller → SSH → 机载 ObstaclesAvoidClient
                                      ↑                  rt/api/obstacles_avoid/request
                                      │                  rt/api/obstacles_avoid/response
                         SSH JSON ← 机载 br0 上的既有 C++ 位姿订阅器
笔记本 VLA :28473 ← 本机机器人服务
```

配置中 `robot.network_interface: br0` 是远端位姿程序使用的接口。
当前有线接法下，笔记本 `enx607d09ccd521` 获取 `192.168.100.102/24`，
实测可直接访问机载 `192.168.100.100`，`robot.ssh.host` 使用
`unitree@192.168.100.100`。接线方式与实际地址、路由需一起核对。`pose_command` 默认
`~/.cache/navgpt-go2-pose/build/go2_pose`。后台状态流、控制流和校时流复用同一条 SSH 连接。
启动 SSH 相机时会为 RGB-D 传输单独建立连接并认证。终端启动可输入密码，使用密钥的无交互服务可设置
`robot.ssh.batch_mode: true`。认证凭据由 SSH 管理。

本体网线接入后，在笔记本检查有线网卡及到机载主机的路由。

```bash
ip -br -4 addr
ip route get 192.168.100.100
ssh unitree@192.168.100.100 'hostname; uname -m'
```

当前到 `.100.100` 的路由显示有线网卡和源地址 `.100.102`。
如果接入的是 `192.168.123.0/24` 内部网络，再给笔记本配置该网段的空闲地址，
验证机载 `.123.18` 后更新 `robot.ssh.host`。现场内部邻居 `.123.161` 的
SSH 服务、账户和程序路径需分别核实。位姿程序实际运行在名为 `ubuntu` 的
机载电脑上，该电脑同时具有 `br0` 和 `wlan0` 两个地址。

#### 只读取位姿

在笔记本仓库目录运行以下命令，结束时按 Ctrl+C。
此模式使用机载 Python 标准库采样时钟和现有 C++ 位姿程序。

```bash
.envs/go2/bin/python -m navgpt.robot \
  --config configs/experiments/go2.yaml --feedback-only
```

输出的 `state` 是本机时间域内的 SDK 状态，`pose` 是启动局部坐标系中的
`x/y/yaw`，可以供 NavGPT 地点与路径逻辑使用。机载源时间戳先映射到机载接收时钟，
再通过 SSH 往返采样的保守时间界映射到笔记本。`clock_error_s` 包含源延迟界和
时钟采样往返时延。映射每秒更新，`robot.ssh.clock_drift_ppm` 为两端相对时钟速率差的假设上界，
默认 1000 ppm，当前现场配置为 50000 ppm，校准间隙的漂移也计入误差。校准下界调整后与已交付时间重叠的
样本会跳过，保持里程计时间递增。旧样本、乱序、非有限值和断流会使数据失效。
`--feedback-only` 模式的 `remote_ready` 为 false，表示该会话只提供状态。

本次有线现场检查已通过 `192.168.100.100` 完成 SSH 登录，机载 C++ 位姿程序
可执行。本机只读适配器连续记录 41.5 秒、828 行有效原始状态，跨越多次校准，
期间没有适配器错误，固件状态的 `error_code` 持续为 100。
`SDKOdometry` 根据样本时间、数值和连续性生成局部位姿，原始状态码仍可从
`state.error_code` 读取。运动控制和停稳确认按 `robot.sdk_ready_status_codes` 检查状态码。
当前 Go2 配置为 `[0, 100]`，其中 100 按用户确认的本机固件语义表示“灵动”待机。
其他配置省略该项时维持只接受 0 的行为。

#### 高层控制所需的机载 SDK 环境

高层控制由笔记本经 SSH 启动临时 Python 会话，使用官方
`unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client.ObstaclesAvoidClient`。
当前机载解释器为 `~/miniconda3/envs/go2/bin/python`，
该环境已安装 Unitree SDK2 Python、CycloneDDS 和 NumPy。
会话在配置的 `robot.network_interface` 上初始化 DDS domain 0，
并创建 ObstaclesAvoidClient，设置 `rpc_timeout_s`，调用 `Init()`。
正常启动 robot 服务时先调用 `SwitchSet(True)` 开启避障，再用 `SwitchGet()`
确认已开启；任一步失败都会阻止启动。启动不会发送速度或接管 API 命令源。
`--check-ssh` 仍只用 `SwitchGet()` 验证服务响应，不修改避障开关。
`SwitchGet()` 遇到 SDK RPC 超时（3104）时最多额外重试 2 次，共查询 3 次；
成功取得布尔状态后继续原流程。其他错误或无效状态立即报错，持续超时仍阻止运动。
每次查询沿用 `rpc_timeout_s`，不重试开关写入、控制权申请或速度发送；
SSH 启动和运动请求的外层等待预算包含这些查询重试。

每段运动开始时确认避障开关开启，再用 `UseRemoteCommandFromApi(True)` 接管命令源，
并以 `ObstaclesAvoidClient.Move(vx, vy, yaw)` 发送速度。`navigate_relative` 的可选参数
`lateral_m` 支持保持朝向的纯横移，左正右负，转角和前进距离都须为 0。
当前 `go2.yaml` 的横移上限为 2 米和 0.50 米/秒。控制器通过里程计核对横向位移和朝向。
`distance_m` 为负时只允许 `turn_deg=0`，按当前朝向直线后退。授权条件为本会话连续历史路径
在当前后退轴左右各 30° 的扇形内覆盖所请求的后退投影距离；原地转向样本不再仅因历史朝向
变化而清除空间覆盖。检查仍不能跨越里程计断点或坐标系，历史距离不足或路径超出扇形时拒绝。
倒退速度绝对值最多 0.30 米/秒，执行期间仍核对当前朝向、横向偏移及新鲜反馈。
该规则是历史空间覆盖判断，不代表有后向实时障碍检测。
停车发送零速度，再用 `UseRemoteCommandFromApi(False)` 交还遥控权。SDK Move 使用无响应请求，
返回 0 只确认发送成功，实际位移和停稳仍由连续位姿、速度反馈判定。
当前配置把速度反馈停稳确认延后至任务结束。任务中 `stop_command_sent=true` 且
`stop_confirmed=null` 表示停车命令已发送，尚未确认停稳。

机器人执行层控制器为 `navgpt/robot/go2.py` 中的 `Controller`：上接 Robot HTTP/MCP
运动工具，下接本机或 SSH 的 Unitree 避障 SDK。前进、后退和横移使用
`no_progress_command_count: 10` 替代原来的 8 秒平移无进展计时。
检测器位于 `navgpt/robot/progress.py`，将新鲜 SDK 样本与采集前已发送的相似指令配对，
同一样本不重复计数。指令各分量允许 `no_progress_command_tolerance: 0.05` 的绝对变化
或 15% 的相对变化，明显改变指令、恢复实际位移或反馈暂停后重新计数。
连续 10 个配对样本的 SDK 平面速度不超过 `no_progress_speed_epsilon_mps: 0.02` 时
触发无进展；若瞬时速度有抖动，同一个 10 样本窗口的净里程计速度也接近零、且位移范围
不超过 `progress_epsilon: 0.03` 米，同样触发。触发后停车确认、返回 `stalled=true`，任务保留。
仅发送了 10 次但没有对应的新鲜反馈不会触发此判定；过期反馈仍走原有停车等待逻辑。
旧参数 `no_progress_timeout_s` 已移除，配置校验会提示迁移。
原地转向仍使用 `turn_no_progress_timeout_s` 和角度进展判断，整个动作仍受 `action_timeout_s` 限制。
机载断流、命令超时和人工接管时由会话请求停车，SDK 调用本身受 RPC 超时约束。

`robot.ssh.python` 指向机载 SDK 解释器。需要额外 SDK 环境变量时，
通过 `robot.ssh.sdk_setup` 列出加载脚本，默认空列表。

`robot.require_remote_feedback` 配置遥控反馈是否为运动前置条件。
当前真机配置和示例配置均为 `false`，SDK 初始化、状态与图像就绪后，
缺少遥控样本也可以进入控制流程。设为 `true` 时，
新鲜遥控反馈为必需条件，超龄会拒绝或停止运动。
收到遥控摇杆或按键接管输入后仍暂停自主导航并请求停车。
旧配置省略此项时沿用要求遥控反馈的行为。

`/health` 的 `remote_ready` 报告实际遥控反馈，
`control_ready` 报告 SDK 控制会话与配置策略是否就绪，
Planner 预检和运动控制使用 `control_ready`。
全局深度有效比例门槛及其 `min_depth_coverage` 配置键已删除。
平地前向几何净空可通过 `robot.forward_clearance` 启用，标定和覆盖范围见
[Go2 净空与停止](GO2.md#停止输出与验证)。`retrace_segment_max_m` 限制返程每个短直段选点覆盖的记录路径长度。
选点保留明显拐弯，运动期间检查实际位置是否偏离记录路线。

在笔记本检查机载 SDK 环境、状态与控制服务：

```bash
.envs/go2/bin/python -m navgpt.robot \
  --config configs/experiments/go2.yaml --check-ssh
```

检查模式只查询避障开关，结束时关闭会话。
机载 SDK 依赖缺失或开关查询失败时直接报告启动错误。

早期机载 SportClient 版本查询通过，当时联合检查中 `remote_ready=false`、
`control_ready=true`，相机/位姿配对误差约 41–49 毫秒。
未配置 `robot.forward_clearance` 时，前向运动使用 RGB-D 的采样时间、连续位姿和 SDK 状态检查数据时效和控制反馈。
末次无运动重连被机载 SSH 关闭，尚未重新完成整套实机检查，前进指令仍等待用户同意。

#### 完整机器人服务

机器人服务支持 `robot.camera.transport: local` 和 `ssh`，省略时使用本机 USB。
当前 Go2 配置使用 `ssh`，机载 C++ 程序采集对齐的 RGB8 和原始 Z16，
通过独立 SSH 连接上的无损 zlib 二进制流回传笔记本，减少大帧对校时和控制反馈的排队影响。接收端按深度比例换算为米，
复用 SSH 时钟校准，并检查源采样年龄、双流时间差、序号和流完整性。
`robot.camera.stream_fps` 设置 SSH 回传上限，`robot.camera.fps` 设置 D455 采集帧率。
启用回传限速后，笔记本收完一帧才请求下一帧。机载程序等到发送时隙，
丢弃相机缓冲中的旧帧，再取新帧做对齐和压缩。实际回传帧率由链路和限速共同决定。
启用该项前需部署下方的新版机载程序，再用同一份配置重启机器人服务。
短暂缺帧或数据超龄时，运动会先停车，再等待停稳后采集的合格深度帧。
运动中的等待计入当前动作时限，观察和启动检查使用 `robot.frame_timeout_s`。
相机进程退出或流完整性错误仍会报告采集故障。
`robot.camera` 下的外参和流规格需按实际安装标定。

机载需要 RealSense C++ 开发库、zlib、CMake 和 C++17 编译器。
在笔记本仓库根目录部署相机采集程序：

```bash
ssh unitree@192.168.100.100 'mkdir -p ~/.cache/navgpt-go2-camera/source'
scp scripts/go2_camera/CMakeLists.txt scripts/go2_camera/go2_camera.cpp \
  unitree@192.168.100.100:.cache/navgpt-go2-camera/source/
ssh unitree@192.168.100.100 \
  'cmake -S ~/.cache/navgpt-go2-camera/source -B ~/.cache/navgpt-go2-camera/build && cmake --build ~/.cache/navgpt-go2-camera/build -j2'
```

相机程序默认路径为 `~/.cache/navgpt-go2-camera/build/go2_camera`，
可通过 `robot.camera.command` 修改。只读双流与位姿检查使用以下入口，
该入口复用反馈会话，支持终端密码认证：

```bash
.envs/go2/bin/python -m navgpt.robot --config configs/experiments/go2.yaml --check-rgbd
```

检查输出包含 `rgbd_age_s`、`camera_error`、原始 `state.error_code`、
`sdk_status_ready`、`pose_pair_ready` 和配对误差上界 `pose_pair_max_error_s`。
相机启动时允许最多 5 秒双流时间同步预热。检查结束用 Ctrl+C 关闭相机与位姿订阅器。

2026-11-28 现场已经构建并运行机载相机程序，笔记本正常接收真实 RGB8/Z16。
初次连续采集暴露了时间配对中重复累计 SSH 时钟不确定度的问题。
当前相机和 SDK 位姿分别保留机载采样时间，并用每次 SSH 会话独立的时钟标识关联。
二者在同一个机载单调时钟域内配对，共同的 SSH 时钟偏差从相对时间差中抵消，
双流各自的源时间误差与邻近位姿采样间隔仍计入 0.10 秒配对上限。
本机时间域仍用于数据新鲜度、停稳和超时判断，SSH 时钟误差仍计入这些映射。
外部里程计及本机相机继续使用本机时间域配对，跨会话机载样本不混配。
只读状态采样持续返回 `error_code: 100`，按用户确认的固件语义作为配置允许的待机状态。
修正后只读检查连续覆盖约 76.6 秒、2103 帧，1505 次有效配对检查全部通过。
随后输出数值的检查中，配对误差上界为 41–53 毫秒，`sdk_status_ready` 为 true，
相机与 SDK 没有报告错误。真实运动和遥控接管仍需独立验收。

本机 RGB-D 和机载 SDK 控制环境就绪后，在笔记本启动服务。

```bash
.envs/go2/bin/python -m navgpt.robot --config configs/experiments/go2.yaml
```

Planner 使用本机 `http://127.0.0.1:9300`，VLA 使用本机
`http://127.0.0.1:28473`。`configs/paths.yaml` 填写笔记本的 Python 和模型路径。
状态可通过 `curl --noproxy '*' http://127.0.0.1:9300/health` 查看，
其中 `transport` 为 `ssh`，`sdk_error` 提供 SSH 适配器的失效原因。
完成 RGB-D、控制就绪、时间配对及第 4.5 节 VLA 验收后，再进行 Planner 预检。
机器人服务的退出清理会请求停车，纯状态检查使用前述检查模式。

## 4. VLA 环境

### 4.1 安装

当前 `requirements-vla.txt` 锁定 Torch `2.7.1+cu128`、TorchVision
`0.22.1+cu128` 和 Transformers `5.18.0`。以下流程以该依赖文件为准；
README 中旧的 CUDA 12.4 安装示例与当前文件的 Torch 版本不同，不应混装。
主机需具备与所选 PyTorch CUDA wheel 兼容的 NVIDIA 驱动和足够显存。

```bash
python3.11 -m venv .envs/vla
.envs/vla/bin/python -m pip install --upgrade pip
.envs/vla/bin/python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.envs/vla/bin/python -m pip install -r requirements-vla.txt
.envs/vla/bin/python -m pip install --no-deps --editable .
.envs/vla/bin/python -m pip check
.envs/vla/bin/python -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())'
```

FlashAttention 不是此安装流程的必需项；未安装时沿用代码提供的 SDPA 路径。
需要其他 CUDA 版本时，应先统一调整 Torch、TorchVision 和依赖文件，而不是
先安装一个版本再被 `requirements-vla.txt` 覆盖。

### 4.2 权重与路径

准备完整的 NavGPT3-4B 或 NavGPT3-8B 权重目录，下载和文件完整性说明见
[HUGGING_FACE.md](HUGGING_FACE.md)。保留模型分片、tokenizer、processor 和
配置文件。编辑已有 `configs/paths.yaml`，合并以下条目，不覆盖其中已有设置：

```yaml
python:
  robot: /home/ys/code/NavGPT-3/.envs/go2/bin/python
  vla: /home/ys/code/NavGPT-3/.envs/vla/bin/python
checkpoints:
  navgpt3-4b: /实际模型目录/NavGPT3-4B
  navgpt3-8b: /实际模型目录/NavGPT3-8B
```

不同主机上的绝对路径按各自主机调整，解释器路径不会让 `launch` 自动远程登录。
如需单独启动 VLA，在现场实验文件中增加：

```yaml
vla:
  url: http://127.0.0.1:28473
  checkpoint: navgpt3-4b
  view_num: 1
  visual_token_budget: 3072
  frame_cache: precompute
```

然后使用 VLA 环境启动：

```bash
.envs/vla/bin/python -m navgpt.vla --config configs/experiments/go2.yaml --gpu 0
curl --noproxy '*' http://127.0.0.1:28473/info
```

启用 `robot.vla_enabled: true` 后，Go2 指令工具通过 `/predict` 获取原始航点
并由自己的控制器执行限长前缀。`navgpt launch` 可自动启动或复用同主机的一个
VLA 服务；旧 `/act` 的 Habitat `TELEPORT` 接口保留给仿真，Go2 不使用它。

### 4.3 单前向 VLA 服务配置

现在可以在实验 YAML 中通过 `vla.view_num: 1` 配置单前向服务；省略时仍为
四视角。HTTP 服务支持 `1` 和 `4`，启动时将同一配置传给 agent，客户端的
`/act` 和历史 `/observe` 也使用同一视角数量，预检和服务复用会校验一致性。
[go2.example.yaml](../configs/experiments/go2.example.yaml) 已显式设为 `1`。

```yaml
vla:
  url: http://127.0.0.1:28473
  checkpoint: navgpt3-4b
  view_num: 1
  # 可省略，单视角默认就是下面两个值：
  camera_weights: [1.0]
  camera_names: [Front View]
```

`camera_names` 是模型提示词中的名称，不是 HTTP 图像字段名称；单视角请求字段
始终为 `rgb_front`。两个可选列表的长度必须等于 `view_num`；权重必须为正有限数。
修改配置后重启 VLA 服务，查看 `/info` 中 `view_num: 1`、`view_names: ["front"]`
以及实际名称和 token 权重。不能让单视角客户端连到四视角服务。

在 Planner 环境通过客户端进行独立服务调用：

```python
import base64
from navgpt.planner.tools.vla_client import NavGPTVLAClient

vla = NavGPTVLAClient("http://127.0.0.1:28473", view_num=1)
print(vla.info())
vla.reset()  # 每个新任务一次，清空视觉历史
with open("front.png", "rb") as image_file:
    front = base64.b64encode(image_file.read()).decode()

result = vla.act(
    views={"front": front},
    instruction="向前走，到门口停止。",
    episode_id="single-front-test",
    position=[0.0, 0.0, 0.0],       # 现有服务的 Habitat 位置字段，示例原点
    rotation_wxyz=[1.0, 0.0, 0.0, 0.0],
)
print(result["navigation"])        # 模型原始米制相对航点
# 可选：仅加入一帧历史，不推理；不要把同一帧重复 act 和 observe_history。
# vla.observe_history({"front": next_front})
```

单视角客户端发送 `view_num: 1` 和 `rgb_front`，不发送侧后图，不复制或补空图。
HTTP `/observe` 只要求同样的图像字段；`/act` 仍需要 `text`、`global_gps`、
WXYZ 顺序的 `global_compass` 和 `is_stuck`。服务会在修改历史前检查图像及
视角是否匹配，无效请求返回 JSON 错误和 HTTP 400。`/reset` 清空单路历史。
四视角服务继续接受原有不带 `view_num` 的前/右/后/左请求。

服务支持上述单/四视角输入协议。底层 `NavGPTVLA` 还提供 8 视角默认配置，
本次不把 8 视角扩展到 HTTP。真实相机上的单前向导航效果仍需场景验收；默认尺度和
`/act` 的动作转换仍使用 `habitat_nav`，不能直接作为已标定的 Go2 控制输出。
Go2 启用 VLA 后额外注册 `navigate_by_instruction`，使用独立 `/predict` 桥接，
不会执行 `/act` 的 teleport 动作。上面的客户端示例只用于旧推理接口的单视角
输入验证；真实 Go2 指令执行由机器人服务管理任务和参考位姿。仿真任务配置 `view_num: 1` 后，客户端只给 VLA 传前图，Planner 的观察
工具和仿真相机布局仍保留原有行为。

### 4.4 每次 VLA 推理前扫描四面是否可行

可以作为后续四视角真机适配的实验方案，但当前尚未实现这条控制链路，不能
直接把扫描结果传给原来的 `navigate_by_instruction()`。需要处理以下事项：

1. 扫描在一个位置依次采图，采集时刻不同，机体旋转还会使有安装偏移的相机
   光心发生位置变化。机器人和相机存在转向误差，动态场景与同时刻四相机输入
   也不同；应保留每张图的真实时间、朝向和位姿上下文，验证模型适应性。
2. 当前扫描按 `scan_surroundings(turn_deg)` 连续转动，不保证采到四个正交方向。
   四视角适配需依据每帧实测朝向选择图像，并按模型要求的 **前、右、后、左** 排列，
   检查实际朝向误差；恢复入口朝向后还应重取前图，减少前图过旧的问题。
3. 全部四帧成功采集、机器人恢复入口朝向并确认停稳后，才可把这一组作为
   一次推理的输入。缺帧、中断、超时或朝向恢复失败时丢弃该组，不用旧扫描、
   空图或复制前图补齐；前、右、后、左的名称相对于这次扫描的入口朝向。
4. 需要新增真实的推理到控制适配：将原始短程航点按 Go2 的米/弧度和连续
   里程计参考系转换，处理不能直接执行的侧向/后向预测，执行短前缀后停车再
   观察。不能使用 Habitat 坐标变换或执行 teleport。
5. 明确各扫描帧的时间关系和过期阈值。当前已提供带误差界限的 `paired_pose`，
   单前向桥接也已绑定参考图像/位姿并在推理期间停稳；四帧扫描到 VLA 的自动
   交接仍未实现，每次完整扫描的额外延迟和模型适应性也需验证。

当前 VLA 使用单前图，不自动扫描。Planner 可显式扫描后直接选择基础/相对
动作，也可将剩余路线交给单前向指令工具；没有训练新模型。

### 4.5 启用 VLA 前的模型验收

4B 模型目录继续只配置在 `configs/paths.yaml`，当前笔记本使用以下路径：

```yaml
checkpoints:
  navgpt3-4b: /home/ys/model/NavGPT3-4B
```

`go2.yaml` 保持 `vla.checkpoint: navgpt3-4b` 和 `view_num: 1`，不用另填模型目录。
首先检查权重分片、action head、processor 和 tokenizer 资产：

```bash
.envs/planner/bin/navgpt check-checkpoint --config configs/experiments/go2.yaml
```

随后启动 VLA 服务，在其运行期间执行验收。复制
[场景样例](../configs/go2_vla_acceptance.example.yaml)，填写 D455 的连续真实前图及
指令，并按场景实测确定第二个累计航点的 x/y/yaw 合理区间：米、米、弧度，
x 前、y 左、yaw 逆时针为正。图像路径相对场景 YAML，每个场景至少两帧，分别
覆盖前进、左转、右转和到达后停止。不要用同一图复制成多路输入，也不要仅凭
图像尺寸或 `view_num=1` 判定权重已支持单前向。

```bash
.envs/planner/bin/navgpt accept-go2-vla \
  --config configs/experiments/go2.yaml \
  --cases configs/go2_vla_acceptance.yaml \
  --output outputs/go2_vla_acceptance.json
.envs/planner/bin/navgpt preflight --config configs/experiments/go2.yaml
```

验收只调用 VLA 服务的 `/info` 和 `/acceptance`，不调用机器人控制接口，不需要
Go2 服务已经启动。服务实际运行当前加载权重的预处理、单路历史与 action head，
检查八个有限航点、连续历史长度、方向/停止语义及标定后的航点区间。最后清空
验收历史，避免混入任务。失败会保存逐场景原因，并撤销此前通过状态。

通过状态绑定当前 VLA 进程实例和 `robot.vla_waypoint_scale`；服务重启后重新验收，
尺度改变后也重新验收。JSON 报告用于复查，不作为绕过重新验收的凭据。
`/info` 返回实际 `model_path`、权重检查和验收结果，Go2 预检及每次 VLA 工具调用
都会核对路径与当前配置。远程部署的 Planner 配置应指向 VLA 主机实际加载的目录。
未通过时预检拒绝开始 VLA 任务，Go2 VLA 服务的 `/predict` 也拒绝返回预测。

有活动预测任务时禁止重新验收，以免破坏视觉历史。建议单独启动 VLA、完成验收，
再启动 Go2/Planner；`launch` 可以复用已验收的同一服务。全新 `launch` 不会替你
自动通过场景验收；首次预检失败后若要保留它启动的服务，使用 `--keep-services`，
完成验收后运行任务。无 VLA 七工具模式不要求这些检查。

本次实际加载 `configs/paths.yaml` 指向的 NavGPT3-4B：权重检查通过，718 个张量、
2 个分片。使用仓库已有仿真前图连续推理两次，单路历史长度为 1、2，均输出八个
有限航点，报告位于 `outputs/go2_vla_4b_single_front_smoke.json`。这只证明真实权重
的单前向推理链路能运行；报告保留 `passed: false`，不会把仿真图烟测当作 D455
实景四类行为验收，也没有发送 Go2 运动命令。

## 5. 现场配置与可选 VLA 工具

```bash
cp configs/experiments/go2.example.yaml configs/experiments/go2.yaml
```

示例不是现场标定。填写网卡、真实状态话题、相机序列号、光学到机体外参、
速度/角速度和停止容差。仅在受控区域确认机体旋转净空后，设置
`rotation_clearance_confirmed: true`。运动尺寸由每次 `navigate_relative` 请求指定。

工具清单由平台及 `robot.vla_enabled` 自动生成，无需在样例中配置 `planner.tools`。
以下为启用 VLA 时的清单，关闭 VLA 时不包含 `navigate_by_instruction`：

```yaml
planner:
  tools:
    - observe_node
    - annotate_node
    - navigate_to_node
    - scan_surroundings
    - navigate_by_instruction
    - navigate_relative
    - cancel_motion
    - terminate_episode
```

| 工具 | 语义 |
| --- | --- |
| `observe_node()` | 列出会话内 odom 地点，不附图、不补拍 |
| `observe_node(place=0)` | 回看地点 0 的已有原图和采集信息，不移动 |
| `annotate_node(name, caption, place=None, clause=None)` | 为地点命名，内部保存返程锚点；只返回地点 ID、名称和标注状态 |
| `navigate_to_node(target)` | 按地点 ID、名称、坐标选点或已执行 VLA 关键帧沿历史路径导航，返回实际行走的坐标轨迹 |
| `scan_surroundings(turn_deg)` | Planner 指定扫描角度，左正右负，非零且绝对值不超过 360°；停在终点，不自动恢复朝向 |
| `navigate_by_instruction(instruction)` | 单前向推理、限长执行、停稳重新取图；停止建议由 Planner 判断 |
| `navigate_relative(turn_deg, distance_m)` | 转向后前进；新请求抢占旧动作，等待退出并确认停稳后从实际位姿执行 |
| `cancel_motion()` | 取消并确认停车，本任务不自动恢复 |
| `terminate_episode("here")` | 在当前位置停稳后结束 |

表中两个 `observe_node` 调用是同一个工具。整数 ID 在真机上表示会话内地点，
图像索引留作内部证据。标注默认复用 0.75 m 内的最近节点，否则创建语义节点；
也支持显式指定已有编号/坐标。
地点列表仅由 `observe_node()` 按需返回，观察、标注和运动结果不重复附带。
返程锚点保存在服务内部，不包含在标注工具返回值中。
抢占只中断当前动作，不撤销任务；被替换动作不会恢复。停车未确认时拒绝执行新动作。
导航不要求节点已命名，坐标只匹配已有地点；同名
选择当前最近者。VLA 返回的 `waypoints` 仅含实际执行过的反馈 pose，使用 `wp N`
返回，不引用尚未执行的预测航点。

路径来自所有运动的真实 odom 采样；节点连接重放保留拐角，最后到标注锚点也
经过 SDK 位姿闭环和 RGB-D 时效检查。超时或取消时报告实际进度。
无 SLAM 时可标注和返回，但没有地图校正漂移；frame/轨迹连续性失效或接管后
旧路径不可再导航。地点仅用于当前任务，重启清空。回看始终保留原采样信息，
不要求实时传感器有效；没有合适原图明确报告，不补拍。完整调用示例见
[GO2.md 的地点工具说明](GO2.md#地点标注与历史路径导航)。

基础动作使用与相对移动相同的控制器、数据时效检查和统一停止入口。
整批动作持有一个运动租约并共用 `action_timeout_s`；失败、取消或
动作 0 后立即停止后续动作。以 0 开头的请求不等待已有运动释放租约，可以
直接请求停止；停稳未确认时不把任务标成结束。它不通过固定等待时长估算位移。

`robot.vla_enabled: true` 要求上述十个工具；为 false 时去掉
`navigate_by_instruction`，保留九项且无需启动 VLA。地点标注和历史路径导航已注册，地图仍未注册。默认 `odometry_source: sdk` 自动接入 SDK 局部连续位姿。

## 6. 启动、预检和单次任务

2026-11-29 软件联调已通过真实 Codex Planner、MCP 子进程、Robot HTTP 和闭环控制器。
硬件层使用 FeedbackSDK 模拟，测试配置为七工具基础模式。Planner 实际调用
`自动首图 → navigate_relative(0, 0.10) → terminate_episode`，
任务正常结束并返回 `stop_confirmed=true`。
结果保存在 `outputs/go2_software_check/3ed5501b39434087b78ac822261ee2b5/`，
前端任务页、数据和相机接口均返回 200。
联调修复了正常结束期间心跳误判撤销的竞争，结束操作与心跳状态读取共用现有任务锁。

真实 NavGPT3-4B 权重在 CPU、`on_demand` 缓存模式下完成两帧连续前图推理，
耗时约 31.9 和 54.8 秒，历史帧数为 1、2，每次输出八个有限数值航点。
VLA HTTP 与控制器交接通过测试推理对象验证。此前重启向日葵后观察到
`cuInit=999` 且打开 `/dev/nvidia-uvm` 返回 `EIO`，当时 GPU 服务无法启动。

2026-11-29 宿主机重启后复测通过。NVIDIA 驱动 `580.159.03` 识别 GPU 0
（RTX 4090 Laptop GPU），`/dev/nvidiactl`、`/dev/nvidia0` 和 `/dev/nvidia-uvm`
均可打开，`cuInit(0)` 返回 `CUDA_SUCCESS`，Torch 在 GPU 上创建张量成功。
向日葵进程在复测时仍运行。此前 `EIO` 的触发原因尚未确认。
使用 `.envs/vla/bin/python` 启动真实 NavGPT3-4B 服务，`/info` 与 `/acceptance`
均返回 HTTP 200，两帧软件测试前图合计约 1.30 秒，每帧返回八个有限数值航点。
结果见 [GPU 烟测报告](../outputs/go2_software_check/3ed5501b39434087b78ac822261ee2b5/vla_gpu_smoke.json)。
Go2 实景四类行为验收仍待现场执行。

若错误复发，在运行 VLA 的宿主机终端执行以下检查。Codex 隔离终端的 `/dev`
可能屏蔽 NVIDIA 设备，此时 `nvidia-smi` 失败和 `cuInit=100` 反映该终端的设备可见性。

```bash
nvidia-smi
ls -l /dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm
.envs/vla/bin/python -c 'import ctypes; print(ctypes.CDLL("libcuda.so.1").cuInit(0))'
.envs/vla/bin/python -c 'import torch; print(torch.ones(1, device="cuda").item())'
```

若宿主机再次出现 `999` 且 UVM 打开返回 `EIO`，在重启前保留内核日志
`sudo journalctl -k -b --no-pager -g 'NVRM|Xid|UVM|RmInitAdapter'`，据此排查驱动故障。

### 6.1 本机环境检测结果（2026-11-25）

| 环境 | 实际使用的解释器 | 本次只读检查结果 |
| --- | --- | --- |
| Planner | `.envs/planner/bin/python` | MCP、Requests、YAML、Pillow、`openai_codex` 与 Codex runtime 导入成功，`navgpt --help` 正常；`uv pip check` 通过。 |
| Go2 | `.envs/go2/bin/python` | NumPy、YAML、Pillow、CycloneDDS、RealSense、Unitree SDK 和 Robot API 导入成功，服务 `--help` 正常。 |
| VLA | `.envs/vla-cu128/bin/python` | Torch `2.7.1+cu128`、Transformers `5.18.0`，CUDA 可用，识别 RTX 5090；模型 agent 导入及服务 `--help` 正常。 |

上表保留 11 月 25 日的检测结果。当前笔记本的 `configs/paths.yaml` 将 `python.vla`
指向 `.envs/vla/bin/python`，实测为 Torch `2.7.1+cu128`，4B 权重目录为
`/home/ys/model/NavGPT3-4B`。其他主机以各自 `configs/paths.yaml` 为准。

Planner/VLA 的现有环境不带 pip，可使用
`/home/ys/.local/bin/uv pip check --python .envs/planner/bin/python` 检查。
Go2/VLA 以 `--no-deps` 安装本项目，包元数据检查会报告缺少部分 Planner 依赖，
例如 MCP、Codex SDK、Requests；这些属于 Planner 进程，不要求补装进两个服务环境。
这不代表全依赖检查通过，实际服务入口和所需模块已分别检查。

本次 D455 枚举结果为 `[]`，未启动 Go2 服务、未确认 DDS/遥控反馈，也未发送运动命令。
`ens3` 存在且为 UP，只能证明网卡存在，不能证明 Go2 已连接。
Planner 后端登录与模型调用、NavGPT 服务内的实时 D455 双流、Go2 运动和 VLA 实景验收仍需现场测试。
已有 4B 单前图烟测见第 4.5 节，本次没有重新加载权重。

### 6.2 按需启动三个进程

以下从仓库根目录执行，无需激活环境。先选择第 7 节的七工具基础模式，或启用
VLA 的十工具模式；所有进程使用同一份实验配置。当前 `go2.yaml` 启用了 VLA，
不能直接当作七工具模式运行。基础模式跳过终端 V。

终端 V（仅 VLA 模式）：当前笔记本使用 GPU 0。

```bash
.envs/vla/bin/python -m navgpt.vla --config configs/experiments/go2.yaml --gpu 0
```

另一终端查询 `curl --noproxy '*' http://127.0.0.1:28473/info`，按第 4.5 节完成
真实图像模型验收后，保持此进程运行；重启 VLA 必须重新验收。


终端 A：SSH 模式在笔记本启动机器人服务，按第 3.6 节先确认实时 RGB-D 和远端
控制消息类型。DDS 模式在 Go2/D455 所在主机启动机器人服务。

```bash
.envs/go2/bin/python -m navgpt.robot --config configs/experiments/go2.yaml
```

在其他终端只读检查：

```bash
curl --noproxy '*' http://127.0.0.1:9300/health
.envs/planner/bin/navgpt preflight --config configs/experiments/go2.yaml
```

SDK、RGB-D 和控制会话 `control_ready` 应就绪。`odometry_ready` 为 false 时可以观察和回看，运动会
明确拒绝；需按 [GO2.md 的连续里程计输入约定](GO2.md#连续里程计输入不含-slam)
在 SDK 模式核对源时间戳及状态；外部模式接入真实位姿，不能循环重发静态
假位姿。生产者必须报告无效、真实采样时刻及
参考系变化。服务默认绑定本机；分机部署时设置可达的 `robot.url`，并使用受信任
控制网络。仅检查服务或配置不会自动移动机器人。

终端 B：准备好现场条件后执行一个任务。

```bash
.envs/planner/bin/navgpt run --config configs/experiments/go2.yaml
```

同主机也可使用 `navgpt launch --config ...`，通过 `python.robot` 启动一个
机器人服务并执行一个任务；启用 VLA 时还启动或复用一个单 GPU VLA 服务，
由 `python.vla` 指定解释器。远程 VLA 请单独启动。不要同时再手工启动第二个
进程争用 D455。
用 `--web-instruction` 启动时，同一任务窗口可逐条提交指令。每条指令结束并确认
停稳后，页面会继续接收指令，直到用户选择「结束会话」。取消或控制故障锁定后，
开始新任务前需检查现场并重启服务。
人工接管期间保留当前任务窗口和服务。停稳、松开遥控器后，在原页面提交新指令，
Planner 会从当前位置重新规划。
启动时已触发遥控接管也使用这一流程：首次提交指令后检查停稳和遥控器归零，
通过才启动 Planner；若尚未归零或停稳确认失败，页面显示恢复失败原因，保留指令
供重新提交，也可选择「结束会话」。其他启动故障（如校时、相机或 SDK 错误）仍会阻止启动。

遥控检测订阅 `robot.remote_topic`（默认 `rt/wirelesscontroller`）。任意摇杆超过
`remote_axis_deadzone`，或按键命中 `remote_takeover_key_mask`，立即停止自主导航、
请求发送零速度并交还遥控权。再次提交指令和确认停稳后才可恢复自主导航。
`require_remote_feedback: true` 时，`remote_max_age_s` 超龄或没有消息会拒绝运动。DDS 回调不等待运动租约或 VLA 推理。
需现场核对实际固件是否提供该话题、摇杆归一化范围、按键位和消息频率。
其他人工控制入口（例如上位机应用）应在接管前发送以下事件；本项目不能仅凭
没有遥控消息判定这些入口已经接管：

```bash
curl --noproxy '*' -X POST http://127.0.0.1:9300/call/go2__manual_takeover \
  -H 'Content-Type: application/json' \
  -d '{"inputs":{"source":"operator application"}}'
```

这是控制网络内的接管通知接口，不属于 Planner 工具，不要求任务租约。`/health`
和任务日志保留接管原因。Planner 在下一次心跳收到接管状态后结束本轮推理，
任务窗口继续更新观测。

任务输出位于 `output.dir/<run>/<task_id>/`，包括 `task.jsonl`、`result.json`
和可选图像证据。检查实际执行量、失败原因和 `stop_confirmed`，不使用仿真
SR/SPL。服务崩溃或控制链路丢失不能保证 Python 成功停车，现场保留人工急停。

前向图由运行器自动送入 Planner：启动、新用户消息、工具反馈及运动中持续采样均有当前图像。
运动工具复用动作后的前图；地点查询附带的历史图与当前图明确区分。图像带采样时间、
位姿配对信息和起点距离，正常自动送图不发停车命令，不等待下一帧。`observe_forward` 不再是 Go2 工具。
相机缺帧、源帧过期或观察请求暂时超时时，运行器确认原地停车并保持任务、心跳和观察重试。
观察接口在没有新鲜图像时仍返回动作完成及停车反馈，不附旧图；异步动作完成也不等待补拍图像。
缺图期间不接受排队等待执行的新运动。恢复后，由同一 Planner 会话根据新图和实测停点重新规划；
被中断动作不会自行续跑。单纯相机超时不调用 `terminate_episode`，不消耗连续导航失败次数；
用户取消、人工接管及无法确认停车仍按原规则处理。等待期间仍接受用户消息。
`observation_wait` 记录源帧年龄、接收年龄及丢帧原因，`observation_recovered` 记录恢复。
相机采集仍在独立线程运行，`robot.observation_hz: 1.0` 控制观察采样频率。
`robot.observation_min_interval_s: 3.0` 单独限制周期送图间隔；新完成或失败的动作反馈
绕过此间隔。Codex 每个模型响应间最多追加一条周期观察，等待模型完成文字或工具响应
再开放下一次周期投递，避免连续新帧反复打断同一次推理。停车且无新结果时不追加观察。
运动工具立即返回 `status=running` 和 `action_id`；实际位移、转角、停车及失败反馈随后
放在自动观测的 `actions` 中，按 ID 对应。已完成结果成功投递后不再重复发送；未投递结果
由运行器保留，即使已退出服务端最近动作列表也不会丢失。观察 JSON 仅保留精简的位姿、
图像配对、起点距离、停车及动作进展/失败信息；相机内外参、重复位姿和逐帧轨迹不送入模型，
完整采样及动作结果仍保留在原有日志中。Planner 可在动作执行时继续推理，并用新的
`navigate_relative` 抢占旧动作。其他运动工具不允许并发，不能把接收确认当成完成。
`navigate_to_node` 的完成结果额外保留压缩路线：`planned_trajectory` 是选定的计划路线，
`trajectory` 是本次实际走过的轨迹，`target_xy` 是目标，`next_waypoint` 是最后尝试的路点。
这两种轨迹分别表示计划和实测，不能用计划轨迹证明已经走过；它们随新增完成结果送达一次，
不在后续每帧重复携带。服务端动作日志仍保存未压缩的实测采样轨迹。
Codex 使用活动 turn 的 steer，Claude 使用多模态消息；兼容 API 在下一次 HTTP 推理时
取最新图，推理请求与异步运动重叠。采样频率不是推理完成频率，慢模型不积压图像队列。
Codex 的 `planner.codex_idle_timeout_s` 默认是 20 秒：无有效模型输出时中断旧 turn，
确认收到结束事件并确认机器人停稳后，在原 thread 中携带最新画面、位姿和最近实际动作结果
继续原任务，不重放已发出的工具调用。用量、审核元数据和持续送图不会重置静默计时。
运动和 MCP 调用使用工具时限；显式 sleep 按指定时长加静默窗口等待，上下文压缩单独等待
至少 180 秒。`planner.codex_recovery_max_retries: 5` 允许连续恢复五次，
`planner.codex_recovery_retry_delay_s: 1.0` 控制 1、2、4、8、16 秒的退避（上限 30 秒）。
用户等待期间不计时。旧 turn 无法确认结束、工具结果未知、机器人仍在运动、任务已撤销或
停车失败时不自动续跑；重试耗尽后退出，由任务驱动器执行停车清理。日志中的
`codex_idle_timeout`、`codex_recovery`、`codex_recovery_exhausted` 分别记录超时、恢复尝试和耗尽。
用户消息与自动观测在同一 turn 中共用投递锁，等待锁后自动观测合并到最新状态。
自动投递在等待 `steer` RPC 前预占响应名额，RPC 期间新到的模型完成通知不会被确认回包覆盖。
动作完成反馈仍可绕过周期送图门限，避免因等待下一次模型输出而滞留。
`codex_steer_started`、`codex_steer_ack`、`codex_steer_failed`、`codex_steer_cancelled`
记录来源、turn、观测/动作 ID 和 RPC 耗时；`codex_response_ready` 记录模型响应完成的序号。
`codex_steer_ack` 只表示 RPC 接受输入，不表示模型已经处理或输出；可用响应序号在 RPC
前后的变化识别状态切换。上述日志不保存图像正文或用户消息正文。
待送画面的队列容量为 1，`robot.observation_window_frames` 将服务端普通 RGB 缓存限制为
16 或 32 帧（默认 16）。相机仍只保存最新一组 RGB-D，里程计配对另有 4096 条样本。
起点、自动转弯节点和显式 `annotate_node` 的图像单独固定。自动转弯节点保留首次
匹配成功的位姿配对帧，重复经过不替换；没有匹配帧时不生成图像。显式标注仍可指定
新的地点参考帧。开启画面保存后，监控每秒尝试将这些帧归档为
`keyframe_<observation_id>.png`，失败后重试，已存文件跳过；显式标注也会立即尝试归档。
不再逐帧保存普通图像和模型请求中的普通图片。普通帧超窗即删除，结束时清理临时窗口；
任务会话关闭时删除实时预览缩略图。地点固定帧跨任务指令保留到机器人服务关闭，
已归档的地点帧和已有任务日志不自动删除。监控的 `has_image` 按服务端实际文件是否存在返回。
地点坐标、轨迹与 RGB 缓存分开：同一会话所有指令共用地点图、连续轨迹和坐标系，
节点 ID、名称、返程锚点及地点参考帧跨指令保留；新指令可沿历史路径导航到旧节点。
节点 0 和起点距离始终指向会话最初的起点。暂停和人工接管本身不使地图失效，
期间持续记录连续里程计；坐标系变化、里程计中断等实际错误仍使地图失效，恢复指令不会清除。
每轮的累计地图快照与关键帧保存在磁盘供前端回看。服务重启后不自动恢复磁盘地图，
不同会话的坐标不可混用。
兼容 API 的本地请求上下文由 `robot.planner_history_images: 4` 限制最近图片总数，
独立于服务端的 16/32 帧 RGB 缓存；工具请求/结果及文字历史保留，文字历史仍按上下文预算压缩。
Go2 示例配置将兼容 API 的 `planner.context_budget_tokens` 设为 24000；Codex 单独使用
`planner.codex_auto_compact_tokens: 96000` 设置 `model_auto_compact_token_limit`。
原生压缩后的摘要仍占用较多上下文，不能直接套用本地历史的低阈值，否则可能在少量新观察
后反复压缩。SDK 在同一会话内原生压缩历史，日志记录 `context_compaction_start`、
`context_compaction` 及本次压缩的 `duration_s`，便于区分压缩等待与运动停滞。
这不是 Codex/Claude 的逐张图片硬上限：SDK 内部历史由各自运行时管理，不能像兼容 API
的本地请求那样直接删除旧图。服务端删除普通帧也不表示能撤回模型服务已经接收的图像。
同步调用在运动结束后等待新帧；异步动作完成结果不等待补拍，运行器读取最新缓存并单独投递图像。
执行层在抢占、接管、结束时停车，运行器在等待用户回复前调用内部 `confirm_stop` 确认停稳；
这些操作不通过观察工具。配置启用的几何净空检查在前进控制循环中直接使用深度缓存，
不增加 Planner 查询往返，数据过时或净空未知时暂停/拒绝运动。结束时由 Planner 在 `terminate_episode` 中传入
`success`，原始 Planner 判定保存在 `result.json` 的 `stop.success`。每条指令结束后，
用户还需在对话区域选择成功或失败；只有 Planner 显式成功终止且用户核实成功，
最终评测才记为成功。核实后异步生成 `report-N.html` 和 `report-N.json`，包含任务
耗时、各类调用计时与次数、工具失败、无进展及 Planner token。
完整口径和文件结构见 [Go2 每条指令的评测与用户核实](GO2.md#每条指令的评测与用户核实)。

实时观测使用现有 `navgpt view`：打开首页并选择 Go2 任务，即可查看工具调用、
已访问节点/轨迹和每秒更新的前向画面。只读观测不发送控制指令或维持心跳。
启动方法、数据文件与旧任务兼容性见 [GO2.md 的实时观测界面](GO2.md#实时观测界面)。

### 6.3 Demo 测试命令

项目没有 `navgpt demo` 子命令。真机 demo 是一次 `navgpt run` 任务，完整工具验收
使用第 7 节。首次调试顺序为：完成第 5 节现场标定 → 第 6 节启动/预检 →
第 7.1–7.4 节逐项工具与保护验收 → 第 7.5 节 Planner/VLA 贯通。
仅运行第 6 节的一条任务不能代替第 7 节验收；无 VLA 模式跳过模型相关项目即可。

基础 demo：先生成独立配置，保留现场标定参数，不覆盖 `go2.yaml`：

```bash
.envs/planner/bin/python - <<'PYCFG'
from pathlib import Path
import yaml
p = Path("configs/experiments/go2.yaml")
cfg = yaml.safe_load(p.read_text())
cfg["name"] = "go2_demo_basic"
cfg["robot"]["vla_enabled"] = False
cfg["robot"]["instruction"] = (
    "取前图，将当前位置标为起点；前进0.20米，沿记录路径返回起点并结束。"
    "不扫描、不调用VLA；遇到异常立即停车。"
)
cfg["planner"]["tools"] = [t for t in cfg["planner"]["tools"] if t != "navigate_by_instruction"]
Path("configs/experiments/go2.demo.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
PYCFG
```

完成第 7 节基础验收后，结束直接工具会话、检查现场并重启服务。
终端 A 与 B 分别执行以下命令，勿与第 7.2 节的心跳会话同时占用机器人：

```bash
# 终端 A：若旧 Go2 服务仍在运行，先正常退出，确认停稳后再启动。
.envs/go2/bin/python -m navgpt.robot --config configs/experiments/go2.demo.yaml
```

```bash
# 终端 B：预检通过后，这条 run 会让 Planner 控制真机。
.envs/planner/bin/navgpt preflight --config configs/experiments/go2.demo.yaml
.envs/planner/bin/navgpt run --config configs/experiments/go2.demo.yaml
```

检查输出 `outputs/go2_demo_basic/<task_id>/task.jsonl`、`result.json`：
实际调用应完成观察、标注、短程前进、沿历史路径返回和结束，允许必要的额外观察；
独立尺量位移与返回误差，并确认最终停稳。Planner 可能调整调用顺序，精确的单工具
行为仍由第 7.3 节直接调用验证。任务结束或取消后，下一轮需检查现场并重启 Go2。

VLA demo：在一份独立配置中设 `robot.vla_enabled: true`、恢复十工具清单，
将 `robot.instruction` 改为“观察前方，调用 navigate_by_instruction 沿空通道短距离
前进；工具返回后观察并在当前位置结束，遇到异常立即停车”。按第 6.2 节启动 VLA、
按第 4.5 节完成模型验收，再以这份配置重启 Go2，依次运行 `preflight` 和 `run`。
验收要求见第 7.5 节；日志须有真实 VLA 调用和执行反馈，不能以 Planner 改用相对
移动作为 VLA demo 通过。当前 VLA 为单前向输入，demo 不会自动四面扫描。

同主机也可用下列命令代替手动启动 Go2 与 `run`（二选一）：

```bash
.envs/planner/bin/navgpt launch --config configs/experiments/go2.demo.yaml
```

Go2 `launch` 不接受 `--gpus` 或 `--episodes`。VLA 自动启动的 GPU 在实验配置顶层
用 `gpus: [4]` 指定；第一次现场调试优先手动启动已验收的 VLA，方便保留日志及实例。
`launch` 不能绕过 VLA 模型验收。

## 7. 真机验收

按下面顺序执行，前一步不通过就停止。基础验收先设 `robot.vla_enabled: false`，
并从 `planner.tools` 去掉 `navigate_by_instruction`；其余参数使用已标定值。

### 7.1 准备与只读检查

1. 选择平坦、前方及旋转范围均已确认净空的受控区域，确认人工急停可用。
   核对相机外参、通道尺寸、源时间延迟上界和低速限值；确认旋转净空后设置
   `rotation_clearance_confirmed: true`。预先记录本次实际距离、角度及返回位置的
   允许误差，使用地面标记、尺量和朝向标记独立核验，不只相信 odom 自报到达。
   地点沿用仿真的关键位置逻辑：保留起点，行进至少 1 m 后方向变化达到 45°
   可触发转弯建点；直路和原地旋转不建点。语义地标通过 `annotate_node` 创建，
   0.75 m 内复用已有节点。短程测试中靠得很近的两个标记可能共用一个地点。先按机器人既有方式准备站立/高层运动，遥控归零后再启动服务。
2. 按第 6 节启动 Go2 服务并运行预检。`sdk_ready`、`rgbd_ready`、
   `odometry_ready`、`control_ready` 必须为 true，源年龄在 `[0,max_age_s]` 内，
   无 `sensor_error`，服务尚未被任务占用；基础模式工具数量为 9。
   预检对 odom 缺失仅给警告，验收时仍必须将其视为未通过。

### 7.2 建立工具验收会话

在 Planner 环境打开 Python 控制台，粘贴以下代码。它只认领任务并维持心跳，
不会自动移动；后续逐条输入工具调用。响应和已有 RGB 图保存到输出目录，
相机仍由 Go2 服务独占，不另开采集进程。

```bash
.envs/planner/bin/python
```

```python
import base64, json, threading, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from navgpt.settings import load

cfg = load("configs/experiments/go2.yaml").run_config()
task_id = uuid.uuid4().hex
root = Path(cfg.output_root) / "go2_acceptance" / task_id
root.mkdir(parents=True)
(root / "go2.yaml").write_text(Path("configs/experiments/go2.yaml").read_text())
quit_heartbeat = threading.Event()
log_lock = threading.Lock()
pool = ThreadPoolExecutor(max_workers=1)

def rpc(tool, **inputs):
    response = requests.post(cfg.env_url.rstrip("/") + "/call/go2__" + tool,
        json={"inputs": dict(inputs, task_id=task_id)},
        proxies={"http": "", "https": ""}, timeout=300)
    response.raise_for_status()
    return response.json()["outputs"]

def call(tool, **inputs):
    out = rpc(tool, **inputs)
    with log_lock:
        with (root / "calls.jsonl").open("a") as log:
            log.write(json.dumps({"tool": tool, "inputs": inputs, "outputs": out}, ensure_ascii=False) + "\n")
        for image in [out, out.get("observation", {})] + out.get("frames", []):
            if image.get("rgb"):
                (root / f"front_{image['observation_id']}.png").write_bytes(base64.b64decode(image["rgb"]))
    print({k: out[k] for k in ("status", "reason", "arrived", "stop_confirmed", "ended", "recorded_place", "takeover_reason") if k in out})
    return out

def heartbeat():
    while not quit_heartbeat.wait(1):
        try:
            rpc("heartbeat")
        except requests.RequestException:
            return  # 机器人端按心跳超时处理，不尝试自动续跑。

r = call("begin_task")
threading.Thread(target=heartbeat, daemon=True).start()
print(root)
```

每次调用写成 `r = call(...)`，避免控制台直接打印整张图的编码。结束会话时调用
`r = call("terminate_episode", where="here")`，确认停止后执行
`quit_heartbeat.set()`。任务结束、取消或故障锁定后，需检查现场、重启
Go2 服务并重新建立会话。人工接管后，任务窗口会调用 `resume_task`，
使用原 `task_id` 和新的 `new_task_id` 恢复自主导航。直接调用 API 时，
恢复成功后使用新 ID 发送心跳和工具请求。

### 7.3 基础工具与地点返回

下表调用逐条执行，移动前确认对应区域净空。表中的 0.10/0.20 m 和 10°/90°
仅为短程试验值。不同语义节点需要相距超过 0.75 m；场地不足时可验证同一节点
的标注与返回，但不能声称通过不同节点间的导航验收，也不能为通过而放宽到达/停止阈值。

| 顺序 | 控制台调用或操作 | 通过条件 |
| --- | --- | --- |
| 1 | `r = call("planner_observation")`（内部送图接口，非 Planner 工具） | 前图方向正确，图像/位姿配对状态明确；内部读取缓存不停车、不等下一帧，时效正常。 |
| 2 | `r = call("navigate_relative", turn_deg=0, distance_m=0.10)`，再调用 `turn_deg=10, distance_m=0` | 尺量前进方向/距离、左转符号及角度正确；odom 连续，实际误差在预定范围内，两次均确认停止。 |
| 3 | 运动执行中并发请求新的 `navigate_relative` | 旧动作返回取消，新动作确认停车后从实际位姿执行；旧动作不恢复。 |
| 4 | `r = call("scan_surroundings", turn_deg=90)` | 连续左转到指定角度并停在终点朝向，实际转动与图像方向一致，确认停稳；异步模式期间自动送图，同步模式附起点和终点图。 |
| 5 | `r = call("planner_observation")`（内部送图接口，非 Planner 工具），随后 `r = call("annotate_node", name="验收起点", caption="地面标记", clause=1)` | 记录返回的整数地点编号；返回值仅含地点 ID、名称和状态；锚点内部保存为当前实测位置。 |
| 6 | 在已确认净空的区域依次调用 `navigate_relative`：`turn_deg=0, distance_m=0.80`，以及 `turn_deg=90, distance_m=0.80` | 实际走出 L 形路线；在末端标注“验收终点”，编号必须与起点不同。 |
| 7 | `r = call("navigate_to_node", target="验收起点")`，随后按终点编号再次调用 | 实际经过原拐角，无切角；分别到标注锚点，`arrived` 和 `stop_confirmed` 均为 true。尺量返回误差满足预定标准。 |
| 8 | `r = call("observe_node")`，再按起点编号调用 `observe_node(place=编号)` | 列表不带图，地点编号稳定；回看为原始图像与采样信息，不移动、不拍新图。 |

### 7.4 停止与故障保护

这些项目在受控净空区域逐项做；每个撤销/故障项目后按 7.2 节重建会话。
需要保持动作未结束时，可在控制台启动
`future = pool.submit(call, "navigate_relative", turn_deg=360, distance_m=0)`，
该转动只用于留出触发时间，仍须确认完整旋转净空。触发后用
`r = future.result()` 读取实际运动结果，不主动恢复原朝向。

| 项目 | 操作 | 通过条件 |
| --- | --- | --- |
| 取消 | 在上述转动中调用 `r = call("cancel_motion")`，停稳后再次请求移动。 | 转动停止且确认停稳；后续请求无位移，不自动恢复朝向。 |
| 人工接管 | 在转动中操作实际遥控器的接管按键或摇杆，再归零。 | 停止并记录 `takeover_reason`；归零、心跳恢复、再次请求移动都不续跑。 |
| 心跳超时 | 在转动中执行 `quit_heartbeat.set()`，Go2 服务与 DDS 保持运行。 | 超过 `heartbeat_timeout_s` 后按控制周期进入停车，确认停稳并撤销任务。 |
| 相机失效 | 在转动中断开 D455 数据连接，保留 Go2 服务和 DDS。 | 数据失效/超龄后确认停稳，任务保持等待；恢复采集和新鲜图像后由 Planner 重规划，旧动作不自行续跑。 |
| 停止未确认 | 机器人已经实际静止后，短暂中断 DDS 链路、保持 HTTP 可达，再请求 `terminate_episode`。 | 返回 `stop_unconfirmed`、`stop_confirmed=false`、`ended=false`，服务锁定；恢复链路后仍拒绝运动。不要在运动中切断控制链路做此项。 |

若任何项目未停稳，使用人工急停并终止本轮验收。D455 近场盲区和视场外通道
覆盖仍有代码缺口，上述结果仅适用于已确认净空的受控区域，不能作为开放环境
避障能力验收通过的依据。

### 7.5 VLA 与 Planner 贯通

仅在基础工具和保护项目通过后执行：

1. 启用 `robot.vla_enabled: true` 并恢复第十个工具，重启 Go2；按第 4.5 节用
   本机 D455 图像完成四类场景验收，再运行预检。模型路径仍从 `configs/paths.yaml`
   解析，未通过模型验收时不得开始 VLA 运动。
2. 新会话中调用 `r = call("navigate_by_instruction", instruction="沿前方空通道短距离前进")`。
   核对推理时静止、每次执行不超过配置前缀上限、每段停稳，并实际观察方向和
   米制尺度。须至少执行一个前缀并返回非空 `waypoints`，再调用
   `r = call("navigate_to_node", target="wp 1")` 验证沿真实轨迹返回。模型停止建议不能自动结束任务。
3. 再发起一次 VLA 调用，在调用未返回时从当前控制台的另一线程调用
   `cancel_motion`；确认停止，等待推理返回后也不再移动。可用
   `future = pool.submit(call, "navigate_by_instruction", instruction="沿前方空通道前进")`
   发起后台调用，再执行取消；随后按 7.2 节重启会话。
4. 结束直接工具会话并重启 Go2 服务，将 `robot.instruction` 设为：
   “取前图，将当前位置标为起点；前进 0.20 米，沿记录路径返回起点并结束；
   不扫描、不调用 VLA。”按第 6 节运行一次 `navgpt run`，检查实际工具顺序、
   物理返回位置及最终停止。关闭 VLA 的七工具模式也要完成此项，可跳过前 3 项。

在本轮输出目录记录配置、实际距离/角度/返回误差和各项结论；保留直接工具的
`calls.jsonl`、原图，以及 Planner 的 `task.jsonl`、`result.json`。全部适用项目
通过、无未确认停止后，才记为本配置下的受控真机验收通过；不使用仿真 SR/SPL。

## 8. 离线检查（已完成）

```bash
.envs/planner/bin/python -m unittest tests.test_go2_planner tests.test_vla_views tests.test_places
.envs/go2/bin/python -m unittest tests.test_go2_robot tests.test_go2_feedback_bridge tests.test_go2_places
.envs/vla/bin/python -m unittest tests.test_vla_service_views tests.test_go2_feedback_bridge
```

这些测试使用模拟 SDK、传感器和本机 HTTP 服务，覆盖工具注册、历史图像回看、
基础动作、扫描、闭环反馈、取消和停止确认。它们不代替真机控制、相机标定、
外部里程计或 VLA 扫描输入效果的验证。

## 9. 已完成的最小实现与剩余边界

已接通的最小能力，完整协议见 [GO2.md](GO2.md)：

1. `odometry_source: sdk` 订阅实际 `position` 和 IMU yaw，转换为启动局部连续位姿；
   仍支持 `external` 模式，来源不能混写。位置/yaw 跳变使数据失效，不自动改原点。
2. 映射 SDK/D455 源时间戳，拒绝重复刷新、倒退/突跳、跨域 RGB-D 配对和过期数据；
   使用有误差上界的历史位姿插值/最近邻配对，VLA 必须取得有效配对。
3. `navigate_by_instruction` 使用单前图调用 `/predict`，绑定任务、请求、图像和
   位姿；推理时保持停止，丢弃过期/漂移/取消结果，限长执行后停稳再推理。
   基础动作、相对动作和 VLA 都共用 SDK 速度控制和停止确认。
4. 转向停稳后只用深度源采样时间晚于停止确认的帧放行前进，等待受
   `frame_timeout_s` 限制；不把晚收到的转向前帧当作新深度。
5. 遥控接管和外部接管通知会暂停自主导航，保留任务窗口，可在停稳后提交新指令恢复。
   VLA 单前向模型验收与执行门禁已实现。
6. 任务级 odom 轨迹、自动整数地点、`annotate_node`、`navigate_to_node` 与地点图像回看已实现。

源时钟映射依赖 `sdk_time_latency_bound_s` 和 `camera_time_latency_bound_s` 的
现场交付延迟上界假设；它不是硬件同步/PTP，也没有实现跨主机时钟同步算法。
`/health` 的源年龄和 `pose_pair_ready` 可用于只读检查。图像原始设备时间与
主机单调时钟不会直接相减。SDK 位置是估计反馈，可能漂移，不是 SLAM 地图。

`scan_surroundings(turn_deg)` 由 Planner 选择方向及角度，单段连续转动到终点后停车，不再固定每 90° 停拍或强制完整一圈。
中途自动送图；Planner 可用 `navigate_relative(0, 0)` 抢占并提前停车。模型响应有延迟，应预先选定有限扇区。
`scan_surroundings` 已实现；未实现的是可选四视角 VLA 自动使用扫描图的输入适配，
不影响当前单前向 VLA 链路。其他未实现的功能包括：SLAM/地图工具、复用其他驱动的 RGB-D
输出、独立于 Python 的机器人端断链停车保障、相机/控制
自动恢复及无重启连续任务。当前控制器的软件深度几何避障已移除。

代码接通与物理效果验收分开：当前验证使用模拟 SDK、测量反馈、模型和本机 HTTP；
尚未进行 Go2/D455 真机运动、真实相机场景的单前向导航效果或从零安装三套环境
的完整验收。4B 权重的连续单前图推理已通过烟测，见第 4.5 节；烟测不等于场景验收。`vla_waypoint_scale: [1,1,1]` 是名义不缩放，需要结合真实模型与
Go2 执行标定，不能宣称已获得可靠导航效果。

`rotation_clearance_confirmed: false` 仍拒绝转向和扫描，需现场确认后再启用；
机器人端已有保护和人工急停需要现场确认，不依赖 Python 进程崩溃后再发送停止。
图像安装外参、通道尺寸、速度和停止阈值同样需要现场填写并验证。


### 相机就绪与只读诊断

机器人任务始终启用 RGB-D；Planner 在开放用户指令输入前检查 RGB-D 就绪。
相机失效后运动会先停车，并在 `feedback_recovery_timeout_s` 内等待新鲜反馈。
超出当前动作的恢复等待窗口后，任务仍保持原地等待，由运行器持续取图；新鲜图像恢复后
Planner 再决定下一步，不因缺图直接结束巡逻。物理断连造成采集进程退出时，需要先恢复采集进程。
无相机的只读 SSH 诊断使用 `--feedback-only` 或 `--check-ssh`，不会开放运动任务。
完整控制记录写入 `outputs/.go2_service/motion_<task_id>.jsonl`，模型仅收到执行摘要。
`action_result` 记录异步动作的实际起止及执行结果，评估中的 `timing_source=async_receipt`
表示工具响应耗时仅是接收确认，实际耗时见 `motion_timing` 和 `motion_actions`。模型推理与
运动已经可以重叠，二者耗时不能简单相加作为总时长。

### Planner 调用追踪

追踪证据仅写入后台文件。任务页保持原有布局、Planner 回复、任务时长及用户确认成功的交互。
每条指令结束后，`evaluation-<instruction_round>.json` 分别记录 `session`（会话结束状态）、
`tool_call_evidence`（每次工具的参数、返回文本、传输状态、执行状态及耗时）、
`planner_success`（Planner 的任务完成判定）。`partial` 表示部分执行，缺失执行结果为未知。
会话正常结束、终止工具执行成功均不代表任务成功。
用户确认保存在 `verification-<instruction_round>.json`，核实后的最终结果和时长保存在原有
`report-<instruction_round>.json`；`planner_evidence` 中保留这些文件的引用。

使用 `openai_compatible` 时，每次模型请求（包括上下文超限后的重试）会在发送前保存到
任务目录的 `planner_inputs/<request_id>.json`。快照包含实际发送的 messages、完整工具定义和
请求参数；`task.jsonl` 中的 `planner_input`、`planner_request`、`planner_response` 及
`tool_use.request_id` 关联输入、耗时、模型输出和工具调用。工具返回保留交付给 Planner 的文本。
可按 `request_id` 在任务结束后从本地文件关联查询，不向页面新增追踪面板。

Go2 普通图像在请求快照中仅记录 SHA-256 摘要（`artifact-unavailable`），关键节点图像单独归档，
不再保存每次模型请求的所有普通图像。`output.save_frames` 控制实时预览；非 Go2 链路保留原有图像记录策略。
请求快照不保存认证请求头。
历史任务没有的输入无法补录；Codex、Claude SDK 的逐轮内部请求未暴露，后台保存
会话初始输入、可观察到的回复、工具参数与返回，并以 `input_capture=sdk_internal_unavailable`
明确标注完整内部请求不可获取。原始 SDK 事件保存在 `workdir*/raw.jsonl`。

Planner 在首次观察后、到达地标、开始返回以及运动失败后改变路线时输出简短进展，
使用普通 assistant 文本随工具调用继续执行，原有“Planner 最新回复 / 对话记录”区域显示这些文本。

### 前端电量显示

Go2 任务观测页顶部显示电量百分比，20% 及以下高亮。电量来源为只读订阅
`rt/lowstate` 中的 `bms_state.soc`；DDS 直连和 SSH 桥均支持。未收到电量时显示
“电量：未知”，超过 5 秒未更新时标明“数据已过期”。任务结束后保留最后电量并标明。
SSH 模式升级后，需重新部署机载订阅器并重启机器人服务：

```bash
python3 scripts/go2_pose/go2_pose_ssh.py deploy --sdk-source .deps/go2_pose/unitree_sdk2
```

前端不展示“Planner 每轮输入与输出”面板；Planner 最新回复和对话记录继续保留。

### 执行中与 Planner 对话

任务执行时，“用户指令”输入框继续开放，直接发送普通消息；不需要选择补充或中断。
Planner 根据对话判断更新要求、解释当前进展、变更目标或结束任务。对话记录默认展开，
消息在投递前显示“等待送达”。重复请求按消息 ID 去重，过期任务轮次拒绝接收。
Planner 可以直接提问或请求确认；未调用结束任务工具时，会话和心跳保持运行，
界面显示“等待用户回复”，用户回答后在同一会话继续。提示要求 Planner 在等待前确认停稳。

Codex 使用活动 turn 的 steer 接口；Claude 在同一 SDK 会话中追加用户消息。
OpenAI Compatible 在下一次推理前加入消息；推理期间收到消息时，先丢弃尚未执行的
旧动作建议并重新推理。已经执行中的机器人工具仍按自身闭环和停车规则完成，
普通消息不是紧急停车指令。界面的“终止当前指令”和遥控接管继续可用。

更新后需重新打开任务页面，并在下一次启动 Planner 会话时生效；已启动的旧 Planner
进程不能通过刷新网页获得新的消息接收逻辑。
