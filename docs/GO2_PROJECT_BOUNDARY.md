# Go2 独立项目拆分边界

本清单按当前代码的入口、静态导入（含函数内延迟导入）、工具注册、启动流程和机载源码整理。当前只界定边界，不搬迁文件。静态导入包含同文件仿真分支，不能把全部导入闭包直接当作真机运行时依赖。

## 运行链路

```text
CLI / Go2 配置 → robot.task → Planner 后端
                              ↕ MCP: go2_mcp / go2_tools
                         Robot HTTP 服务 api
                              ↓
                 控制器 go2 / 位姿 sensors / 地点 places
                       ↙                    ↘
              DDS SDK 或 SSH 控制       RGB 相机（本地或 SSH）

可选：robot.vla → VLA /predict → 原始航点 → 同一真机控制器
页面：viewer 的 Go2 路由 → go2view / robot.monitor / evaluation
```

## 1. 真机核心，可迁入独立包

以下 16 个 Python 文件承担真机服务、控制、RGB、SSH、任务与评估功能：

- `navgpt/robot/__init__.py`
- `navgpt/robot/__main__.py`
- `navgpt/robot/api.py`
- `navgpt/robot/avoidance.py`
- `navgpt/robot/config.py`
- `navgpt/robot/evaluation.py`
- `navgpt/robot/feedback.py`
- `navgpt/robot/go2.py`
- `navgpt/robot/monitor.py`
- `navgpt/robot/places.py`
- `navgpt/robot/policy.py`
- `navgpt/robot/sensors.py`
- `navgpt/robot/ssh.py`
- `navgpt/robot/ssh_camera.py`
- `navgpt/robot/ssh_remote.py`
- `navgpt/robot/task.py`

## 2. Go2 专用 Planner 和工具

- `navgpt/planner/tools/go2_mcp.py`
- `navgpt/planner/tools/go2_tools.py`
- `navgpt/planner/motion_status.py`
- `navgpt/planner/observation_payload.py`
- `navgpt/planner/go2view.py`

`motion_status.py` 只周期轮询动作元数据；启动、用户输入、工具和完成事件附带当前缓存图。`observe_forward` 保留供主动观察，不再定时向模型推图；`observe_node` 回看历史图。

拆分后的目录与 VLA 服务建议见 [GO2_PROJECT_LAYOUT.md](GO2_PROJECT_LAYOUT.md)。

## 3. 当前与仿真共用、可独立复用的模块

- `navgpt/timing.py`
- `navgpt/places.py`
- `navgpt/planner/conversation.py`
- `navgpt/planner/request_trace.py`
- `navgpt/planner/turns.py`
- `navgpt/planner/tools/frame_store.py`
- `navgpt/planner/runtimes/codex.py`
- `navgpt/planner/runtimes/codex_watchdog.py`
- `navgpt/planner/runtimes/codex_pricing.py`
- `navgpt/planner/runtimes/claude.py`
- `navgpt/planner/runtimes/openai_compatible.py`
- `navgpt/planner/runtimes/context.py`

三个 Planner 后端可以按独立项目需求保留；仅使用 Codex 时，可省去 Claude、openai_compatible 和后者的 context 模块。`navgpt/places.py` 是纯轨迹图算法，不依赖 Habitat。

## 4. 混合入口，需要抽取 Go2 分支，不能整文件机械搬运

| 文件 | 独立项目需要的部分 |
|---|---|
| `navgpt/cli.py` | 选择 Planner、run/launch/view、Go2 VLA 验收入口；删除数据集、仿真任务及 merge 命令 |
| `navgpt/launch.py` | 如继续复用 Service 子进程启动器，抽成通用服务模块；删除分片、仿真 Environment 启动及合并逻辑 |
| `navgpt/settings.py` | Go2/Planner/VLA/输出及机器路径；删除 dataset/environment/harness/shard 的解析和校验 |
| `navgpt/planner/config.py` | 独立的 Go2 RunConfig，删除数据集、仿真工具消融和仿真 episode 配置字段，保留通用会话/预算时限 |
| `navgpt/planner/runner.py` | EpisodeContext、SessionOutcome、EventSink、MCP 启动/环境、Go2 工具清单、错误/用量辅助；不带 run_eval、仿真预检和数据集评测 |
| `navgpt/planner/prompts.py` | 仅抽取 go2_briefing；保留当前用户对 Go2 提示词的修改 |
| `navgpt/planner/viewer.py` | HTTP 服务外壳、Go2 路由和资源处理；删除仿真 episode/flow/aggregate 路由 |

初始化文件也需配套：`navgpt/__init__.py`、`navgpt/__main__.py`、`navgpt/planner/__init__.py`、`navgpt/planner/tools/__init__.py`、`navgpt/planner/runtimes/__init__.py`。独立项目以 `src/navgpt_go2/` 方案为主，参考原模块职责与命名；顶层包、共享模块及 task/viewer/VLA 客户端迁移后的导入和入口需统一更新。

## 5. 可选 VLA 子项目

- `navgpt/robot/vla.py`
- `navgpt/vla/__main__.py`
- `navgpt/vla/api.py`
- `navgpt/vla/agent.py`
- `navgpt/vla/images.py`
- `navgpt/vla/views.py`
- `navgpt/vla/checkpoint.py`
- `navgpt/vla/acceptance.py`
- `navgpt/vla/prediction_queue.py`
- `navgpt/vla/runtime/__init__.py`
- `navgpt/vla/runtime/embodiments.py`
- `navgpt/vla/runtime/inference.py`
- `navgpt/vla/runtime/models/__init__.py`
- `navgpt/vla/runtime/models/configuration_navgpt3.py`
- `navgpt/vla/runtime/models/image_processing_navgpt3.py`
- `navgpt/vla/runtime/models/modeling_navgpt3.py`
- `navgpt/vla/runtime/models/processing_navgpt3.py`

仅调用外部 VLA 服务时，独立 Go2 项目只需 `robot/vla.py` 和轻量协议/验收元数据检查；不需要复制权重推理环境。若本项目自己托管 VLA，则保留模型、处理器、图像历史、队列和校验代码。

`navgpt/vla/api.py` 也含仿真 `/act` 和 waypoint→TELEPORT 分支，独立服务应抽取原始 `/predict`、`/reset`、`/cancel`、`/info` 与验收端点。`navgpt/vla/navigation.py` 是 TELEPORT 转换，不属于 Go2 必要代码，不能作为真机运动执行器迁入。`agent.py` 与 `runtime/inference.py` 的实际模型入口需一起保留。

## 6. 机载程序与辅助诊断

- `scripts/go2_pose/go2_pose.cpp`
- `scripts/go2_pose/CMakeLists.txt`
- `scripts/go2_pose/go2_pose_ssh.py`
- `scripts/go2_pose/README.md`
- `scripts/go2_camera/go2_camera.cpp`
- `scripts/go2_camera/CMakeLists.txt`

以下是独立诊断工具，不属于正常 Go2 任务必需链路；按需迁移：

- `navgpt/robot/ssh_capture.py`
- `scripts/go2_control/record_remote.py`
- `scripts/go2_control/analyze_turn.py`
- `scripts/go2_control/build_ros_interfaces.sh`

## 7. 配置、依赖、文档与测试

- 配置：`configs/experiments/go2.yaml`（本机文件，被 gitignore）、`configs/experiments/go2.example.yaml`、`configs/paths.yaml`、`configs/paths.example.yaml`。拆分后 paths 保留机器人/Planner Python 和 Codex 路径，不需要场景/数据集路径；外部 VLA 的权重由服务配置管理，仅在 Go2 启动器负责启动本机 VLA 时额外配置其解释器和启动命令。
- VLA 验收：按需保留 `configs/go2_vla_acceptance.yaml`。
- Python 打包：重写 `pyproject.toml` 的包名、入口和说明；保留所选 Planner、MCP、HTTP、图像、YAML 依赖。
- 真机依赖：`requirements-go2.txt`，外部 Unitree SDK/CycloneDDS；机载 C++ 依赖 realsense2、ZLIB 和 Unitree SDK2。
- 自托管 VLA：另带 `requirements-vla.txt` 与 GPU 模型环境，避免把 Torch/Transformers 安装到轻量控制服务；移除 TELEPORT 分支后，还应删除仅为该分支服务的 numpy-quaternion 依赖。
- 文档：`docs/GO2_REAL_ROBOT.md`、`scripts/go2_pose/README.md`。
- 授权说明：保留 `LICENSE`、`NOTICE`；迁移 VLA 时保留 `navgpt/vla/LICENSE` 及模型代码来源声明。

需要迁移/裁剪的测试：

- `tests/test_go2_conversation.py`
- `tests/test_go2_evaluation.py`
- `tests/test_go2_feedback_bridge.py`
- `tests/test_go2_monitor.py`
- `tests/test_go2_minimum_motion.py`
- `tests/test_go2_motion_status.py`
- `tests/test_go2_places.py`
- `tests/test_go2_planner.py`
- `tests/test_go2_review.py`
- `tests/test_go2_robot.py`
- `tests/test_go2_ssh.py`
- `tests/test_go2_ssh_camera.py`
- `tests/test_go2_streaming.py`
- `tests/test_go2_velocity_limits.py`
- `tests/test_go2_viewer.py`
- `tests/go2_vla_fixtures.py`
- `tests/test_places.py`
- `tests/test_key_places.py`

还应保留所选后端的通用测试（Codex 静默恢复、上下文、HTTP 重试、时间记录）以及自托管 VLA 的服务/视角/处理器测试；移除其中仿真专用断言。

## 8. 不迁移的仿真部分

- 整个 `navgpt/environment/`，Habitat/Habitat-GS、场景、数据集、地面真值和离线任务生成。
- `navgpt/planner/tools/mcp_tools.py`、`ablation.py`、`vla_client.py`：当前属于仿真工具/消融/Environment 协调。
- `navgpt/planner/vla_only.py`、`merge.py`、`flowview.py`：仿真批评测或仿真页面；不要因共享 viewer/runner 的静态导入而整体带入。
- `configs/experiments/vln/` 及仿真工具、表示、review 实验配置。
- 运行产物 `outputs/`、下载权重、数据集、虚拟环境、SSH 凭据和缓存不作为项目源码迁移。

## 9. 建议拆分顺序

1. 先抽出 HTTP/时间/帧存储、Planner 会话与事件接口，解除 robot→混合 runner/settings/viewer 的依赖。
2. 将 Go2 配置、提示词、工具和页面路由收进独立包，迁入真机核心与 C++ 源码。
3. 决定 VLA 作为外部服务还是独立可选包，再重写命令入口和依赖。
4. 运行真机离线回归，并验证独立项目不导入 Habitat、environment、数据集或仿真 TELEPORT 模块。

详细静态导入边见同目录 `GO2_PROJECT_FILES.json`。

## 10. 当前依赖耦合和监测能力

- `robot/api.py`、`robot/monitor.py` → `planner/tools/frame_store.py`：帧存储应迁入 `common/frame_store.py` 模块，避免控制服务依赖 Planner 工具包。
- `robot/evaluation.py` → `planner/runner.py::EventSink`：事件记录接口应先从仿真评测 runner 抽出。
- `robot/task.py` → `runner` 的上下文/MCP/预检，以及 `launch.Service`：都要保留服务通用部分并删除仿真启动/数据集分支。
- `robot/__main__.py`、VLA CLI → `settings`：需要独立配置模型，不能把原 settings 的仿真字段当作真机依赖。
- 当前项目没有独立 LiDAR 点云输入或运行时语义路线偏离检测；`robot/monitor.py` 是记录与页面监控。
- Unitree 避障接口由 SDK 提供。基础运动的里程计闭环和到达容差不等同于判断是否走错任务目标。
- 论文描述了独立的危险保护和并行路线审查：LiDAR 供危险检测，Planner 在 VLA 执行时可审查状态并请求路线修正。完整部署线程管理未在当前公开仓库释放，拆分时不能将其当作已实现代码迁入。参考：[论文 §3.1.3 与附录 B.5](https://arxiv.org/html/2610.10787v2)。
