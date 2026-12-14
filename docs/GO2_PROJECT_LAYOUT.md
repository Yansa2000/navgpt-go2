# Go2 拆分后的目录建议

这是拆分方案，尚未搬迁代码。现有文件清单与耦合关系见 [GO2_PROJECT_BOUNDARY.md](GO2_PROJECT_BOUNDARY.md)，逐文件列表见 [GO2_PROJECT_FILES.json](GO2_PROJECT_FILES.json)。

## 以上一版职责划分为主，参考 NavGPT-3 调整命名和配置

以最初的 `src/navgpt_go2/` 方案为主，保留 `common`、`robot`、`planner`、`vla`、`ui` 的职责划分及独立顶层 `task.py`。参考 NavGPT-3 保留 `settings.py` / `launch.py` 命名、`configs/experiments/` 配置位置、Planner 的 `runtimes/` 与 `tools/` 划分以及 `envs/` 环境定义。机载程序继续放在 `onboard/`。

```text
navgpt-go2/
├── README.md
├── LICENSE / NOTICE
├── pyproject.toml                 # 独立安装与 CLI 入口，无 Habitat / Torch
├── requirements-go2.txt           # Unitree SDK / 相机依赖
├── configs/
│   ├── paths.yaml
│   ├── paths.example.yaml
│   ├── go2_vla_acceptance.yaml
│   └── experiments/
│       ├── go2.yaml
│       └── go2.example.yaml
├── src/navgpt_go2/
│   ├── __init__.py / __main__.py
│   ├── cli.py
│   ├── settings.py                # 参考原项目命名，只解析 Go2 / Planner / VLA
│   ├── launch.py                  # 服务进程管理，移除仿真分片
│   ├── common/
│   │   ├── events.py              # 从混合 runner 抽出 EventSink
│   │   ├── timing.py
│   │   ├── frame_store.py         # 从 planner/tools 抽出
│   │   └── places.py              # 通用轨迹图算法
│   ├── robot/
│   │   ├── api.py
│   │   ├── config.py              # 硬件与控制参数校验
│   │   ├── go2.py                 # 控制、停车、抢占
│   │   ├── sensors.py
│   │   ├── avoidance.py
│   │   ├── policy.py
│   │   ├── feedback.py
│   │   ├── places.py              # 里程计地点与实际路径
│   │   ├── ssh.py / ssh_remote.py / ssh_camera.py
│   │   ├── monitor.py             # 采集与页面记录
│   │   └── evaluation.py
│   ├── task.py                    # Planner 生命周期、心跳、用户消息
│   ├── planner/
│   │   ├── config.py              # 参考原项目，只保留 Go2 RunConfig
│   │   ├── runner.py              # 参考原项目，保留会话上下文与 MCP 辅助
│   │   ├── prompts.py
│   │   ├── conversation.py
│   │   ├── motion_status.py       # 元数据轮询；事件附图
│   │   ├── observation_payload.py
│   │   ├── request_trace.py
│   │   ├── turns.py
│   │   ├── tools/
│   │   │   ├── go2_mcp.py         # 保留原模块名，入口职责清晰
│   │   │   └── go2_tools.py
│   │   └── runtimes/
│   │       ├── codex.py / codex_watchdog.py / codex_pricing.py
│   │       ├── claude.py
│   │       ├── openai_compatible.py
│   │       └── context.py         # 兼容 API 上下文管理
│   ├── vla/
│   │   └── client.py              # 当前 robot/vla.py，HTTP 与航点执行桥接
│   └── ui/
│       ├── viewer.py              # 抽取原 viewer 的 Go2 路由
│       └── go2view.py
├── onboard/
│   ├── go2_camera/                # 原 scripts/go2_camera
│   └── go2_pose/                  # 原 scripts/go2_pose
├── tools/                         # 可选 ssh_capture / go2_control 诊断工具
├── envs/                          # 参考原项目，仅保留 Go2 / Planner 环境定义
├── tests/
└── docs/
```

各 Python 子包配套 `__init__.py`。独立发行包命名为 `navgpt-go2`，导入包为 `navgpt_go2`，迁移后统一更新导入与 CLI 入口。`common` 不依赖 robot、Planner 后端或仿真模块，解除原 robot→planner/tools 和混合 runner 的依赖。

不迁入 `navgpt/environment/`、Habitat 依赖、仿真数据集、仿真工具 `mcp_tools.py` / `ablation.py` / `vla_client.py`、仿真批评测和相关页面。Go2 项目调用外部 VLA 时，也不迁入完整模型推理包。

## 配置文件职责

- `configs/experiments/go2.yaml`：沿用 NavGPT-3 的实验配置位置，包含机器人、传感器、运动、Planner 和外部 VLA 服务连接参数。
- `configs/paths.yaml`：只保留本机使用的解释器、Codex 配置等路径，移除 Habitat、场景和数据集路径。外部 VLA 的模型权重路径在推理服务自己的配置中管理。
- `configs/go2_vla_acceptance.yaml`：保留现有真机模型协议与场景验收定义。服务 URL、请求预算、输入视角及协议/验收要求仍显式配置；不将部署选择改为隐藏默认值。

若需由 Go2 启动器管理同机 VLA 子进程，则启动命令和解释器应显式配置；仅连接已有服务时不需要这两项。外部服务模型身份的校验方式需与现有本地 checkpoint 路径比对一起调整，不可只删除路径而留下原校验依赖。

## VLA 采用独立服务

保留最初方案的独立推理项目。参考 NavGPT-3 的 api / agent / runtime 模块职责，进程和依赖与 Go2 分离。服务可以运行在同一电脑的 `127.0.0.1`，也可位于另一台 GPU 主机；不要求同时拆成两个远程仓库。

```text
navgpt-vla-service/
├── README.md / LICENSE / NOTICE
├── pyproject.toml
├── requirements-vla.txt
├── configs/                      # 权重、GPU、精度、输入与验收配置
├── src/navgpt_vla/
│   ├── __init__.py / __main__.py
│   ├── api.py
│   ├── agent.py
│   ├── images.py / views.py
│   ├── checkpoint.py / acceptance.py
│   ├── prediction_queue.py
│   └── runtime/                  # 原处理器和模型定义，保留对应 LICENSE
├── envs/
├── tests/
└── docs/
```

保留推理服务已有 `/info`、`/reset`、`/predict`、`/cancel` 和验收端点。服务返回航点及任务/请求/参考帧信息；Go2 的 `vla/client.py` 负责坐标变换和执行，控制器负责速度限幅、RGB 门禁、停车与抢占。独立推理服务移除仿真 `/act` 的 TELEPORT 转换分支。

推理服务需要自己的轻量命令入口和配置解析，不能仍导入混合仿真 settings/CLI。沿用现有协议与测试，保留请求预算、取消及迟到回复丢弃逻辑。

## 上游审查与当前 Go2 的区别

核对上游提交 `f71232985b8a2edd2e2b57cc751f679c2f2b51b7`：

- [ReviewScheduler](https://github.com/metacognitionai/NavGPT-3/blob/f71232985b8a2edd2e2b57cc751f679c2f2b51b7/navgpt/planner/tools/ablation.py) 明确采用同步、单写者交接。每次 VLA 推理和运动执行均返回后才提交一个 cycle；`review_every` 按推理步数计数，不按秒计数。达到间隔后标记 suspended，工具返回 Planner。默认 0 仅在自然停止或步数上限时交回。
- [mcp_tools.py 的 vla_navigate 和 _register](https://github.com/metacognitionai/NavGPT-3/blob/f71232985b8a2edd2e2b57cc751f679c2f2b51b7/navgpt/planner/tools/mcp_tools.py) 在消融接口启用调度器，记录沿途关键帧，交回时附终点视图、轨迹摘要及 review 元数据。相同/省略指令可继续，改指令开启新的委托；位置修正/返航/终止使旧 generation 失效。工具共享锁，不能据此声称 Planner 审查时仿真运动仍持续。
- [上游 README](https://github.com/metacognitionai/NavGPT-3/blob/f71232985b8a2edd2e2b57cc751f679c2f2b51b7/README.md) 说明当前公开的是推理、harness 和仿真评测；Unitree 的 ZEOS 部署代码及线程管理尚未发布。因此完整部署中的并发审查机制不能从公开仿真代码直接搬入。

当前本地 Go2 使用自己的异步动作线程：Planner 可在动作运行期间主动 `observe_forward`，然后以新的 `navigate_relative` 抢占旧动作。`navigate_relative(0, 0)` 停止当前动作但保持任务；`cancel_motion` 会撤销任务，不适合需要继续导航的路线修正。移除定时推图后，Planner 若结束响应等待完成，就不会在途中自动开展视觉审查。`robot/monitor.py` 只负责监控记录，没有替 Planner 判断路线是否偏离语义目标。
