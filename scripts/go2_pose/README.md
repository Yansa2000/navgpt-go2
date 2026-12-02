# Go2 C++ 位姿订阅

## 经 SSH 在笔记本接收位姿

在笔记本的仓库根目录执行以下命令。首次部署通过 SSH 将 C++ 订阅器和
官方 SDK2 上传至 Go2 的 `~/.cache/navgpt-go2-pose`，使用机载 C++ 编译器
构建 aarch64 程序。机载主机需已有 CMake、C++17 编译器及其构建工具。
部署完成后，运行命令在机载 `br0` 上读取 `rt/sportmodestate`，通过 SSH
将 JSON Lines 返回笔记本。同时只读订阅 `rt/lowstate`，从 `bms_state.soc`
读取电量，输出 `battery_percent` 和 `battery_receive_monotonic_s`。
升级此订阅器后需重新执行 `deploy` 并重启机器人服务，前端才可显示电量。SSH 按终端提示输入密码或使用已有密钥。

```bash
python3 scripts/go2_pose/go2_pose_ssh.py deploy
python3 scripts/go2_pose/go2_pose_ssh.py run
```

默认连接 `unitree@192.168.100.100`。自定义主机时，在子命令前指定
`--host user@host`。若笔记本已有 SDK2 C++ 源码，可以避免重复下载。

```bash
python3 scripts/go2_pose/go2_pose_ssh.py deploy --sdk-source /path/to/unitree_sdk2
python3 scripts/go2_pose/go2_pose_ssh.py run --peer 192.168.123.161 > /tmp/go2-pose.jsonl
```

运行端默认使用机载 `br0`，可通过 `run --interface` 修改。
Ctrl+C 关闭 SSH 输入并结束机载订阅器，SSH 断开后输入关闭也会触发退出。
连续 10 秒没有样本时机载程序报错退出，SSH 将退出码返回笔记本。
`deploy` 仅构建和显示帮助，`run` 创建状态订阅器。

SSH 模式下，`pc_receive_monotonic_s` 是 **Go2 机载电脑的单调时钟**，
代表 C++ 程序收到 DDS 样本的时刻。它与笔记本单调时钟需要分别处理。
此模式尚需真实 SSH 和 DDS 链路验收。

## 笔记本直接订阅 DDS

在笔记本上使用 Unitree SDK2 C++ 订阅 DDS domain 0 的
`rt/sportmodestate`，每个样本输出一行 JSON。依赖本机安装的
`unitree_sdk2` CMake 包和 C++17 编译器。

从 NavGPT-3 仓库根目录构建和运行。

```bash
cmake -S scripts/go2_pose -B .deps/go2_pose/build
cmake --build .deps/go2_pose/build -j2
.deps/go2_pose/build/go2_pose wlo1
```

参数为笔记本上接入 Go2 网络的网卡名，也可以使用该网卡的本地 IPv4 地址。
例如 `.deps/go2_pose/build/go2_pose 192.168.100.102`。
网卡需要能够接收 Go2 的 DDS 流量，SSH 可达性需要与 DDS 收包分别验证。

Wi-Fi 上发现超时时，可额外指定 Go2 的 Wi-Fi IPv4 地址进行单播发现。

```bash
.deps/go2_pose/build/go2_pose wlo1 --peer 192.168.100.100
```

单播发现需要目标接口上有可达的 DDS 参与者。发布者若只绑定内部网络，
仍需接入该网络或配置状态转发。DDS 通告的数据端点地址也需要从笔记本可达。

标准输出为 JSON Lines，标准错误输出连接信息和故障。可保存为文件。

```bash
.deps/go2_pose/build/go2_pose wlo1 > /tmp/go2-pose.jsonl
```

输出包含 `position_m`、`rpy_rad`、`quaternion_wxyz`、`velocity_raw_mps`、
`yaw_speed_radps`、运动模式和 `error_code`。位置参考系沿用固件输出。
`source_stamp_sec` 和 `source_stamp_nanosec` 保留原始采样时间，
`pc_receive_monotonic_s` 记录运行 C++ 订阅程序的主机接收时刻。
跨设备使用时需处理时钟映射。
非有限浮点值输出 `null`。缓冲区最多保留 4096 条样本，满后丢弃最旧样本，
累计数量在 `dropped_total` 中报告。

按 Ctrl+C 退出。连续 10 秒没有收到样本时退出，退出码为 3。
超时时报告当前匹配的发布者数量和累计匹配次数。两者均为 0 表示尚未匹配到
该类型的话题发布者，可进一步检查 DDS 发现链路、domain、话题和类型兼容性。
`--watch-stdin` 可作为第二个参数，标准输入可读或关闭时退出，供父进程管理。
此程序仅创建状态订阅器，输出可供后续进程读取。NavGPT 的里程计 HTTP
输入仍需调用方完成字段转换、时间映射和有效性检查。

## 接入 NavGPT

用户已验证该机载订阅器通过 SSH 输出位姿。NavGPT 的 `robot.transport: ssh`
适配器复用 `robot.ssh.pose_command` 指向的程序，把状态送入本机的 SDK 局部里程计。
以下命令在笔记本的仓库根目录运行。

```bash
.envs/go2/bin/python -m navgpt.robot --config configs/experiments/go2.yaml --feedback-only
```

控制环境使用机载已有的 Unitree SDK2 Python，经 SSH 临时执行 SportClient 会话。检查命令
及 RGB-D 接入条件见 [接线与 SSH 控制配置](../../docs/GO2_REAL_ROBOT.md#36-本机-navgpt-接入-ssh-位姿和高层控制)。
