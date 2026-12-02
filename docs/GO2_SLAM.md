要验证 Go2 EDU 本体的 `uslam_server` 能否通过外部计算机直接访问 DDS 接口，建议分四步测试：

1. 确认 Go2 本体存在并运行 `uslam_server`。
2. 确认外部 Linux 计算机与 Go2 的基础 DDS 通信正常。
3. 探测 USLAM 相关 DDS Topic、消息类型和发布订阅端点。
4. 发送只读状态查询命令，验证 `uslam_server` 是否返回响应。

**不需要安装 WebRTC 客户端，也不需要先实现完整的 UnitreeSlamClient。** 第一阶段只需要使用 ROS 2 或 `unitree_sdk2_python` 编写一个最小测试程序。

## **一、检查 Go2 本体的 SLAM 服务**

如果你有 Go2 本体的 SSH 登录权限，登录机器人本体的计算机，而不是外部 Jetson。

检查文件是否存在：

```
ls -l /unitree/module/unitree_lidar_slam/bin/uslam_server
```

检查进程是否运行：

```
ps -ef | grep '[u]slam_server'
```

如果没有找到上述路径，可以搜索：

```
find /unitree -iname '*slam*' 2>/dev/null
```

| 检查结果       | 说明                |
| ---------- | ----------------- |
| 文件存在、进程存在  | SLAM 服务已经运行       |
| 文件存在、进程不存在 | SLAM 服务可能尚未启动     |
| 文件不存在      | 固件可能使用其他路径或未提供该服务 |

`uslam_server` 的上述路径来自 [unitree_ui 的 SLAM 文档](https://github.com/legion1581/unitree_ui/blob/main/docs/slam.md?utm_source=chatgpt.com)，不是所有固件版本的官方保证。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



如果没有 SSH 权限，可以跳过这一步，直接进行外部接口测试。

## **二、检查外部计算机与 Go2 的网络连接**

建议第一次测试使用网线直接连接 Go2 EDU。

在外部 Linux 计算机上执行：

```
ip -br addr
```

假设：

```
Go2 IP: 192.168.123.161
PC IP:  192.168.123.99
网卡:   enp3s0
```

以上为示例配置，以实际设备为准。

测试网络：

```
ping -c 4 192.168.123.161
```

检查使用的网卡：

```
ip route get 192.168.123.161
```

注意，Ping 成功只代表 IP 网络连通，**不代表 DDS 通信已经连通。**

## **三、方法一：通过 ROS 2 探测 USLAM Topic**

这是最直观的测试方式，可以看到有哪些 Topic、消息类型及发布者和订阅者。

### **3.1 配置宇树 ROS 2 环境**

如果已经安装 ROS 2 Humble 和 `unitree_ros2`，直接配置其 `setup.sh`。

官方仓库：

[https://github.com/unitreerobotics/unitree_ros2](https://github.com/unitreerobotics/unitree_ros2?utm_source=chatgpt.com)

修改：

```
vim ~/unitree_ros2/setup.sh
```

将 CycloneDDS 的网卡名称修改为连接 Go2 的网卡：

```
<NetworkInterface
    name="enp3s0"
    priority="default"
    multicast="default"
/>
```

加载环境：

```
source /opt/ros/humble/setup.bash
source ~/unitree_ros2/setup.sh

export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=0

ros2 daemon stop
ros2 daemon start
```

宇树官方 ROS 2 仓库支持利用 ROS 2 消息直接与 Go2 进行 DDS 通信，不需要额外通过 SDK 转发。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

unitreerobotics/unitree_ros2 · GitHub+1



### **3.2 验证基础 DDS Topic**

```
ros2 topic list -t
```

先检查是否存在基础 Topic：

```
ros2 topic list -t | grep -E 'lowstate|sportmodestate|utlidar'
```

例如：

```
/lf/lowstate
/sportmodestate
/lf/sportmodestate
/utlidar/cloud
```

尝试读取机器人状态：

```
ros2 topic echo /lf/sportmodestate --once
```

如果能正常返回机器人位姿、速度等数据，说明基础 DDS 通信已经建立。

### **3.3 检查 USLAM Topic**

```
ros2 topic list -t | grep -E 'uslam|mapping'
```

还可以查看隐藏 Topic：

```
ros2 topic list -t --include-hidden-topics
```

重点关注：

| DDS Topic 名称                        | 对应的预期 ROS 2 名称                    |
| ----------------------------------- | --------------------------------- |
| `rt/uslam/client_command`           | `/uslam/client_command`           |
| `rt/uslam/server_log`               | `/uslam/server_log`               |
| `rt/uslam/frontend/odom`            | `/uslam/frontend/odom`            |
| `rt/uslam/frontend/cloud_world_ds`  | `/uslam/frontend/cloud_world_ds`  |
| `rt/uslam/cloud_map`                | `/uslam/cloud_map`                |
| `rt/uslam/localization/odom`        | `/uslam/localization/odom`        |
| `rt/uslam/localization/cloud_world` | `/uslam/localization/cloud_world` |

注意，ROS 2 通常会将 DDS 的 `rt/` 前缀转换为 ROS Topic 名称。实际能否转换取决于消息类型及命名是否兼容 ROS 2。

### **3.4 检查 DDS 发布者和订阅者**

```
ros2 topic info /uslam/client_command -v
```

重点检查：

```
Type: std_msgs/msg/String
Subscription count: 1
```

如果存在来自机器人服务的 Subscriber，说明外部计算机有可能直接发送 USLAM 命令。

再检查：

```
ros2 topic info /uslam/server_log -v
```

重点检查：

```
Type: std_msgs/msg/String
Publisher count: 1
```

以上消息类型及数量是预期示例，不是实测输出。

### **3.5 发送只读查询命令**

打开两个终端，都加载前面的 ROS 2 环境。

**终端 A：监听服务反馈**

```
ros2 topic echo /uslam/server_log
```

**终端 B：查询建图状态**

确认 Topic 类型兼容后执行：

```
ros2 topic pub --once \
    /uslam/client_command \
    std_msgs/msg/String \
    "{data: 'mapping/get_status'}"
```

如果终端 A 收到了对应的建图状态反馈，就证明：

- 外部计算机能够访问机载 USLAM 命令 Topic。
- `uslam_server` 能处理外部发送的 DDS 命令。
- 外部计算机能够接收 SLAM 服务反馈。
- 不必依赖 WebRTC 即可调用该接口。

## **四、方法二：直接使用 Unitree SDK2 Python 测试（更推荐）**

如果你最终计划用 Python 实现 `UnitreeSlamClient`，我更建议直接采用这种方法。

**不需要 ROS 2，也不需要 Jetson。**

### **4.1 安装 SDK**

```
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git

cd unitree_sdk2_python

python -m pip install -e .
```

官方 SDK 已经实现 `ChannelPublisher` 和 `ChannelSubscriber`，不需要自己实现底层 DDS 协议。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



### **4.2 编写测试脚本**

创建 `test_uslam_dds.py`：

```
import sys
import time
import threading

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)

from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

COMMAND_TOPIC = "rt/uslam/client_command"
LOG_TOPIC = "rt/uslam/server_log"
SPORT_TOPIC = "rt/lf/sportmodestate"

sport_received = threading.Event()
log_received = threading.Event()


def on_sport_state(msg):
    if not sport_received.is_set():
        print("[SPORT] Go2 DDS communication OK")
        print("[SPORT] Position:", msg.position)
        sport_received.set()


def on_slam_log(msg):
    print("[USLAM LOG]", msg.data)
    log_received.set()


def main():
    interface = sys.argv[1] if len(sys.argv) > 1 else "enp3s0"

    print("[INIT] Network interface:", interface)

    ChannelFactoryInitialize(0, interface)

    # 1. 测试 Go2 基础 DDS 通信
    sport_sub = ChannelSubscriber(
        SPORT_TOPIC,
        SportModeState_
    )
    sport_sub.Init(on_sport_state, 10)

    # 2. 订阅 USLAM 服务日志
    log_sub = ChannelSubscriber(
        LOG_TOPIC,
        String_
    )
    log_sub.Init(on_slam_log, 10)

    # 3. 创建 USLAM 命令发布器
    cmd_pub = ChannelPublisher(
        COMMAND_TOPIC,
        String_
    )
    cmd_pub.Init()

    try:
        if not sport_received.wait(timeout=5):
            print("[WARN] No SportModeState received")

        time.sleep(1)

        # 4. 发送只读状态查询
        command = "mapping/get_status"

        print("[SEND]", command)

        success = cmd_pub.Write(
            String_(data=command),
            5.0
        )

        print("[DDS WRITE]", success)

        # 5. 等待 USLAM 服务反馈
        if log_received.wait(timeout=5):
            print("[RESULT] USLAM log received")
            print("Check whether it matches the query.")
        else:
            print("[RESULT] No USLAM log received")

    finally:
        cmd_pub.Close()
        log_sub.Close()
        sport_sub.Close()


if __name__ == "__main__":
    main()
```

### **4.3 运行测试**

```
python test_uslam_dds.py enp3s0
```

如果成功，预期输出类似：

[INIT] Network interface: enp3s0
[SPORT] Go2 DDS communication OK
[SPORT] Position: [0.0, 0.0, 0.0]
[SEND] mapping/get_status
[DDS WRITE] True
[USLAM LOG] ...建图状态反馈...
[RESULT] USLAM log received

需要注意，`Write()` 返回 `True` 不代表 SLAM 命令已经成功执行，必须收到与查询命令对应的服务反馈才能确认。

这段代码使用官方 SDK 中真实存在的通信类，但 USLAM 的原生 DDS 类型匹配尚未在你的 Go2 上实测。

## **五、如何判断测试结果？**

| 基础 DDS | USLAM 命令发送 | USLAM 对应反馈 | 判断                         |
| ------ | ---------- | ---------- | -------------------------- |
| 成功     | 成功         | 成功         | 可以直接使用原生 DDS               |
| 成功     | 成功         | 无反馈        | 需排查服务状态、反馈类型、QoS           |
| 成功     | 失败         | 无反馈        | USLAM Subscriber 不可达或类型不匹配 |
| 失败     | 失败         | 无反馈        | 优先排查网络、网卡、Domain ID        |
| 成功     | 成功         | 返回错误       | DDS 接口已打通，但服务命令或状态存在问题     |

## **六、验证实时建图**

如果上述只读测试成功，再进行实时建图测试。

先备份原有地图，确保机器人处于安全环境。

终端 A 监听 SLAM 日志：

```
ros2 topic echo /uslam/server_log
```

终端 B 监听建图位姿：

```
ros2 topic echo /uslam/frontend/odom
```

终端 C 发送开始建图命令：

```
ros2 topic pub --once \
    /uslam/client_command \
    std_msgs/msg/String \
    "{data: 'mapping/start'}"
```

收到服务确认后，使用遥控器缓慢移动 Go2，观察建图位姿是否持续变化。

检查数据频率：

```
ros2 topic hz /uslam/frontend/odom
```

检查实时点云接口：

```
ros2 topic info /uslam/frontend/cloud_world_ds -v
```

结束建图：

```
ros2 topic pub --once \
    /uslam/client_command \
    std_msgs/msg/String \
    "{data: 'mapping/stop'}"
```

这里的建图命令参考 `unitree_ui` 的协议实现，该仓库已经记录了对应的 WebRTC 调用流程，但原生 DDS 访问仍是本次需要验证的部分。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



## **七、最终技术路线判断**

**建议你优先执行方法二的 Python 测试脚本。** 它只依赖 `unitree_sdk2_python`，不需要安装整套 ROS 2 环境，而且测试通过后，这些通信代码就可以直接作为你后续 `UnitreeSlamClient` 模块的基础。


Go2 的两条建图路线
| 路线 | 输入与产物 |
|---|---|
| **机载 LiDAR + 位姿** | 经 Unitree DDS/ROS 2 读取带时间戳的雷达点云，结合对应时刻的位姿和雷达外参，累积成几何地图，也可投影成俯视图。DDS 是数据通道。宇树官方示例中的 `/utlidar/cloud` 位于雷达坐标系，接入时要核对实机消息的 `frame_id` 和可用的位姿来源。 [Unitree ROS 2 示例](https://github.com/unitreerobotics/unitree_ros2#rviz) |
| **前向 RGB-D + 位姿** | 用对齐的 RGB 和深度、相机内外参、对应时刻的位姿，直接生成接近 NavGPT-3 `observe_map()` 的彩色俯视图。前向相机只更新看到的区域，左右和后方需要转身观测。 [NavGPT-3 投影实现](D:/EmbodiedIntelli/projects/NavGPT-3/navgpt/environment/r2r.py:1870) |


已访问节点的地点图
1. 记录实际走过的轨迹。 按时间采样 odom → base_link，保存时间戳、位置和朝向。对 ROS 的 Z-up 坐标系，用水平 x,y 计算节点距离。把任务起点记为 node 0。
2. 从轨迹生成节点。 可以复用 NavGPT-3 的规则。当当前位置距所有已有节点超过 2.5 m 时建立新节点，进入另一个已有节点 1.5 m 内时记一次回访。节点 ID 保持稳定，历史照片可以按时间戳关联到节点。
3. 把实际走过的轨迹段存成边。 边权使用沿轨迹走过的距离，同时记录对应的轨迹点范围。返回节点时，先在图上选路，再把边展开成轨迹点交给 Go2 跟踪，并用实时局部感知检查障碍。原仓库用相邻点超过 0.5 m 来识别轨迹跳变，Go2 上应结合采样间隔和行走速度设置。 [NavGPT-3 地点图生成 (line 195)](D:/EmbodiedIntelli/projects/NavGPT-3/navgpt/environment/r2r.py:195) · [回退轨迹展开 (line 2141)](D:/EmbodiedIntelli/projects/NavGPT-3/navgpt/environment/r2r.py:2141)
这张图只需要里程计轨迹就能建起来。它记的是 Go2 到过哪里、哪些路段实际走过，所以可以先于彩色俯视图或三维点云地图上线。短程回退能否成功，主要取决于 odom 漂移和轨迹跟踪精度。



odom：
本地 SDK 的 SportModeState_ 确实包含 position[3]、IMU 姿态、速度和时间戳；现有 Go2 适配已用这些反馈建立启动局部 odom。