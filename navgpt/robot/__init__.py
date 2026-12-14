"""Go2 robot service. Hardware dependencies are imported only on service startup."""

GO2_TOOL_DESCRIPTIONS = {
    'observe_forward': (
        '主动读取最新的新鲜前向 RGB 图、位姿和异步动作状态，不停车、不发运动命令。'
        '任务开始和需要检查当前环境时调用；运动期间也可调用。没有新鲜图时保持停止并报告等待原因。'
        '启动提示和工具反馈仍附带可用的当前图像；不按定时器推图，运动中需要更新画面时主动调用。'
    ),
    'scan_surroundings': (
        '按 Planner 指定的 turn_deg 原地扫描，正值左转、负值右转，非零且绝对值不超过 360 度。'
        '不足配置最小转角的非零请求按原方向提升；target_motion 是提升后的目标。'
        '连续转到指定角度后停在该朝向，不自动绕一圈或恢复起始朝向；期间可用 observe_forward 查看当前画面。'
        'Planner 可先选较小扇区；已找到目标方向时，用 navigate_relative(0, 0) 提前抢占停车，任务继续。'
        '异步模式的实际完成结果按 action_id 返回，Planner 工具反馈附带可用的当前缓存图，不等待补拍。'
        '同步模式反馈可用图像；不在每 90 度额外停车。'
        '每张图附 view_index、方向标签和 turn_deg；turn_deg 已按该图采集位姿与扫描结束位姿计算，'
        '正值左转、负值右转。选择目标图后直接使用其 turn_deg，不要按图序推算或自行反转符号。'
        '角度只适用于扫描结束位姿，后续转向后不可直接复用；角度不可用时重新观察。'
        '各图采集时刻不同。反馈须为新鲜数据，前一次停车命令须已成功发送。'
        '前方受阻且周围路线未知时，用扫描寻找安全绕行路线。检查扫描状态、最终位姿和 stop_confirmed。'
    ),
    'observe_node': (
        '省略 place 时分页列出会话内的里程计地点，offset 为分页起点；传入整数地点 ID 时回看该地点的已有图像和采集信息。'
        '不移动、不补拍，地点 ID 在同一会话的多条任务指令间稳定；起点 0 是会话最初的起点。'
    ),
    'annotate_node': (
        '为已观察到的地标记录名称、说明和可选任务子句。place 可为已有地点 ID 或 [x,y]。'
        '省略时复用配置吸附半径内的地点或创建新地点。当前站立位置作为返程锚点；起点锚点固定，不会被标注修改。'
        '起点和显著的行进转弯会自动形成地点。'
    ),
    'navigate_to_node': (
        '沿已经走过的路线返回。target 可为已有地点 ID、名称或匹配已有地点的 [x,y]。'
        '同一会话的新任务可访问此前任务记录的地点和路径；起点 0 固定为会话最初的起点。'
        '返回已记录地点前，结合当前位置、目标距离和最新画面选择方式。'
        '目标附近有可见且可通行的接近路线时，使用 navigate_relative 分段靠近并核对位置；'
        '需要沿已走路线回溯时，使用本工具。'
        '同名时选最近的。启用 VLA 时可用 wp N 访问已执行的反馈航点。'
        'trajectory 为实际行走轨迹，planned_trajectory 为选定的计划路线，next_waypoint 为最后尝试的路点，target_xy 为目标坐标；轨迹均为压缩后的 [x,y]。'
        '坐标相对启动时的里程计原点，x 向前，y 向左，单位米。检查 arrived 和 stop_confirmed。'
    ),
    'navigate_relative': (
        '先按 turn_deg 转向，正角度逆时针，再前进 distance_m 米。'
        '新请求抢占旧动作，等待旧动作退出并确认停稳后，从新的实际位姿执行；被抢占动作不恢复。'
        '返回运动反馈，不附地点列表；地点列表通过 observe_node 查询。'
        '返回已记录地点时，若目标附近有可见且可通行的接近路线，可用本工具分段靠近并核对位置。'
        '转角为 0 时直行，距离为 0 时只转向。'
        '非零转角、正向距离和非零侧移不足配置下限时，按原方向提升到最小执行量；零值不提升。'
        '检查 requested_motion、target_motion 和实测位移；小请求也可能产生更大的动作。'
        'distance_m 为负时要求 turn_deg=0，沿当前朝向直线倒退；请求距离须由当前后退方向左右各30度内的连续历史路径覆盖。'
        '历史点须属于本会话未中断的连续轨迹，不能跨越轨迹断点。检查 actual_forward_m。'
        '可选 lateral_m 用于保持朝向的纯横移，左正右负。'
        '横移时 turn_deg 和 distance_m 必须都为 0。检查 actual_lateral_m。'
        '使用新鲜的 RGB 和连续里程计。'
        '检查实际转角、位移和 reason。stop_command_sent=true 表示停车命令已发送，stop_confirmed=null 表示延后停稳确认。'
    ),
    'cancel_motion': '取消正在执行的运动并请求停车。检查返回状态；取消后本任务无法自动恢复。',
    'terminate_episode': '仅支持 where="here"。在当前位置确认停稳后结束任务。success 是 Planner 根据证据判断的任务结果，true 为成功，false 为失败。',
    'navigate_by_instruction': (
        '将一个局部路段交给单前向 VLA。用一句短指令同时描述下一步动作和可见停点或距离。'
        '终点必须无歧义。有多个相似地点时，用方向、顺序或可见地标明确区分。'
        'VLA 只执行有限路段。用图像和里程计核实终点，检查停车命令反馈；'
        'status=succeeded、continuation_required 和 vla_stop_suggested 都只是执行反馈。'
        '如果 status=partial 且停车命令有效，调用 observe_forward 后根据最新前向图重新规划。'
        '按最新位姿和朝向规划剩余路段，计入已执行的转角和距离。停车命令失败时暂停后续运动。'
    ),
}
GO2_TOOLS = tuple(name for name in GO2_TOOL_DESCRIPTIONS if name != 'navigate_by_instruction')


def tool_names(vla_enabled=False):
    return GO2_TOOLS + (('navigate_by_instruction',) if vla_enabled else ())
