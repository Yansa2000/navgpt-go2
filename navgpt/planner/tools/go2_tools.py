"""Go2 MCP tools backed by the robot service."""
import asyncio
import base64
from io import BytesIO
import json
import math
import os
from pathlib import Path

from mcp.server.fastmcp import Image
from PIL import Image as PILImage

from navgpt.robot import GO2_TOOL_DESCRIPTIONS
from navgpt.robot.places import compact_trajectory
from navgpt.robot.feedback import motion_summary
from navgpt.planner.observation_payload import observation_summary


def _pose(pose):
    return {key: pose[key] for key in ('x', 'y', 'yaw', 'frame_id') if key in pose} if pose else None


def _scan_frame(view, index, final_pose):
    """Bind a scan image to a measured turn from the scan's final heading."""
    pose = _pose(view.get('paired_pose') or
                 (view.get('pose_context') if view.get('pose_context_fresh') else None))
    result = dict(rgb=view.get('rgb'), pose=pose, view_index=index,
                  direction='unknown', turn_deg=None)
    if not pose or not final_pose:
        result['bearing_error'] = 'missing image pose or scan final pose'
    elif not pose.get('frame_id') or pose['frame_id'] != final_pose.get('frame_id'):
        result['bearing_error'] = 'image and final pose must use the same odometry frame'
    elif any(type(p.get('yaw')) not in (int, float) or not math.isfinite(p['yaw'])
             for p in (pose, final_pose)):
        result['bearing_error'] = 'missing or invalid yaw'
    else:
        delta = pose['yaw'] - final_pose['yaw']
        turn = math.degrees(math.atan2(math.sin(delta), math.cos(delta)))
        result['turn_deg'] = round(turn, 2)
        result['direction'] = ('front' if abs(turn) <= 45 else
                               'back' if abs(turn) >= 135 else
                               'left' if turn > 0 else 'right')
    direction = dict(front='前方', back='后方', left='左侧', right='右侧', unknown='未知')[result['direction']]
    result['label'] = f'第{index}张图；相对扫描结束朝向：{direction}；'
    if result['turn_deg'] is None:
        result['label'] += '转角不可用，请重新观察，不要按图片序号猜测转角。'
    else:
        result['label'] += (f"对准本图使用 navigate_relative(turn_deg={result['turn_deg']}, distance_m=0)。"
                            '此角度仅适用于扫描结束位姿，正值左转、负值右转。')
    return result


def register(mcp, call, enter, frame, enable_vla=False):
    async def invoke(name, inputs):
        enter(name)
        asynchronous = (os.environ.get('NAVGPT_GO2_ASYNC_ACTIONS') == '1' and
                        name in ('navigate_relative', 'navigate_to_node', 'scan_surroundings', 'navigate_by_instruction'))
        endpoint = 'go2__start_action' if asynchronous else 'go2__' + name
        arguments = dict(name=name, arguments=inputs) if asynchronous else inputs
        out = await asyncio.to_thread(call, endpoint,
                                      dict(arguments, task_id=os.environ.get('NAVGPT_ROBOT_TASK_ID')))
        out = dict(out)
        if name == 'annotate_node' and out.get('status') == 'succeeded' and os.environ.get('NAVGPT_GO2_ARCHIVE_DIR'):
            from .frame_store import save_frame
            try:
                recalled = await asyncio.to_thread(call, 'go2__observe_node',
                    dict(place=out['recorded_place'], task_id=os.environ.get('NAVGPT_ROBOT_TASK_ID')))
                if not recalled.get('rgb'):
                    raise RuntimeError(recalled.get('reason', 'no pinned keyframe'))
                filename = 'keyframe_' + str(recalled['observation_id']) + '.png'
                save_frame(Path(os.environ['NAVGPT_GO2_ARCHIVE_DIR']) / filename, base64.b64decode(recalled['rgb']))
                out['keyframe_saved'] = True
            except Exception as exc:
                out['keyframe_saved'] = False
                out['keyframe_error'] = str(exc)
        if not asynchronous and name in ('scan_surroundings', 'navigate_to_node'):
            feedback = ('status', 'reason', 'stalled', 'no_progress_count', 'stop_confirmed', 'stop_reason', 'stop_command_sent', 'ended', 'success',
                        'consecutive_navigation_failures', 'failure_limit_reached', 'failure_limit_reason')
            full = out
            out = {key: full[key] for key in (*feedback, 'arrived') if key in full}
            out['final_pose'] = _pose(full.get('final_pose'))
            if 'observation' in full:
                out['observation'] = full['observation']
            if 'observation_error' in full:
                out['observation_error'] = full['observation_error']
            if name == 'scan_surroundings':
                out['frames'] = [
                    _scan_frame(view, index, out['final_pose'])
                    for index, view in enumerate(full.get('frames', []), 1)
                ]
            else:
                out.update({key: full[key] for key in ('went_to_place', 'route_m', 'retraced_m',
                            'position_error_m', 'arrival_tolerance_m', 'planned_trajectory',
                            'target_xy', 'next_waypoint') if key in full})
                out['trajectory'] = compact_trajectory(
                    (sample['x'], sample['y']) if isinstance(sample, dict) else sample for sample in full.get('trajectory', []))
        elif name == 'navigate_relative':
            out = motion_summary(out)
        elif name == 'navigate_by_instruction':
            out = motion_summary(out)
        # SDK backends reason again after MCP feedback. Supply a current view
        # even for memory tools, without a model-selected observation call.
        # Movement already captured a post-action frame; never capture it twice.
        needs_image = (name not in ('cancel_motion', 'terminate_episode') and not out.get('ended')
                       and out.get('status') != 'cancelled' and not out.get('observation_error')
                       and 'observation' not in out)
        if needs_image:
            try:
                out['observation'] = await asyncio.to_thread(
                    call, 'go2__planner_observation',
                    dict(task_id=os.environ.get('NAVGPT_ROBOT_TASK_ID')))
            except Exception as exc:
                out['observation_error'] = str(exc)

        content = []
        def unpack(observation, scan=False):
            observation = dict(observation)
            rgb = observation.pop('rgb', None)
            if not scan:
                # Async completions are delivered by the runtime's observation
                # stream, whose acknowledgement state is local to that process.
                observation = observation_summary(observation, [] if os.environ.get('NAVGPT_GO2_ASYNC_ACTIONS') == '1' else None)
            if rgb:
                blob = base64.b64decode(rgb)
                frame(blob, name)
                if scan:
                    content.append(observation['label'])
                    encoded = BytesIO()
                    with PILImage.open(BytesIO(blob)) as image:
                        image.convert('RGB').save(encoded, format='JPEG', quality=75)
                    content.append(Image(data=encoded.getvalue(), format='jpeg'))
                else:
                    content.append(Image(data=blob, format='png'))
            return observation
        if 'frames' in out:
            out['frames'] = [unpack(f, scan=True) for f in out['frames']]
        if 'rgb' in out:
            if name == 'observe_node':
                content.append('历史地点图，不代表当前前方：')
            current = out.pop('observation', None)
            out = unpack(out)
            if current is not None:
                out['observation'] = current
        if 'observation' in out:
            if name == 'observe_node':
                content.append('自动提供的当前前向图：')
            out['observation'] = unpack(out['observation'])
        content.insert(0, json.dumps(out, ensure_ascii=False, separators=(',', ':')))
        return content

    @mcp.tool(description=GO2_TOOL_DESCRIPTIONS['observe_node'])
    async def observe_node(place: int | None = None, offset: int = 0) -> list:
        return await invoke('observe_node', dict(offset=offset, **({} if place is None else dict(place=place))))

    @mcp.tool(description=GO2_TOOL_DESCRIPTIONS['annotate_node'])
    async def annotate_node(name: str, caption: str = '', place: int | list[float] | None = None, clause: int | None = None) -> list:
        return await invoke('annotate_node',dict(name=name,caption=caption,place=place,clause=clause))

    @mcp.tool(description=GO2_TOOL_DESCRIPTIONS['navigate_to_node'])
    async def navigate_to_node(target: int | str | list[float]) -> list:
        return await invoke('navigate_to_node',dict(target=target))

    @mcp.tool(description=GO2_TOOL_DESCRIPTIONS['scan_surroundings'])
    async def scan_surroundings(turn_deg: float) -> list:
        return await invoke('scan_surroundings', dict(turn_deg=turn_deg))

    @mcp.tool(description=GO2_TOOL_DESCRIPTIONS['navigate_relative'])
    async def navigate_relative(turn_deg: float, distance_m: float, lateral_m: float = 0.) -> list:
        return await invoke('navigate_relative', dict(turn_deg=turn_deg, distance_m=distance_m, lateral_m=lateral_m))

    if enable_vla:
        @mcp.tool(description=GO2_TOOL_DESCRIPTIONS['navigate_by_instruction'])
        async def navigate_by_instruction(instruction: str) -> list:
            return await invoke('navigate_by_instruction', dict(instruction=instruction))

    @mcp.tool(description=GO2_TOOL_DESCRIPTIONS['cancel_motion'])
    async def cancel_motion() -> list:
        return await invoke('cancel_motion', {})

    @mcp.tool(description=GO2_TOOL_DESCRIPTIONS['terminate_episode'])
    async def terminate_episode(where: str = 'here', success: bool | None = None) -> list:
        return await invoke('terminate_episode', dict(where=where, success=success))
