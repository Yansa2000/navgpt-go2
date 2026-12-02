"""python -m navgpt.robot --config configs/experiments/go2.yaml"""
import argparse
import signal
from dataclasses import asdict
import json
import time

from navgpt.settings import load
from .api import Robot, serve
from .go2 import SDK, Controller
from .sensors import Sensors, D455

from .config import validate_config, sdk_status_ready


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--paths')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--feedback-only', action='store_true', help='Print SSH feedback without camera or control')
    checks.add_argument('--check-ssh', action='store_true', help='Check SSH feedback and ObstaclesAvoidClient without movement commands')
    checks.add_argument('--check-rgbd', action='store_true', help='Read camera and pose feedback without control')
    args = parser.parse_args()
    settings = load(args.config, args.paths)
    if settings.data.get('platform') != 'go2':
        parser.error('platform must be go2')
    config = settings.section('robot')
    validate_config(config)
    def interrupted(*_):
        raise KeyboardInterrupt()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    if config.get('transport', 'dds') == 'ssh':
        from .ssh import SSHSDK
        sdk_type = SSHSDK
    else:
        sdk_type = SDK
    if args.feedback_only or args.check_ssh or args.check_rgbd:
        if config.get('transport') != 'ssh':
            parser.error('SSH checks require robot.transport: ssh')
        sensors = Sensors(config)
        try:
            sdk = sdk_type(config, sensors, read_only=args.feedback_only or args.check_rgbd, check_only=args.check_ssh)
        except (OSError, RuntimeError) as error:
            parser.exit(1, 'Go2 SSH check initialization failed: ' + str(error) + '\n')
        camera = None
        try:
            if args.check_rgbd:
                from .ssh_camera import SSHCamera
                camera = (SSHCamera(sensors, config['camera'], sdk)
                          if config['camera'].get('transport') == 'ssh' else D455(sensors, config['camera']))
                camera.start()
            while True:
                frame, pose = sensors.snapshot()
                state = sdk.snapshot()
                paired = sensors.pair(frame) if frame else None
                print(json.dumps(dict(state=state, pose=asdict(pose) if pose else None,
                                      sdk_status_ready=sdk_status_ready(state, config),
                                      rgbd_age_s=time.monotonic()-frame.sampled_monotonic if frame else None,
                                      rgbd_sequence=getattr(camera, 'sequence', None),
                                      pose_pair_ready=paired is not None,
                                      pose_pair_max_error_s=paired[2] if paired else None,
                                      camera_error=sensors.error,
                                      remote_ready=sdk.remote_ready(), control_ready=sdk.control_ready(), error=sdk.fault), allow_nan=False), flush=True)
                if sdk.fault or sensors.error:
                    raise RuntimeError(sdk.fault or sensors.error)
                time.sleep(config['period_s'])
        except KeyboardInterrupt:
            pass
        finally:
            if camera:
                camera.close()
            sdk.close()
        return
    from navgpt.settings import _url
    host, port = _url(config.get('url', 'http://127.0.0.1:9300'))
    sensors = Sensors(config)
    camera = None
    sdk = robot = None
    try:
        sdk = sdk_type(config, sensors)
        from .ssh_camera import SSHCamera
        camera = (SSHCamera(sensors, config['camera'], sdk)
                  if config['camera'].get('transport') == 'ssh' else D455(sensors, config['camera']))
        camera.start()
        controller = Controller(sdk, sensors, config)
        from .vla import VLABridge
        bridge = VLABridge(controller, dict(settings.vla_options(), url=settings.section('vla')['url'])) if config['vla_enabled'] else None
        from pathlib import Path
        robot = Robot(controller, sensors, bridge,
                      Path(settings.section('output').get('dir', 'outputs')) / '.go2_service')
        # Startup enables avoidance; API control is acquired only for motion.
        serve(robot, host, port)
    finally:
        if robot:
            robot.close()
        if camera:
            camera.close()
        if sdk:
            sdk.close()


if __name__ == '__main__':
    main()
