"""Transient onboard avoidance session. Read-only mode uses the standard library."""
import json
import math
import os
import queue
import select
import signal
import sys
import threading
import time

if __package__:
    from .avoidance import AvoidanceMotion, bounded_velocity, MoveError


class Output:
    """Keep blocked SSH stdout independent of the command watchdog."""
    def __init__(self):
        self.queue = queue.Queue(maxsize=64)
        self.failed = threading.Event()
        self.stream = sys.stdout
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def emit(self, value):
        value['remote_monotonic_s'] = time.monotonic()
        if self.failed.is_set():
            raise BrokenPipeError('SSH output disconnected')
        self.queue.put_nowait(json.dumps(value, allow_nan=False))

    def _write(self):
        try:
            while True:
                line = self.queue.get()
                if line is None:
                    return
                print(line, file=self.stream, flush=True)
        except (OSError, ValueError):
            self.failed.set()

    def close(self):
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(timeout=.5)


class AvoidanceControl:
    def __init__(self, options, emit):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize

        self.options, self.emit = options, emit
        self.commands = threading.RLock()
        self.takeover = threading.Event()
        self.control_fault = False
        self.quit = threading.Event()
        self.last_move = 0.
        self.watchdog = None
        ChannelFactoryInitialize(0, options['network_interface'])
        self.motion = AvoidanceMotion(options['rpc_timeout_s'],
                                      enable_on_startup=not options.get('check_only', False))
        self.watchdog = threading.Thread(target=self._watch, daemon=True)
        self.watchdog.start()

    def rearm(self):
        with self.commands:
            if self.control_fault:
                raise ValueError('onboard control fault prevents handback')
            if self.motion.active:
                raise ValueError('onboard API still owns motion control')
            self.takeover.clear()
            # Acknowledge restored control before accepting another command.
            self.emit(dict(event='rearmed'))

    def move(self, vx, yaw, *, vy=0., expires_remote=None):
        with self.commands:
            if expires_remote is not None and time.monotonic() >= expires_remote:
                raise TimeoutError('expired move command')
            if (self.takeover.is_set()
                    or not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                               and math.isfinite(value) for value in (vx, vy, yaw))):
                raise ValueError('move rejected by remote limits or manual takeover')
            limits = self.options['velocity_limits']
            vx = bounded_velocity(vx, limits['forward_mps'])
            vy = bounded_velocity(vy, limits['lateral_mps'])
            yaw = bounded_velocity(yaw, limits['yaw_rps'])
            self.motion.start()
            if expires_remote is not None and time.monotonic() >= expires_remote:
                self.stop()
                raise TimeoutError('move expired while acquiring avoidance control')
            if self.takeover.is_set():
                raise RuntimeError('move cancelled while acquiring avoidance control')
            self.last_move = time.monotonic()
            return self.motion.move(vx, yaw, vy=vy)

    def stop(self):
        with self.commands:
            code = self.motion.stop()
            if code != 0:
                self.control_fault = True
                self.takeover.set()
            return code

    def _watch(self):
        fault_reported = False
        while not self.quit.wait(.01):
            with self.commands:
                command_age = time.monotonic()-self.last_move
                expired = command_age > self.options['deadman_s']
                takeover = self.takeover.is_set()
                if not self.motion.active or not (expired or takeover):
                    continue
                self.takeover.set()
                self.control_fault |= expired
                try:
                    code = self.stop()
                    if self.control_fault and not fault_reported:
                        self.emit(dict(
                            event='fault',
                            reason=(f'command timeout={expired}, '
                                    f'takeover={takeover}; avoidance stop code={code}'),
                            command_age_s=command_age,
                            deadman_s=self.options['deadman_s']))
                        fault_reported = True
                except Exception:
                    # SSH output can fail while a bounded SDK stop call is completing.
                    self.control_fault = True
                    self.takeover.set()

    def close(self):
        self.quit.set()
        if self.watchdog:
            self.watchdog.join(timeout=3 * self.options['rpc_timeout_s'] + .3)
        self.stop()


def main():
    options = json.loads(sys.argv[1])
    read_only = options['read_only']
    check_only = options.get('check_only', False)
    output = Output()
    control = None
    running = True
    previous_stdout = sys.stdout
    previous_signals = {}

    def shutdown(signum, frame):
        nonlocal running
        running = False

    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous_signals[sig] = signal.signal(sig, shutdown)
        if not read_only:
            # SDK diagnostics, including DDS callback logs, belong on stderr.
            sys.stdout = sys.stderr
            try:
                control = AvoidanceControl(options, output.emit)
            except Exception as error:
                output.emit(dict(event='startup_error', reason='Onboard ObstaclesAvoidClient initialization failed for '
                                 + sys.executable + ': ' + str(error)))
                return 1
        output.emit(dict(event='ready', read_only=read_only,
                         backend='pose_only' if read_only else 'obstacles_avoid_client'))
        buffer = b''
        last_status = 0.
        while running and not output.failed.is_set():
            if control and time.monotonic()-last_status >= .1:
                output.emit(dict(event='control', available=not control.takeover.is_set()))
                last_status = time.monotonic()
            readable, _, _ = select.select([sys.stdin.fileno()], [], [], .005)
            if not readable:
                continue
            chunk = os.read(sys.stdin.fileno(), 65536)
            if not chunk:
                break
            buffer += chunk
            if len(buffer) > 65536:
                raise ValueError('command input too large')
            while b'\n' in buffer:
                line, buffer = buffer.split(b'\n', 1)
                command = json.loads(line)
                identity, operation = command['id'], command['op']
                if operation == 'ping':
                    output.emit(dict(event='reply', id=identity, code=0))
                    continue
                if read_only or check_only:
                    output.emit(dict(event='reply', id=identity, code=-1,
                                     error='control unavailable in diagnostic mode'))
                    continue
                timing = {}
                try:
                    if operation == 'move':
                        started = time.monotonic()
                        code = control.move(command['vx'], command['yaw'], vy=command.get('vy', 0.),
                                            expires_remote=command.get('expires_remote'))
                        timing['onboard_move_s'] = time.monotonic() - started
                        timing['onboard_started_monotonic_s'] = started
                    elif operation == 'stop':
                        code = control.stop()
                    elif operation == 'rearm':
                        control.rearm()
                        code = 0
                    else:
                        raise ValueError('unsupported control operation')
                except Exception as error:
                    if operation != 'rearm' and not (
                            operation == 'move' and control.takeover.is_set()
                            and not isinstance(error, MoveError)):
                        control.control_fault = True
                        control.takeover.set()
                    code = error.code if isinstance(error, MoveError) else -1
                    output.emit(dict(event='reply', id=identity, code=code, error=str(error)))
                    continue
                # Move uses the SDK no-reply transport. Physical completion is verified locally from state.
                output.emit(dict(event='reply', id=identity, code=code, **timing))
    finally:
        try:
            if control:
                control.close()
        finally:
            sys.stdout = previous_stdout
            output.close()
            for sig, handler in previous_signals.items():
                signal.signal(sig, handler)


if __name__ == '__main__':
    sys.exit(main())
