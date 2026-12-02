"""Local Go2 adapter using an existing pose reader and onboard avoidance control over SSH."""
import json
import math
import os
from pathlib import Path
import shlex
import select
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from types import SimpleNamespace

from .avoidance import MAX_LATERAL_SPEED_MPS, MoveError
from .go2 import SDK
from .policy import move_timeout_s, stop_rpc_timeout_s, bounded_lock, avoidance_startup_timeout_s


def remote_path(path):
    if path.startswith('~/'):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def ssh_command(options, command):
    arguments = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                 '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=3']
    if options.get('control_path'):
        arguments += ['-S', options['control_path']]
    return arguments + [options['host'], command]


def authenticate(options, arguments):
    if 'password' not in options:
        subprocess.run(arguments + [options['host']], check=True, timeout=options.get('startup_timeout_s', 15))
        return
    with tempfile.TemporaryDirectory(prefix='navgpt-go2-auth-') as directory:
        secret = Path(directory) / 'password'
        helper = Path(directory) / 'askpass'
        secret.touch(mode=0o600, exist_ok=False)
        secret.write_text(options['password'] + '\n')
        helper.touch(mode=0o700, exist_ok=False)
        helper.write_text('#!/bin/sh\nexec cat ' + shlex.quote(str(secret)) + '\n')
        environment = dict(os.environ, SSH_ASKPASS=str(helper), SSH_ASKPASS_REQUIRE='force')
        environment.setdefault('DISPLAY', ':0')
        subprocess.run(arguments + ['-o', 'StrictHostKeyChecking=yes',
                                     '-o', 'NumberOfPasswordPrompts=1', options['host']],
                       check=True, stdin=subprocess.DEVNULL, env=environment,
                       timeout=options.get('startup_timeout_s', 15))


class Session:
    def __init__(self, options, command, on_event):
        self.condition = threading.Condition()
        self.rpc_lock = threading.Lock()
        self.replies = {}
        self.failure = None
        self.ready = False
        self.identity = time.time_ns()
        self.on_event = on_event
        self.process = subprocess.Popen(ssh_command(options, command), stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, bufsize=1)
        os.set_blocking(self.process.stdin.fileno(), False)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                message = json.loads(line)
                message['local_received'] = time.monotonic()
                with self.condition:
                    if message['event'] == 'startup_error':
                        self.failure = message['reason']
                        self.condition.notify_all()
                        return
                    if message['event'] == 'ready':
                        self.ready = True
                    elif message['event'] == 'reply':
                        if message['id'] == self.identity:
                            self.replies[message['id']] = message
                    self.condition.notify_all()
                # Callbacks must not hold the reply condition while taking SDK locks.
                if message['event'] not in ('ready', 'reply'):
                    self.on_event(message)
            raise RuntimeError('SSH control stream closed')
        except Exception as error:
            with self.condition:
                self.failure = str(error)
                self.condition.notify_all()

    def wait_ready(self, timeout):
        with self.condition:
            if not self.condition.wait_for(lambda: self.ready or self.failure, timeout):
                raise TimeoutError('SSH control startup timeout; check onboard ObstaclesAvoidClient dependencies')
            if self.failure:
                raise RuntimeError(self.failure)

    def request(self, operation, timeout, **parameters):
        deadline = time.monotonic() + timeout
        if not self.rpc_lock.acquire(timeout=max(0., deadline-time.monotonic())):
            self.abort('SSH control RPC lock timeout: op=' + operation)
            raise TimeoutError(self.failure)
        try:
            with bounded_lock(self.condition, max(0., deadline-time.monotonic())):
                if self.failure:
                    raise RuntimeError(self.failure)
                self.identity += 1
                identity = self.identity
                command = dict(op=operation, id=identity, **parameters)
                sent = time.monotonic()
            data = memoryview((json.dumps(command, allow_nan=False) + '\n').encode())
            fd = self.process.stdin.fileno()
            while data:
                remaining = deadline-time.monotonic()
                if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
                    raise TimeoutError('SSH control RPC write timeout: op=' + operation)
                try:
                    data = data[os.write(fd, data):]
                except BlockingIOError:
                    continue
            with bounded_lock(self.condition, max(0., deadline-time.monotonic())):
                if not self.condition.wait_for(lambda: identity in self.replies or self.failure,
                                               max(0., deadline-time.monotonic())):
                    raise TimeoutError(
                        'SSH control RPC acknowledgement timeout: '
                        f'op={operation}, timeout={timeout:.3f}s, '
                        f'elapsed={time.monotonic()-sent:.3f}s')
                if self.failure:
                    raise RuntimeError(self.failure)
                reply = self.replies.pop(identity)
                return sent, reply
        except (TimeoutError, OSError) as error:
            # Fail closed: discard this transport and any commands still in its pipe.
            self.abort(str(error))
            raise
        finally:
            self.rpc_lock.release()

    def abort(self, reason):
        self.failure = self.failure or reason
        if self.condition.acquire(blocking=False):
            try:
                self.condition.notify_all()
            finally:
                self.condition.release()
        if self.process.poll() is None:
            try:
                self.process.terminate()
            except ProcessLookupError:
                pass

    def close(self):
        try:
            self.process.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.thread.join(timeout=2)
        self.process.stdout.close()


class SSHSDK(SDK):
    def __init__(self, config, sensors=None, read_only=False, check_only=False):
        self._init_feedback(config, sensors)
        self.options = dict(config['ssh'])
        self.pairing_clock = "go2-onboard-" + uuid.uuid4().hex
        self.read_only = read_only
        self.check_only = check_only
        self.quit = threading.Event()
        self.offset = self.clock_error = None
        self.clock_calibrated_at = None
        self.sequence = 0
        self.pose_rejection = None
        self.control_available = False
        self.control_received = None
        self.session = self.clock_session = self.pose_process = None
        self.capture_session = None
        self.capture_error = None
        self.capture_lock = threading.Lock()
        self.capture_samples = deque(maxlen=2048)
        self.capture_sequence = 0
        self.last_move_transport = None
        self.pose_thread = self.sync_thread = None
        self.control_directory = None
        self.camera_control_path = None
        remote_options = dict(read_only=read_only, check_only=check_only,
                              deadman_s=self.options.get('deadman_s', .5),
                              network_interface=config['network_interface'],
                              require_remote_feedback=config.get('require_remote_feedback', True),
                              key_mask=config['remote_takeover_key_mask'],
                              deadzone=config['remote_axis_deadzone'],
                              remote_max_age_s=config['remote_max_age_s'],
                              remote_topic=config['remote_topic'],
                              max_velocity_mps=config['max_velocity_mps'],
                              max_lateral_velocity_mps=config.get('max_lateral_velocity_mps', MAX_LATERAL_SPEED_MPS),
                              max_yaw_rps=config['max_yaw_rps'], rpc_timeout_s=config['rpc_timeout_s'])
        directory = Path(__file__).parent
        source = (directory / 'avoidance.py').read_text() + '\n' + (directory / 'ssh_remote.py').read_text()
        command = 'exec ' + remote_path(self.options.get('python', '/usr/bin/python3'))
        command += ' -u -c ' + shlex.quote(source) + ' '
        clock_command = command + shlex.quote(json.dumps(dict(read_only=True)))
        capture_source = Path(__file__).with_name('ssh_capture.py').read_text()
        capture_command = (
            'exec ' + remote_path(self.options.get('python', '/usr/bin/python3'))
            + ' -u -c ' + shlex.quote(capture_source) + ' '
            + shlex.join([config['network_interface'], '0', '0.02', config['remote_topic']]))
        command += shlex.quote(json.dumps(remote_options))
        if not read_only:
            setup = self.options.get('sdk_setup', [])
            for path in reversed(setup):
                script = remote_path(path)
                failure = json.dumps(dict(event='startup_error', reason='Cannot load robot.ssh.sdk_setup: ' + path))
                setup_command = (f'if [ ! -r {script} ] || ! . {script} >/dev/null; then '
                                 f'printf "%s\\n" {shlex.quote(failure)}; exit 1; fi; ')
                command = setup_command + command
                capture_command = setup_command + capture_command
        try:
            self.control_directory = tempfile.TemporaryDirectory(prefix='navgpt-go2-ssh-')
            self.options['control_path'] = str(Path(self.control_directory.name) / 'control')
            self._open_master(self.options['control_path'])
            self.session = Session(self.options, command, self._event)
            startup_timeout = self.options.get('startup_timeout_s', 15)
            self.session.wait_ready(startup_timeout if read_only else avoidance_startup_timeout_s(config))
            # Use the same onboard clock without sharing the motion RPC queue.
            self.clock_session = self.session
            if not read_only:
                self.clock_session = Session(self.options, clock_command, self._event)
                self.clock_session.wait_ready(startup_timeout)
            for _ in range(3):
                self._sync_clock()
            command = 'exec ' + remote_path(self.options.get('pose_command', '~/.cache/navgpt-go2-pose/build/go2_pose'))
            command += ' ' + shlex.quote(config['network_interface']) + ' --watch-stdin'
            if self.options.get('peer'):
                command += ' --peer ' + shlex.quote(self.options['peer'])
            self.pose_process = subprocess.Popen(ssh_command(self.options, command), stdin=subprocess.PIPE,
                                                 stdout=subprocess.PIPE, text=True, bufsize=1)
            self.pose_thread = threading.Thread(target=self._read_pose, daemon=True)
            self.sync_thread = threading.Thread(target=self._synchronize, daemon=True)
            self.pose_thread.start()
            self.sync_thread.start()
            if not read_only and not check_only and config.get('turn_diagnostics', False):
                try:
                    self.capture_session = Session(self.options, capture_command, self._capture_event)
                except OSError as error:
                    self.capture_error = str(error)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            self.close()
            raise RuntimeError(
                'SSH connection to ' + self.options['host'] + ' failed or timed out. '
                'Check robot.ssh.host and the route on this laptop. '
                'The known Go2 onboard addresses are 192.168.123.18 (wired br0) '
                'and 192.168.100.100 (Wi-Fi wlan0).'
            ) from error
        except Exception:
            self.close()
            raise

    def _open_master(self, path):
        arguments = ['ssh', '-MNf', '-o', 'ConnectTimeout=10', '-o', 'ControlMaster=yes',
                     '-o', 'ControlPersist=30',
                     '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=3',
                     '-S', path]
        if self.options.get('batch_mode', False):
            arguments += ['-o', 'BatchMode=yes']
        authenticate(self.options, arguments)

    def camera_ssh_options(self):
        # Keep bulk RGB-D data off the TCP connection carrying motion and clock feedback.
        if self.camera_control_path is None:
            path = str(Path(self.control_directory.name) / 'camera')
            self._open_master(path)
            self.camera_control_path = path
        return dict(self.options, control_path=self.camera_control_path)

    def _fail(self, reason):
        self.fault = reason
        if self.sensors:
            self.sensors.error = reason
            self.sensors.invalidate_pose()

    def _sync_clock(self):
        sent, reply = self.clock_session.request(
            'ping', self.options.get('clock_timeout_s', self.cfg['rpc_timeout_s']))
        remote = reply['remote_monotonic_s']
        elapsed = reply['local_received'] - sent
        if not math.isfinite(remote):
            raise RuntimeError('SSH clock ping returned a nonfinite remote timestamp')
        if elapsed >= self.cfg['max_age_s']:
            raise RuntimeError('SSH clock uncertainty exceeds data freshness limit: '
                               f'ping round trip {elapsed:.3f}s, limit {self.cfg["max_age_s"]:g}s')
        lower, upper = sent - remote, reply['local_received'] - remote
        # Intersect drift-expanded bounds instead of assuming identical clock rates.
        with self.lock:
            if self.offset is not None:
                elapsed_since_sync = reply['local_received'] - self.clock_calibrated_at
                drift = elapsed_since_sync * self.options.get('clock_drift_ppm', 1000.) * 1e-6
                lower = max(lower, self.offset - drift)
                upper = min(upper, self.offset + self.clock_error + drift)
                if upper < lower:
                    raise RuntimeError('SSH monotonic clock offset changed outside calibrated bounds: '
                                       f'gap={lower-upper:.6f}s, drift_bound={drift:.6f}s')
            self.offset = lower
            self.clock_error = upper - lower
            self.clock_calibrated_at = reply['local_received']

    def _clock_bounds(self, received):
        with self.lock:
            if self.offset is None:
                return None, None
            calibrated = self.clock_calibrated_at
            age = max(0., received-calibrated) if calibrated is not None else 0.
            drift = (age + self.cfg['max_age_s']) * self.options.get('clock_drift_ppm', 1000.) * 1e-6
            return self.offset-drift, self.clock_error+2*drift

    def _synchronize(self):
        while not self.quit.wait(1):
            try:
                self._sync_clock()
            except Exception as error:
                if not self.quit.is_set():
                    self._fail('SSH clock synchronization failed: ' + str(error))
                return

    def _event(self, message):
        if message['event'] == 'fault':
            reason = message['reason']
            if 'command_age_s' in message and 'deadman_s' in message:
                reason += (f" (command_age_s={message['command_age_s']:.6f}, "
                           f"deadman_s={message['deadman_s']:.6f})")
            # The onboard watchdog revoked motion. Pose and velocity arrive on an
            # independent stream and may still verify the physical stop.
            self.control_fault = self.control_fault or reason
        elif message['event'] == 'remote_error':
            self.remote_error = message['reason']
        elif message['event'] == 'rearmed':
            self.takeover_reason = None
            self.takeover.clear()
            offset, _ = self._clock_bounds(message['local_received'])
            self.control_received = (message['remote_monotonic_s'] + offset
                                     if offset is not None else None)
            self.control_available = True
        elif message['event'] == 'control':
            self.control_available = message['available'] is True
            offset, _ = self._clock_bounds(message['local_received'])
            self.control_received = (message['remote_monotonic_s'] + offset
                                     if offset is not None else None)
        elif message['event'] == 'wireless':
            axes = message['axes']
            if axes is None or message['takeover']:
                self._remote(SimpleNamespace(lx=1., ly=0., rx=0., ry=0., keys=65535))
                return
            self._remote(SimpleNamespace(**dict(zip(('lx', 'ly', 'rx', 'ry'), axes)), keys=message['keys']))
            offset, _ = self._clock_bounds(message['local_received'])
            self.remote_received = (message['remote_monotonic_s'] + offset
                                    if offset is not None else None)

    def _capture_event(self, message):
        self.record_capture({key: value for key, value in message.items() if key != 'event'})

    def record_capture(self, sample):
        if not self.cfg.get('turn_diagnostics', False):
            return
        with self.capture_lock:
            self.capture_sequence += 1
            self.capture_samples.append(dict(sample, sequence=self.capture_sequence))

    def capture_since(self, cursor):
        session = self.capture_session
        with self.capture_lock:
            if cursor is None:
                cursor = self.capture_sequence
            first = self.capture_sequence - len(self.capture_samples) + 1
            return dict(
                next_cursor=self.capture_sequence, dropped=max(0, first - cursor - 1),
                ready=session is not None and session.ready and session.failure is None,
                error=self.capture_error or (session.failure if session else None),
                samples=[sample for sample in self.capture_samples if sample['sequence'] > cursor],
            )

    def _read_pose(self):
        try:
            for line in self.pose_process.stdout:
                self.ingest(json.loads(line))
            if not self.quit.is_set():
                raise RuntimeError('SSH pose stream closed')
        except Exception as error:
            if not self.quit.is_set():
                self._fail('SSH pose feedback failed: ' + str(error))

    def ingest(self, message):
        if message.get('protocol') != 1 or type(message.get('sequence')) is not int:
            raise ValueError('invalid SSH pose protocol')
        if message['sequence'] <= self.sequence:
            raise ValueError('out-of-order SSH pose sequence')
        received = time.monotonic()
        remote_received = message['pc_receive_monotonic_s']
        offset, uncertainty = self._clock_bounds(received)
        if (type(message.get('source_stamp_sec')) is not int or message['source_stamp_sec'] < 0
                or type(message.get('source_stamp_nanosec')) is not int
                or not 0 <= message['source_stamp_nanosec'] < 1_000_000_000):
            raise ValueError('invalid SSH source timestamp')
        stamp = message['source_stamp_sec'] + message['source_stamp_nanosec'] * 1e-9
        position, rpy, velocity = (message[key] for key in ('position_m', 'rpy_rad', 'velocity_raw_mps'))
        if any(len(values) != 3 for values in (position, rpy, velocity)):
            raise ValueError('invalid SSH pose vector size')
        values = (*position, *rpy, *velocity, message['yaw_speed_radps'], remote_received)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError('invalid SSH pose numeric feedback')
        if type(message['error_code']) is not int:
            raise ValueError('invalid SSH pose error code')
        self.sequence = message['sequence']
        battery_received = message.get('battery_receive_monotonic_s')
        if (offset is not None and type(battery_received) in (int, float)
                and math.isfinite(battery_received) and battery_received <= remote_received + .1):
            self.update_battery(message.get('battery_percent'), min(received, battery_received + offset))
        remote_sampled = self.clock.map(stamp, remote_received, 'go2-sport-state')
        if remote_sampled is None:
            return
        if offset is None:
            self.pose_rejection = 'SSH pose clock not synchronized'
            return
        sampled = remote_sampled + offset
        age = received - sampled
        if not 0 <= age <= self.cfg['max_age_s']:
            self.pose_rejection = ('SSH pose sample is stale or in the future: '
                                   f'age={age:.6f}s, limit={self.cfg["max_age_s"]:.6f}s')
            return
        # A lower calibration bound can briefly overlap a previously delivered sample.
        # Wait for newer source data instead of moving odometry timestamps backward.
        with self.lock:
            if self.state is not None and sampled <= self.state['sampled_monotonic']:
                return
        state = dict(received=received, sampled_monotonic=sampled,
                     clock_error_s=self.clock.bound + uncertainty, position=position, rpy=rpy,
                     pairing_clock=getattr(self, 'pairing_clock', None),
                     pairing_stamp=remote_sampled, pairing_error_s=self.clock.bound,
                     mode=message.get('mode'), gait_type=message.get('gait_type'),
                     velocity=velocity, yaw_speed=message['yaw_speed_radps'], error_code=message['error_code'],
                     stamp=dict(sec=message['source_stamp_sec'], nanosec=message['source_stamp_nanosec']))
        if self.odometry:
            self.odometry.update(state)
        with self.lock:
            self.state = state
            self.pose_rejection = None

    def move_until(self, vx, yaw, *, vy=0., deadline):
        return self.move(vx, yaw, vy=vy, deadline=deadline)

    def move(self, vx, yaw, *, vy=0., deadline=None):
        self.last_move_transport = None
        if self.check_only:
            raise RuntimeError('SSH diagnostic session cannot send control')
        reason = self.control_unavailable_reason()
        if reason:
            raise RuntimeError(reason)
        requested = time.monotonic()
        # Include bounded SwitchGet timeout retries while acquiring control.
        timeout = move_timeout_s(self.cfg)
        if deadline is not None:
            timeout = min(timeout, deadline-requested)
            if timeout <= 0:
                raise TimeoutError('SSH move action deadline exceeded')
        offset, error = self._clock_bounds(requested)
        if offset is None:
            raise RuntimeError('SSH motion clock is not synchronized')
        expires = requested + timeout - offset - error
        sent, reply = self.session.request('move', timeout, vx=vx, yaw=yaw, vy=vy,
                                           expires_remote=expires)
        self.last_move_transport = dict(
            before_ssh_send_s=sent - requested,
            ssh_round_trip_s=reply['local_received'] - sent,
            onboard_move_s=reply.get('onboard_move_s'))
        if self.cfg.get('turn_diagnostics', False):
            self.last_move_transport['onboard_started_monotonic_s'] = reply.get('onboard_started_monotonic_s')
        if reply['code'] != 0:
            raise MoveError(reply['code'], 'Onboard avoidance move failed: ' + str(reply))
        return reply['code']

    def stop(self):
        if self.read_only or self.check_only:
            raise RuntimeError('SSH diagnostic session cannot send control')
        # Zero velocity is no-reply, then releasing the API command source is acknowledged.
        _, reply = self.session.request('stop', stop_rpc_timeout_s(self.cfg))
        return reply['code']

    def rearm(self):
        if self.fault or self.control_fault or self.read_only or self.check_only:
            raise RuntimeError('SSH control fault or diagnostic session')
        _, reply = self.session.request('rearm', self.cfg['rpc_timeout_s'] + .5)
        if reply['code'] != 0:
            raise RuntimeError(reply['error'])

    def remote_ready(self):
        return not self.read_only and super().remote_ready()

    def control_unavailable_reason(self):
        if self.read_only:
            return 'SSH read-only session cannot send control'
        if self.session.failure:
            return 'SSH control stream failed: ' + self.session.failure
        reason = super().control_unavailable_reason()
        if reason:
            return reason
        received = self.control_received
        if received is None:
            return 'SSH onboard control status unavailable'
        age = time.monotonic() - received
        if not 0 <= age <= self.cfg['remote_max_age_s']:
            return (f'SSH onboard control status stale or invalid: age={age:.3f}s, '
                    f'limit={self.cfg["remote_max_age_s"]:g}s')
        if not self.control_available:
            return 'SSH onboard controller has disabled motion'
        return None

    def close(self):
        self.quit.set()
        if self.session:
            self.session.close()
        if self.clock_session and self.clock_session is not self.session:
            self.clock_session.close()
        if self.capture_session:
            self.capture_session.close()
        if self.pose_process:
            try:
                self.pose_process.stdin.close()
            except OSError:
                pass
            try:
                self.pose_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.pose_process.kill()
                self.pose_process.wait()
        for thread in (self.sync_thread, self.pose_thread):
            if thread:
                thread.join(timeout=2)
        if self.pose_process:
            self.pose_process.stdout.close()
        if self.control_directory:
            for path in (self.camera_control_path, self.options['control_path']):
                if path is not None:
                    subprocess.run(['ssh', '-S', path, '-O', 'exit', self.options['host']],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
            self.control_directory.cleanup()
