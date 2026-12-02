"""Passive onboard DDS recorder. Duration zero means record until SSH stdin closes."""
import json
import math
import queue
import select
import sys
import time


def finite(value):
    return value if math.isfinite(value) else None


def sport_state(state):
    imu = state.imu_state
    return dict(
        source_stamp=dict(sec=state.stamp.sec, nanosec=state.stamp.nanosec),
        position=list(map(finite, state.position)), velocity=list(map(finite, state.velocity)),
        rpy=list(map(finite, imu.rpy)), gyroscope=list(map(finite, imu.gyroscope)),
        quaternion=list(map(finite, imu.quaternion)), yaw_speed=finite(state.yaw_speed),
        mode=state.mode, gait_type=state.gait_type, error_code=state.error_code,
        progress=finite(state.progress), body_height=finite(state.body_height),
        foot_force=list(state.foot_force), foot_position_body=list(map(finite, state.foot_position_body)),
        foot_speed_body=list(map(finite, state.foot_speed_body)),
        range_obstacle=list(map(finite, state.range_obstacle)),
    )


def joint_sample(motors, fields):
    return {field: [finite(getattr(motor, field)) for motor in motors] for field in fields}


def main():
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_api.msg.dds_ import Request_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_, WirelessController_

    interface, duration = sys.argv[1], float(sys.argv[2])
    state_period = float(sys.argv[3]) if len(sys.argv) > 3 else 0.
    remote_topic = sys.argv[4] if len(sys.argv) > 4 else 'rt/wirelesscontroller'
    motor_telemetry = len(sys.argv) > 5 and sys.argv[5] == '--motor-telemetry'
    stream = sys.stdout
    sys.stdout = sys.stderr  # Keep SDK messages out of the JSON stream.
    ChannelFactoryInitialize(0, interface)
    samples = queue.Queue(maxsize=8192)
    dropped = 0
    last_state = float('-inf')

    def emit(kind, timestamp, data):
        nonlocal dropped
        try:
            samples.put_nowait(dict(kind=kind, remote_monotonic_s=timestamp, **data))
        except queue.Full:
            dropped += 1

    def state(message):
        nonlocal last_state
        now = time.monotonic()
        if now - last_state >= state_period:
            last_state = now
            emit('state', now, sport_state(message))

    def wireless(message):
        emit('wireless', time.monotonic(), {key: finite(getattr(message, key))
             for key in ('lx', 'ly', 'rx', 'ry', 'keys')})

    def request(kind, message):
        header = message.header
        emit(kind, time.monotonic(), dict(
            api_id=header.identity.api_id, request_id=header.identity.id, priority=header.policy.priority,
            noreply=header.policy.noreply, lease_id=header.lease.id, parameter=message.parameter))

    def motor_handler(kind, attribute, fields):
        previous = float('-inf')

        def receive(message):
            nonlocal previous
            now = time.monotonic()
            if now - previous >= .025:
                previous = now
                emit(kind, now, joint_sample(getattr(message, attribute), fields))

        return receive

    def write(sample):
        # Session uses event=ready for its startup handshake. The standalone CLI uses kind.
        if duration == 0:
            sample['event'] = 'ready' if sample['kind'] == 'subscribed' else 'capture'
        print(json.dumps(sample, allow_nan=False), file=stream, flush=True)

    subscriptions = []
    topics = [
        ('rt/sportmodestate', SportModeState_, state),
        (remote_topic, WirelessController_, wireless),
        ('rt/api/sport/request', Request_, lambda message: request('sport_request', message)),
        ('rt/api/obstacles_avoid/request', Request_, lambda message: request('avoidance_request', message)),
    ]
    if motor_telemetry:
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
        topics.extend([
            ('rt/lowcmd', LowCmd_, motor_handler('lowcmd', 'motor_cmd', ('mode', 'q', 'dq', 'tau', 'kp', 'kd'))),
            ('rt/lowstate', LowState_, motor_handler('lowstate', 'motor_state', ('mode', 'q', 'dq', 'tau_est', 'lost'))),
        ])
    try:
        for topic, dtype, callback in topics:
            sub = ChannelSubscriber(topic, dtype)
            subscriptions.append(sub)
            # Callbacks only enqueue locally, so use our one counted queue.
            sub.Init(callback)
        now = time.monotonic()
        write(dict(kind='subscribed', remote_monotonic_s=now))
        deadline = now + duration
        next_status = now + 1.
        while duration == 0 or time.monotonic() < deadline:
            if duration == 0 and select.select([sys.stdin], [], [], 0)[0] and not sys.stdin.read(1):
                break
            try:
                write(samples.get(timeout=.1))
            except queue.Empty:
                pass
            now = time.monotonic()
            if duration == 0 and now >= next_status:
                write(dict(kind='capture_status', remote_monotonic_s=now, dropped=dropped))
                next_status = now + 1.
        write(dict(kind='finished', dropped=dropped))
    finally:
        for sub in subscriptions:
            sub.Close()


if __name__ == '__main__':
    main()
