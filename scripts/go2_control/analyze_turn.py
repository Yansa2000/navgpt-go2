"""Analyze an onboard-monotonic time window from a Go2 DDS capture offline."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median


def read_capture(path):
    samples = []
    seen = set()
    buffer_drops = 0
    queue_drops = 0
    errors = set()
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            entry = json.loads(line)
            if 'samples' in entry:
                buffer_drops += entry.get('dropped', 0)
                if entry.get('error'):
                    errors.add(entry['error'])
            for sample in entry.get('samples', [entry]):
                sequence = sample.get('sequence')
                if sequence is not None:
                    if sequence in seen:
                        continue
                    seen.add(sequence)
                if sample['kind'] in ('capture_status', 'finished'):
                    queue_drops = max(queue_drops, sample.get('dropped', 0))
                samples.append(sample)
    return samples, dict(buffer_drops=buffer_drops, queue_drops=queue_drops, errors=sorted(errors))


def analyze(samples, start, end):
    requests = []
    states = []
    local_turns = []
    wireless = []
    for sample in samples:
        kind = sample['kind']
        if kind == 'move':
            stamp = (sample.get('turn_diagnostics') or {}).get('ssh', {}).get('onboard_started_monotonic_s')
            if stamp is not None and sample.get('return_code') == 0:
                local_turns.append((stamp, sample['vx'], sample['vyaw']))
        elif (stamp := sample.get('remote_monotonic_s')) is not None and start <= stamp <= end:
            if kind == 'sport_request':
                requests.append(sample)
            elif kind == 'state':
                states.append(sample)
            elif kind == 'wireless':
                wireless.append(sample)

    def timestamp(sample):
        return sample['remote_monotonic_s']

    requests.sort(key=timestamp)
    states.sort(key=timestamp)
    local_turns.sort()
    move_times, yaw_commands, other_moves = [], [], 0
    unmatched_turns = 0
    for request in requests:
        if request['api_id'] != 1008:
            continue
        parameter = json.loads(request['parameter'])
        x, y, z = (float(parameter[axis]) for axis in ('x', 'y', 'z'))
        if max(abs(x), abs(y)) > 1e-6 or abs(z) <= 1e-6:
            other_moves += 1
            continue
        stamp = timestamp(request)
        move_times.append(stamp)
        yaw_commands.append(z)
        if local_turns:
            lo = bisect_left(local_turns, (stamp - 0.02,))
            hi = bisect_right(local_turns, (stamp + 0.02, math.inf))
            if not any(math.isclose(x, vx, abs_tol=1e-8) and math.isclose(z, yaw, abs_tol=1e-8)
                       for _, vx, yaw in local_turns[lo:hi]):
                unmatched_turns += 1

    if len(states) < 2:
        raise ValueError('window must include at least two onboard state samples')
    if len(move_times) < 2:
        raise ValueError('window must include at least two pure-turn DDS Move requests')
    if any(z * yaw_commands[0] < 0 for z in yaw_commands):
        raise ValueError('select a window with a single turn direction')

    state_span = timestamp(states[-1]) - timestamp(states[0])
    if state_span <= 0:
        raise ValueError('state samples must span positive onboard time')
    # Unwrap successive heading changes rather than integrating biased gyro values.
    heading_change = sum(math.remainder(b['rpy'][2] - a['rpy'][2], math.tau)
                         for a, b in zip(states, states[1:]))
    gyro = [s['gyroscope'][2] for s in states if s['gyroscope'][2] is not None]
    return dict(
        window_s=[start, end], state_samples=len(states), state_span_s=state_span,
        pure_turn_requests=len(move_times), yaw_command_range_rps=[min(yaw_commands), max(yaw_commands)],
        max_move_gap_s=max(b - a for a, b in zip(move_times, move_times[1:])),
        max_state_gap_s=max(timestamp(b) - timestamp(a) for a, b in zip(states, states[1:])),
        heading_change_deg=math.degrees(heading_change),
        mean_heading_rate_rps=heading_change / state_span,
        median_gyro_z_rps=median(gyro) if gyro else None,
        median_abs_gyro_z_rps=median(map(abs, gyro)) if gyro else None,
        other_move_requests=other_moves, unmatched_turn_requests=unmatched_turns if local_turns else None,
        stop_requests=sum(r['api_id'] == 1003 for r in requests),
        api_counts=dict(Counter(r['api_id'] for r in requests)),
        request_policies=[dict(priority=p, lease_id=l, noreply=n) for p, l, n in dict.fromkeys(
            (r.get('priority'), r.get('lease_id'), r.get('noreply')) for r in requests)],
        wireless_samples=len(wireless),
        max_wireless_axis=max((abs(r[k]) for r in wireless for k in ('lx', 'ly', 'rx', 'ry')
                               if r[k] is not None), default=None),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--start', type=float, required=True, help='window start, remote_monotonic_s')
    parser.add_argument('--end', type=float, required=True, help='window end, remote_monotonic_s')
    args = parser.parse_args()
    if not (math.isfinite(args.start) and math.isfinite(args.end) and args.start < args.end):
        parser.error('require finite timestamps with --end greater than --start')
    try:
        samples, integrity = read_capture(args.capture)
        report = analyze(samples, args.start, args.end)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(dict(report, capture_integrity=integrity), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
