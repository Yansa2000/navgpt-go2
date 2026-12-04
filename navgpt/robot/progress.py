"""Match repeated translation commands to distinct measured feedback samples."""
from collections import deque
import math


class TranslationStallDetector:
    def __init__(self, cfg):
        self.limit = cfg.get('no_progress_command_count', 10)
        self.speed_epsilon = cfg.get('no_progress_speed_epsilon_mps', .02)
        self.command_tolerance = cfg.get('no_progress_command_tolerance', .05)
        self.distance_epsilon = cfg.get('progress_epsilon', .03)
        self.max_age = cfg['max_age_s']
        self.pending = deque(maxlen=256)
        self.last_sample = None
        self.anchor = None
        self.count = 0
        self.command_group = None
        self.samples = deque(maxlen=self.limit)
        self.speed_source = 'SDK'

    def similar(self, a, b):
        return all(abs(x-y) <= max(self.command_tolerance, .15*max(abs(x), abs(y)))
                   for x, y in zip(a, b))

    def reset_count(self):
        self.anchor = None
        self.count = 0
        self.samples.clear()

    def observe(self, record, pose):
        command = (record['vx'], record.get('vy', 0.), record['vyaw'])
        if record.get('return_code') != 0 or not (command[0] or command[1]):
            self.pending.clear()
            self.reset_count()
            self.command_group = None
            return False
        if self.command_group is not None and not self.similar(command, self.command_group):
            self.pending.clear()
            self.reset_count()
            self.command_group = None
        if self.command_group is None:
            self.command_group = command
        self.pending.append((record['sent_monotonic'], command))
        feedback = record.get('feedback') or {}
        stamp = feedback.get('sampled_monotonic')
        if stamp is None:
            stamp = feedback.get('received')
        velocity = feedback.get('velocity')
        if (not isinstance(stamp, (int, float)) or not math.isfinite(stamp)
                or not 0 <= record['sent_monotonic']-stamp <= self.max_age
                or not isinstance(velocity, (list, tuple)) or len(velocity) < 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in velocity[:2])):
            self.reset_count()
            return False
        if self.last_sample is not None and stamp <= self.last_sample:
            return False
        self.last_sample = stamp
        matched = None
        # The current sample often predates several recent commands over SSH.
        # Match to a command sent before acquisition, never count it repeatedly.
        while self.pending and self.pending[0][0] <= stamp:
            _, matched = self.pending.popleft()
        if matched is None:
            return False
        speed = math.hypot(*velocity[:2])
        self.samples.append((stamp, pose.x, pose.y))
        if speed > self.speed_epsilon:
            self.count = 0
            self.anchor = None
        elif self.anchor is None:
            self.anchor = (pose.x, pose.y)
        if speed <= self.speed_epsilon:
            if math.hypot(pose.x-self.anchor[0], pose.y-self.anchor[1]) > self.distance_epsilon:
                self.count = 0
                self.anchor = (pose.x, pose.y)
            self.count += 1
            if self.count >= self.limit:
                self.speed_source = 'SDK'
                return True
        # Leg/avoidance feedback can oscillate while the body makes no progress.
        # Use the same command window's net odometry speed as a second measured
        # signal, but reject windows with appreciable translational excursions.
        if len(self.samples) == self.limit and self.limit > 1:
            first, last = self.samples[0], self.samples[-1]
            duration = last[0]-first[0]
            displacement = math.hypot(last[1]-first[1], last[2]-first[2])
            excursion = max(math.hypot(x-first[1], y-first[2]) for _, x, y in self.samples)
            if (duration > 0 and displacement/duration <= self.speed_epsilon
                    and excursion <= self.distance_epsilon):
                self.count = self.limit
                self.speed_source = 'net odometry'
                return True
        return False
