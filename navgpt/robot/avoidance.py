"""Unitree avoidance velocity commands, shared by DDS and the onboard SSH script."""
import math

def bounded_velocity(value, limits):
    """Clamp a finite velocity to an explicit signed interval containing zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('velocity must be finite')
    return max(limits[0], min(limits[1], value))
SWITCH_GET_ATTEMPTS = 3


class MoveError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class AvoidanceMotion:
    """Callers serialize start, move and stop."""

    def __init__(self, timeout, *, enable_on_startup=False):
        from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import ObstaclesAvoidClient

        self.client = ObstaclesAvoidClient()
        self.client.SetTimeout(timeout)
        self.client.Init()
        self.active = False
        self.acquired = False
        if enable_on_startup:
            # Enable before querying: a disabled service may not answer SwitchGet.
            self.enable()
        else:
            # Diagnostic sessions must remain read-only.
            self.enabled()

    def enabled(self):
        # Only retry the read-only query on an SDK RPC timeout (3104).
        # Each attempt already waits for the configured RPC timeout.
        for attempt in range(SWITCH_GET_ATTEMPTS):
            code, enabled = self.client.SwitchGet()
            if code != 3104 or attempt == SWITCH_GET_ATTEMPTS - 1:
                break
        if code != 0 or type(enabled) is not bool:
            raise MoveError(code or -1, f'ObstaclesAvoidClient.SwitchGet failed: code={code}, enable={enabled!r}')
        return enabled

    def enable(self):
        code = self.client.SwitchSet(True)
        if code != 0:
            raise MoveError(code, f'ObstaclesAvoidClient.SwitchSet(True) failed: {code}')
        if not self.enabled():
            raise MoveError(-1, 'Go2 obstacle avoidance did not turn on')

    def start(self):
        if self.active:
            return
        if not self.enabled():
            self.enable()
        # A timed-out request may have reached the robot. Stop must still try to release it.
        self.active = True
        code = self.client.UseRemoteCommandFromApi(True)
        if code != 0:
            raise MoveError(code, f'ObstaclesAvoidClient.UseRemoteCommandFromApi(True) failed: {code}')
        self.acquired = True

    def move(self, vx, yaw, *, vy=0.):
        if not self.acquired:
            raise RuntimeError('Go2 avoidance command source has not been acquired')
        code = self.client.Move(vx, vy, yaw)
        if code != 0:
            raise MoveError(code, f'ObstaclesAvoidClient.Move send failed: {code}')
        return code

    def stop(self):
        if not self.active:
            return 0
        self.acquired = False
        try:
            move_code = self.client.Move(0., 0., 0.)
        finally:
            release_code = self.client.UseRemoteCommandFromApi(False)
            if release_code == 0:
                self.active = False
        return release_code or move_code
