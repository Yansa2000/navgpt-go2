"""Shared Go2 call budgets and navigation limits (no hardware imports)."""
import math
from contextlib import contextmanager
from .avoidance import SWITCH_GET_ATTEMPTS

DEFAULT_TOOL_TIMEOUT_S = 660
NAVIGATION_FAILURE_LIMIT = 5
PLACE_PAGE_SIZE = 24


def move_timeout_s(config):
    # Two SwitchGet queries, SwitchSet and API acquisition; acknowledged
    # RPCs each have a send and reply timeout, followed by one velocity send.
    return (4 * SWITCH_GET_ATTEMPTS + 5) * config['rpc_timeout_s'] + .5


def avoidance_startup_timeout_s(config):
    # SwitchSet followed by a confirmed SwitchGet (including timeout retries).
    return max(config.get('ssh', {}).get('startup_timeout_s', 15),
               2 * (1 + SWITCH_GET_ATTEMPTS) * config['rpc_timeout_s'] + .5)


def stop_rpc_timeout_s(config):
    return 3 * config['rpc_timeout_s'] + .3


def stop_budget_s(config):
    # Include a pending move, a stop RPC and fresh stationary feedback.
    return move_timeout_s(config) + stop_rpc_timeout_s(config) + config['stop_timeout_s'] + 1


def tool_timeout_s(config):
    execution = max(config['action_timeout_s'], config['frame_timeout_s'],
                    config.get('vla_call_timeout_s', 0) if config.get('vla_enabled') else 0)
    budget = execution + 2 * (stop_rpc_timeout_s(config) + config['stop_timeout_s']) + config['frame_timeout_s'] + 10
    return math.ceil(budget / 10) * 10


def startup_timeout_s(config):
    ssh = config.get('ssh', {})
    return (20 + ssh.get('startup_timeout_s', 15) + avoidance_startup_timeout_s(config)
            + 3 * ssh.get('clock_timeout_s', config['rpc_timeout_s']) + config['frame_timeout_s'] + 10)


@contextmanager
def bounded_lock(lock, timeout):
    if not lock.acquire(timeout=max(0., timeout)):
        raise TimeoutError('control command lock timeout')
    try:
        yield
    finally:
        lock.release()
