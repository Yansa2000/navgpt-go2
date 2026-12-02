"""Model-facing motion feedback; raw commands belong in the robot journal."""
from .places import compact_trajectory


def motion_summary(result):
    out = dict(result)
    if 'moves' in out:
        out['move_count'] = len(out.pop('moves'))
    if 'trajectory' in out:
        trace = out['trajectory']
        out['trajectory'] = compact_trajectory(
            (sample['x'], sample['y']) if isinstance(sample, dict) else sample for sample in trace)
    if 'predictions' in out:
        out['prediction_count'] = len(out.pop('predictions'))
    return out
