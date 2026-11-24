"""Private route constraints for long navigation and patrol evaluation."""
import math


def distance(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def validate_task(task):
    if task.get("type") not in ("route", "patrol"):
        raise ValueError("task.type must be route or patrol")
    checkpoints = task.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError("Route tasks need private evaluation checkpoints")
    for p in checkpoints:
        if not isinstance(p, list) or len(p) != 3 or not all(math.isfinite(float(v)) for v in p):
            raise ValueError("Invalid route checkpoint")
    if task.get("order", "forward") not in ("forward", "either"):
        raise ValueError("task.order must be forward or either")
    radius = float(task.get("checkpoint_radius_m", 3.0))
    minimum = float(task.get("min_path_length_m", 0.0))
    reference = float(task.get("reference_length_m", 0.0))
    if not math.isfinite(reference) or reference <= 0:
        raise ValueError("Route tasks need a positive reference_length_m")
    if not math.isfinite(radius) or radius <= 0 or not math.isfinite(minimum) or minimum < 0:
        raise ValueError("Invalid route evaluation thresholds")
    if task["type"] == "patrol" and (len(checkpoints) < 3 or minimum <= 0):
        raise ValueError("Patrol needs at least three checkpoints and a positive minimum length")


def route_progress(path, task, geodesic=None):
    """Ordered checkpoint visits; both circuit directions may be accepted.

    Check Euclidean proximity first, then walkable distance to avoid counting
    a visit through a wall. Coordinates remain evaluator-private.
    """
    validate_task(task)
    radius = float(task.get("checkpoint_radius_m", 3.0))
    checkpoints = task["checkpoints"]
    orders = [checkpoints]
    if task.get("order") == "either":
        orders.append(list(reversed(checkpoints)))
    best = (0, None)
    for order in orders:
        count, completed_at = 0, None
        for index, p in enumerate(path):
            if distance(p, order[count]) <= radius and (geodesic is None or geodesic(p, order[count]) <= radius):
                count += 1
                if count == len(order):
                    completed_at = index
                    break
        if count > best[0] or (count == best[0] and completed_at is not None and
                               (best[1] is None or completed_at < best[1])):
            best = count, completed_at
    return {"visited": best[0], "total": len(checkpoints),
            "completion": best[0] / len(checkpoints), "completed_at": best[1]}
