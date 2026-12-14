"""Pure walked-place graph shared by simulation and real odometry (stdlib only)."""
import math


def derive_places(path, spacing_m=2.5, snap_frac=0.6, jump_m=0.5, max_nodes=64, *, axes=(0, 2), details=False,
                  turn_deg=None, turn_min_m=1.0, semantic_indices=(), break_indices=(), semantic_radius_m=0.75):
    """Derive the place graph from an agent path. Pure function, no simulator.

    Nodes are DERIVED, never stored, because ``_agent_path`` is append-only within
    an episode: the graph is a function of the path, so there is no per-episode
    state to reset and a VLA rollout's teleport hops build it for free.

    In distance mode (turn_deg=None), two invariants hold:

    * **Prefix stability.** Node *k* is created by a predicate over ``path[:i+1]``
      alone, and nodes are immutable and append-only, so the node list from a
      later call is always a prefix-extension of an earlier one — an id never
      means two different places within one episode.
      FOUR CHANGES WOULD BREAK IT AND MUST NOT BE MADE: a centred or lookahead
      window in the creation test; a centroid or merge pass; any threshold that
      depends on the finished graph; or hiding a node from the listing on a
      property that changes over time (an id the agent has already used must keep
      working).
    * **Coverage.** Every path point is within ``spacing_m`` of some node — either
      the nearest was already close enough, or a node was created at that very
      point. Consequence: *replaying recorded points can never create a node*, so
      a retrace is graph-neutral by construction.

    ``jump_m`` suppresses edges across teleports. Real movement primitives never
    exceed 0.29 m per recorded point; a ``go_back_to_waypoint`` warp shows up as a
    single long segment. Joining its ends would assert a walkable connection that was never
    demonstrated, so the transition still moves ``current`` but records no edge.
    ``break_indices`` applies the same rule at explicitly identified sample gaps.

    Returns ``{"nodes": [...], "edges": [...], "current": id}`` where each node is
    ``{"id", "position", "visits", "path_index"}`` and each edge is
    ``{"a", "b", "arc_m", "span"}`` — ``span`` being the path-index range of the
    shortest traversal observed for that pair, which is what lets a retrace replay
    real points instead of cutting a chord through a wall.
    """
    # turn_deg enables sparse key places. Decisions use only the current prefix;
    # semantic indices must be appended when the robot is actually at that pose.
    # max_nodes <= 0 means unlimited; existing IDs/positions are never recycled.
    if not path:
        return {"nodes": [], "edges": [], "current": None}

    def xz(a, b):
        return math.hypot(float(a[axes[0]]) - float(b[axes[0]]), float(a[axes[1]]) - float(b[axes[1]]))

    spacing = float(spacing_m)
    snap = float(snap_frac) * spacing
    jump = float(jump_m)

    nodes = [{"id": 0, "position": list(map(float, path[0])), "visits": 1,
              "path_index": 0}]
    edges = {}
    current = 0
    left_index = 0          # where the robot left `current`
    arc = 0.0
    clean = True            # no teleport warp since leaving `current`
    semantic_indices = set(semantic_indices)
    break_indices = set(break_indices)
    heading = None
    sample_index = 0
    if turn_deg is not None:
        nodes[0]['kind'] = 'start'

    def link(a, b, length, span):
        key = (a, b) if a < b else (b, a)
        prev = edges.get(key)
        # Keep the SHORTEST traversal ever seen for a pair: that is what makes
        # routing beat naive retracing.
        if prev is None or length < prev["arc_m"]:
            edges[key] = {"arc_m": round(float(length), 3), "span": list(span)}

    assignments = [0] if details else None
    for i in range(1, len(path)):
        seg = xz(path[i - 1], path[i])
        arc += seg
        if seg > jump or i in break_indices:
            clean = False
            heading, sample_index = None, i

        turned = False
        if turn_deg is not None and xz(path[sample_index], path[i]) >= turn_min_m:
            dx = float(path[i][axes[0]]) - float(path[sample_index][axes[0]])
            dy = float(path[i][axes[1]]) - float(path[sample_index][axes[1]])
            direction = math.atan2(dy, dx)
            if heading is not None:
                delta = math.atan2(math.sin(direction-heading), math.cos(direction-heading))
                turned = abs(math.degrees(delta)) >= turn_deg
            if heading is None or turned:
                heading = direction
            sample_index = i

        best, best_d = None, None
        for n in nodes:
            d = xz(path[i], n["position"])
            if best_d is None or d < best_d:
                best, best_d = n, d

        semantic = i in semantic_indices
        if best_d <= (semantic_radius_m if semantic else snap) and best["id"] != current:
            if clean:
                link(current, best["id"], arc, (left_index, i))
            best["visits"] += 1
            current, left_index, arc, clean = best["id"], i, 0.0, True
        create = (best_d > (semantic_radius_m if semantic else spacing) and
                  (semantic or turn_deg is None or turned))
        if create and (int(max_nodes) <= 0 or len(nodes) < int(max_nodes)):
            new = {"id": len(nodes), "position": list(map(float, path[i])),
                   "visits": 1, "path_index": i}
            nodes.append(new)
            if turn_deg is not None:
                new['kind'] = 'semantic' if semantic else 'turn'
            if clean:
                link(current, new["id"], arc, (left_index, i))
            current, left_index, arc, clean = new["id"], i, 0.0, True

        if details:
            assignments.append(current)

    result = {
        "nodes": nodes,
        "edges": [{"a": a, "b": b, **v} for (a, b), v in sorted(edges.items())],
        "current": current,
    }
    if details:
        result.update(current_index=left_index, current_arc_m=arc,
                      current_clean=clean, assignments=assignments)
    return result


def place_route(graph, start_id, goal_id):
    """Cheapest walked route between two places: Dijkstra over edge arcs.

    Returns ``(ids, metres)`` or ``(None, None)`` if the goal is unreachable —
    which happens exactly when every path between them ran through a teleport
    warp whose edge was suppressed, and refusing is then the honest answer.
    """
    if start_id == goal_id:
        return [start_id], 0.0
    adj = {}
    for e in graph["edges"]:
        adj.setdefault(e["a"], []).append((e["b"], e["arc_m"]))
        adj.setdefault(e["b"], []).append((e["a"], e["arc_m"]))
    dist = {start_id: 0.0}
    prev = {}
    seen = set()
    while True:
        node = min((n for n in dist if n not in seen), key=lambda n: dist[n],
                   default=None)
        if node is None:
            return None, None
        if node == goal_id:
            break
        seen.add(node)
        for nxt, w in adj.get(node, ()):
            if nxt in seen:
                continue
            if nxt not in dist or dist[node] + w < dist[nxt]:
                dist[nxt] = dist[node] + w
                prev[nxt] = node
    route = [goal_id]
    while route[-1] != start_id:
        route.append(prev[route[-1]])
    route.reverse()
    return route, round(dist[goal_id], 3)
