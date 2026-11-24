"""Build single-scene episodes and dense NavMesh GT from a reviewed task spec.

Run in the Habitat-GS Python with ``python -m navgpt.environment.build_tasks``.
Instructions and landmark anchors are authored in the spec, never generated
from shortest-path coordinates. Rendering is optional and makes no model calls.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output-dir", default="data/tasks")
    parser.add_argument("--prefix", default="scene58")
    parser.add_argument("--previews", help="save rendered route review sheets in this directory")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--no-dense-gt", action="store_true", help="validate routes but do not write a dense GT file")
    args = parser.parse_args()

    from .__main__ import _ensure_runtime_libraries
    _ensure_runtime_libraries("navgpt.environment.build_tasks")
    import os
    os.environ["NAVGPT_GPU_DEVICE_ID"] = str(args.gpu)
    import habitat_sim
    import numpy as np
    from ..settings import load
    from .datasets import check_dataset
    from .scenes import navmesh_path, validate_scene_backend

    options = load(args.config, args.paths).environment_options()
    spec_path = Path(args.spec)
    spec = json.loads(spec_path.read_text())
    relative_scene = Path(spec["scene_id"])
    if relative_scene.is_absolute() or ".." in relative_scene.parts:
        raise ValueError("spec.scene_id must be relative to data.scenes")
    scene = Path(options["scene_root"]) / relative_scene
    validate_scene_backend(scene, options["backend"])
    if not scene.is_file():
        raise FileNotFoundError(str(scene))
    mesh = navmesh_path(scene)
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(str(mesh)) or not pf.is_loaded:
        raise RuntimeError("Cannot load NavMesh: " + str(mesh))
    spacing = float(spec.get("gt_spacing_m", 0.1))
    if not 0 < spacing <= 0.25:
        raise ValueError("gt_spacing_m must be positive and at most 0.25 m")

    anchors = {}
    for name, entry in spec["anchors"].items():
        requested = np.array(entry["position"], dtype=np.float32)
        point = np.asarray(pf.snap_point(requested), dtype=np.float64)
        if not np.all(np.isfinite(point)) or np.linalg.norm(point - requested) > 0.5:
            raise ValueError("Anchor is too far from the NavMesh: " + name)
        anchors[name] = {**entry, "position": point.tolist(),
                         "snap_distance_m": float(np.linalg.norm(point - requested))}

    def shortest(start, goal):
        path = habitat_sim.ShortestPath()
        path.requested_start = np.array(start, dtype=np.float32)
        path.requested_end = np.array(goal, dtype=np.float32)
        if not pf.find_path(path) or not math.isfinite(path.geodesic_distance):
            raise ValueError("No navigable path between {} and {}".format(start, goal))
        return [np.array(p, dtype=np.float64) for p in path.points], float(path.geodesic_distance)

    def rotation(points, index):
        # Habitat looks along -Z; dataset quaternions are [x, y, z, w].
        a, b = (points[index], points[index + 1]) if index + 1 < len(points) else (points[index - 1], points[index])
        delta = np.asarray(b) - np.asarray(a)
        yaw = math.atan2(-float(delta[0]), -float(delta[2]))
        return [0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]

    episodes, ground_truth, records = [], {}, []
    seen = set()
    for task in spec["tasks"]:
        episode_id = str(task["episode_id"])
        if episode_id in seen:
            raise ValueError("Duplicate episode_id: " + episode_id)
        seen.add(episode_id)
        names = [task["start"], *task.get("via", []), task["goal"]]
        sparse = []
        for start, goal in zip(names, names[1:]):
            leg, _ = shortest(anchors[start]["position"], anchors[goal]["position"])
            for point in leg:
                if not sparse or np.linalg.norm(point - sparse[-1]) > 1e-6:
                    sparse.append(point)
        if len(sparse) < 2:
            raise ValueError("Task has no travel: " + episode_id)
        dense = [sparse[0]]
        # Interpolate EACH navigable shortest-path segment; never interpolate
        # straight from the episode start to goal through obstacles.
        # Recast's path corners do not include every change of ground height.
        # Project interpolated points back to the mesh to follow its surface.
        surface_adjustments = []
        def surface(point):
            projected = np.asarray(pf.snap_point(np.asarray(point, dtype=np.float32)), dtype=np.float64)
            error = float(np.linalg.norm(projected - point))
            if not np.all(np.isfinite(projected)) or error > 0.5:
                raise ValueError("Reference is too far from the surface: " + episode_id)
            surface_adjustments.append(error)
            return projected

        def append_surface_segment(start, goal, depth=0):
            if np.linalg.norm(goal - start) <= spacing + 1e-6:
                dense.append(goal)
                return
            if depth >= 16:
                raise ValueError("Discontinuous NavMesh surface: " + episode_id)
            middle = surface((start + goal) / 2)
            append_surface_segment(start, middle, depth + 1)
            append_surface_segment(middle, goal, depth + 1)

        for start, goal in zip(sparse, sparse[1:]):
            count = max(1, int(math.ceil(float(np.linalg.norm(goal - start)) / spacing)))
            for i in range(1, count + 1):
                append_surface_segment(dense[-1], surface(start + (goal - start) * i / count))
        points = np.asarray(dense, dtype=np.float32)
        if not all(pf.is_navigable(point, 0.05) for point in points):
            raise ValueError("GT leaves the NavMesh: " + episode_id)
        projection_error = max(float(np.linalg.norm(np.asarray(pf.snap_point(point)) - point)) for point in points)
        motion_error = max(float(np.linalg.norm(np.asarray(pf.try_step(a, b)) - b))
                           for a, b in zip(points, points[1:]))
        if max(projection_error, motion_error) > 0.03:
            raise ValueError("GT is not traversable for {}: snap={}, step={}".format(
                episode_id, projection_error, motion_error))
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        _, geodesic = shortest(points[0], points[-1])
        task_type = task.get("task_type", "navigation")
        if task_type not in ("navigation", "route", "patrol"):
            raise ValueError("Unknown task_type: " + task_type)
        if geodesic <= 6.0 and task_type != "patrol":
            raise ValueError("Task starts too close to its goal: " + episode_id)
        if task_type == "patrol" and geodesic > 0.1:
            raise ValueError("Patrol must return to its exact starting point")
        if len(task["instruction"].split()) > 40:
            raise ValueError("Instruction is too detailed: " + episode_id)
        episodes.append({
            "episode_id": episode_id, "scene_id": str(relative_scene),
            "start_position": points[0].tolist(), "start_rotation": rotation(points, 0),
            "goals": [{"position": points[-1].tolist(), "radius": 3.0}],
            "instruction": {"instruction_text": task["instruction"], "language": task.get("language", "en-US"),
                            "instruction_zh": task.get("instruction_zh", "")},
            "reference_path": [point.tolist() for point in sparse],
            "info": {"geodesic_distance": geodesic, "reference_length_m": float(lengths.sum()),
                     "start_landmark": task["start"], "goal_landmark": task["goal"]},
        })
        if task_type != "navigation":
            from .task_scoring import validate_task
            checkpoint_names = task.get("checkpoints", task.get("via", []))
            annotation = {"type": task_type,
                          "checkpoints": [anchors[n]["position"] for n in checkpoint_names],
                          "order": task.get("checkpoint_order", "either" if task_type == "patrol" else "forward"),
                          "checkpoint_radius_m": float(task.get("checkpoint_radius_m", 3.0)),
                          "min_path_length_m": float(lengths.sum()) * float(task.get("minimum_length_fraction", 0.8)),
                          "reference_length_m": float(lengths.sum())}
            validate_task(annotation)
            episodes[-1]["task"] = annotation
        ground_truth[episode_id] = {"locations": points.tolist()}
        records.append({
            "episode_id": episode_id, "start": task["start"], "goal": task["goal"],
            "route_anchors": names, "instruction_words": len(task["instruction"].split()),
            ("validation_points" if args.no_dense_gt else "gt_points"): len(points),
            "reference_length_m": float(lengths.sum()),
            "shortest_geodesic_m": geodesic, "max_spacing_m": float(lengths.max()),
            "max_navmesh_projection_error_m": projection_error,
            "max_height_surface_adjustment_m": max(surface_adjustments),
            "max_try_step_error_m": motion_error, "all_points_navigable": True,
            "task_type": task_type,
        })

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    episode_file, gt_file = (output / (args.prefix + suffix) for suffix in ("_episodes.json", "_gt.json"))
    episode_file.write_text(json.dumps({"episodes": episodes}, ensure_ascii=False, indent=2) + "\n")
    if args.no_dense_gt:
        gt_file = None
    else:
        gt_file.write_text(json.dumps(ground_truth, separators=(",", ":")) + "\n")
    dataset_check = check_dataset(
        dataset="r2r", data_root=None, scene_root=options["scene_root"],
        split=spec["name"], episodes_file=episode_file, gt_file=gt_file,
        backend=options["backend"], scene_dataset_config=options["scene_dataset_config"],
        require_dense_gt=not args.no_dense_gt,
    )
    report = {"scene_id": str(relative_scene), "gt_spacing_m": spacing,
              "dense_gt_written": not args.no_dense_gt,
              "gt_method": "NavMesh shortest paths between reviewed walkway anchors, sampled per segment",
              "success_distance_m": 3.0,
              "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
              "navmesh_sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(),
              "anchors": anchors, "episodes": records, "dataset_check": dataset_check}

    if args.previews:
        from PIL import Image, ImageDraw
        from .r2r import R2RCEEnv
        import base64
        import io

        previews = Path(args.previews)
        previews.mkdir(parents=True, exist_ok=True)
        env = R2RCEEnv(
            scene_root=options["scene_root"], episodes_file=str(episode_file), gt_file=str(gt_file) if gt_file else None,
            split=spec["name"], backend=options["backend"],
            scene_dataset_config=options["scene_dataset_config"], config=options["config"],
        )
        try:
            for index, episode in enumerate(episodes):
                result = env.set_episode_by_index(index)
                if result.get("error"):
                    raise RuntimeError(result["error"])
                points = ground_truth[episode["episode_id"]]["locations"]
                if episode.get("task"):
                    env.step(0)
                    if env.evaluate()["success"]:
                        raise RuntimeError("Untravelled route incorrectly scores success")
                    records[index]["stationary_stop_rejected"] = True
                    env.set_episode_by_index(index)
                sheet = Image.new("RGB", (1024, 1110), "white")
                draw = ImageDraw.Draw(sheet)
                draw.text((10, 8), episode["episode_id"] + " | " + episode["info"]["start_landmark"] + " -> " + episode["info"]["goal_landmark"], fill="black")
                for panel, fraction in enumerate((0, 1 / 3, 2 / 3, 1)):
                    point_index = round((len(points) - 1) * fraction)
                    env.teleport(points[point_index], rotation(points, point_index))
                    rgb = env.observe()["rgb"]
                    image = Image.open(io.BytesIO(base64.b64decode(rgb))).convert("RGB").resize((512, 512))
                    x, y = panel % 2 * 512, 35 + panel // 2 * 535
                    sheet.paste(image, (x, y))
                    draw.text((x + 8, y + 8), ("START", "ROUTE 1/3", "ROUTE 2/3", "GOAL")[panel],
                              fill="yellow", stroke_width=1, stroke_fill="black")
                sheet.save(previews / (episode["episode_id"] + ".jpg"))
                # Independently check the harness's scoring against this GT.
                env.teleport(points[-1], rotation(points, len(points) - 1))
                if episode.get("task"):
                    # Private scoring check using the verified dense reference,
                    # not a claim that a planner successfully drove this route.
                    env._submit(lambda: setattr(env, "_agent_path", [list(p) for p in points]))
                env.step(0)
                metrics = env.evaluate()
                if metrics["success"] != 1.0 or metrics["distance_to_goal"] > 0.02:
                    raise RuntimeError("Goal does not score correctly: " + episode["episode_id"])
                records[index]["goal_success_check"] = True
                records[index]["goal_distance_check_m"] = metrics["distance_to_goal"]
                print("Rendered and checked " + episode["episode_id"], flush=True)
        finally:
            env.close()
        # A compact review map for every route. This oracle geometry is saved
        # only as an authoring artifact, never returned by a navigation tool.
        vertices = np.asarray(pf.build_navmesh_vertices())
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        scale = min(360 / (hi[0] - lo[0]), 400 / (hi[2] - lo[2]))
        def xy(point):
            return (int((point[0] - lo[0]) * scale) + 15,
                    int((point[2] - lo[2]) * scale) + 30)
        overview = Image.new("RGB", (800, 470 * math.ceil(len(episodes) / 2)), "white")
        for index, episode in enumerate(episodes):
            image = Image.new("RGB", (400, 470), "white")
            draw = ImageDraw.Draw(image)
            for triangle in vertices.reshape(-1, 3, 3):
                draw.polygon([xy(point) for point in triangle], fill=(225, 229, 232))
            points = ground_truth[episode["episode_id"]]["locations"]
            draw.line([xy(point) for point in points], fill=(0, 100, 210), width=3)
            for point, color in ((points[0], "green"), (points[-1], "red")):
                x, y = xy(point)
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
            draw.text((8, 7), episode["episode_id"] + " | " + str(round(records[index]["reference_length_m"], 1)) + " m", fill="black")
            draw.text((8, 445), "green: start | red: goal | blue: validated route", fill="black")
            overview.paste(image, (index % 2 * 400, index // 2 * 470))
        overview.save(previews / "routes_overview.png")
    report_file = output / (args.prefix + "_validation.json")
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"episodes": str(episode_file), "ground_truth": str(gt_file) if gt_file else None,
                      "validation": str(report_file), "episode_count": len(episodes),
                      ("validation_points" if args.no_dense_gt else "gt_points"):
                          sum(record["validation_points" if args.no_dense_gt else "gt_points"]
                              for record in records)}, indent=2))


if __name__ == "__main__":
    main()
