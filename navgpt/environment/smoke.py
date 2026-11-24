"""Render and move in one GS episode without a Planner or VLA.

Run with the Habitat-GS Python: ``python -m navgpt.environment.smoke --help``.
The source dataset is read only. One selected episode is isolated so datasets
with per-scene episode IDs can be used without changing their annotations.
This checks the environment, not navigation performance or benchmark GT.
"""

import argparse
import base64
import json
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-file", required=True)
    parser.add_argument("--scene-root", required=True)
    parser.add_argument("--scene-dataset-config", required=True)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", default="outputs/gs_smoke")
    args = parser.parse_args()

    # Match the Environment service's library and GPU setup before importing
    # Habitat or constructing its GL context.
    import os
    from .__main__ import _ensure_runtime_libraries

    _ensure_runtime_libraries("navgpt.environment.smoke")
    os.environ["NAVGPT_GPU_DEVICE_ID"] = str(args.gpu)
    from .datasets import read_json
    from .r2r import R2RCEEnv
    import numpy as np

    source = read_json(args.episodes_file)
    episodes = source["episodes"] if isinstance(source, dict) else source
    if not 0 <= args.episode_index < len(episodes):
        parser.error("episode-index must be between 0 and {}".format(len(episodes) - 1))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    def save(name, payload):
        (output / name).write_bytes(base64.b64decode(payload))

    def checked(result):
        if result.get("error"):
            raise RuntimeError(result["error"])
        return result

    with tempfile.TemporaryDirectory(prefix="navgpt-gs-smoke-") as temporary:
        episode_file = Path(temporary) / "episode.json"
        episode_file.write_text(json.dumps({"episodes": [episodes[args.episode_index]]}))
        env = R2RCEEnv(
            scene_root=args.scene_root, episodes_file=str(episode_file),
            backend="habitat_gs", scene_dataset_config=args.scene_dataset_config,
        )
        try:
            metadata = checked(env.set_episode_by_index(0))
            forward = checked(env.observe())
            save("forward.png", forward["rgb"])
            panorama = checked(env.observe_pano())
            for name, payload in panorama["raw_views"].items():
                save(name + ".png", payload)
                save(name + "_labelled.png", panorama["views"][name])
            save("map.png", checked(env.observed_map())["png"])

            def inspect_sensors():
                observations = env._sim.get_sensor_observations()
                report = {}
                for name, values in observations.items():
                    array = np.asarray(values)
                    stats = {"shape": list(array.shape), "dtype": str(array.dtype)}
                    if name.startswith("pano_depth_"):
                        valid = array[np.isfinite(array) & (array > 0)]
                        if array.ndim != 2 or not valid.size:
                            raise RuntimeError("Invalid depth sensor: " + name)
                        stats.update(min_m=float(valid.min()), max_m=float(valid.max()))
                    report[name] = stats
                if env._cmap_n is None or not np.any(env._cmap_n):
                    raise RuntimeError("RGB-D projection produced no observed map cells")
                return report

            sensors = env._submit(inspect_sensors)
            before = checked(env.agent_state())
            checked(env.step(1))
            after_forward = checked(env.agent_state())
            checked(env.step(2))
            after_turn = checked(env.agent_state())
            save("after_move.png", checked(env.observe())["rgb"])
            report = {
                "backend": env.backend, "scene_id": metadata["scene_id"],
                "source_episode_index": args.episode_index,
                "sensors": sensors,
                "scan_valid_bins": sum(value is not None for value in panorama["scan"]),
                "before": before, "after_forward": after_forward, "after_turn": after_turn,
                "metrics": checked(env.evaluate()),
                "note": "Environment smoke check only; no Planner/VLA or dense GT scoring.",
            }
            (output / "report.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
        finally:
            env.close()


if __name__ == "__main__":
    main()
