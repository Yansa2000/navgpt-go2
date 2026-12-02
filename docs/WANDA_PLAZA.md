# Wanda Plaza patrol tasks

Profiles: `configs/experiments/vln/wanda_plaza_codex.yaml` and
`wanda_plaza_qwen.yaml`. Both use the complete original Gaussian point cloud,
not the one-million-point subset. Environment port is 9500; VLA port is 8000;
Qwen port is 8001. The environment can render on GPU 1 while the existing VLA
uses GPU 0. Run one episode at a time against that shared VLA service.

## Assets and coordinates

Assets are referenced through symlinks under `data/scenes/wanda_plaza/`; no
files under `/mnt/share/data/3dgs_1015` were modified. `manifest.json` records
verified SHA256 hashes for the original Gaussian, registered mesh, supplied
NavMesh and copied G-to-H transform. `environment.scene_root` overrides the
shared scene16/56/58 root. `environment.gaussian_transform` aligns the raw GS
camera with the mesh/NavMesh frame without rewriting 8.2 GB of Gaussian data.
All episode/GT/navigation coordinates are H-frame, Y-up; quaternions are XYZW.

The supplied NavMesh is from
`derived/outdoor_aligned_v2/navigation/a1.navmesh` and its matching mesh is
`derived/outdoor_aligned_v2/mesh/scene.glb`. Movement is constrained by this
mesh-derived NavMesh; the GLB is not an additional live Bullet collision body.
NavMesh baked radius is 0.3744, height 0.4, max climb 0.08, max slope 25 degrees.
Camera height is independently set to 1.25. Physical scale is inherited as
1 unit = 1 m but was not confirmed by the asset producer; registration remains
`candidate`. Native street panoramas have been visually reviewed; this is not
an independent metric alignment certification.

The provided NavMesh divides the full mall perimeter into disconnected islands.
These tasks stay on the connected eastern pavement (island 2), and explicitly
request out-and-back patrols. They do not claim a full circuit around the mall.
Reviewed panoramas are in `outputs/wanda_plaza_survey/survey_0.jpg` through
`survey_3.jpg`. Landmark samples include the red promotional barriers, a yellow
guard booth, the northern glass entrance, and Yongqi salon with a red carpet.

## Episodes

Runtime instructions are concise English, with Chinese review text in the
annotation and index CSV. Distances include the return leg.

| Index | Instruction (Chinese review text) | Reference length |
| --- | --- | ---: |
| 0 | 沿万达广场外侧步道巡逻至铺红地毯的永琪店门口，再沿原路返回出发点。 | 484.96 m |
| 1 | 从永琪店门口沿商场外侧步道巡逻至黄色岗亭，再沿原路返回永琪店门口。 | 197.95 m |
| 2 | 沿万达广场外侧步道巡逻至黄色岗亭，再沿原路返回出发点。 | 287.01 m |

Episodes 0 and 2 start/finish at `[61.83338, -12.49741, -68.69462]` beside the
promotional barriers. Episode 1 starts/finishes at
`[34.02572, -12.30609, 140.05168]` beside Yongqi. Their initial rotations, exact
coordinates, instructions and GT counts are in
`data/tasks/wanda_plaza_patrol_index.csv`.

Authoring anchors are in `_spec.json`; runtime episodes in `_episodes.json`;
dense references in `_gt.json`; generation/scoring checks in `_validation.json`.
The files share prefix `data/tasks/wanda_plaza_patrol`. GT point counts are
5,189, 2,262 and 2,928 (10,379 total), sampled with at most 0.1 m spacing and
checked against NavMesh `try_step`. The task requires three private ordered
checkpoint visits, minimum travel of 80% of reference length, and STOP within
3 m of the starting point. An immediate STOP fails. Coordinates/checkpoints
are not supplied to the high-level model. The reference does not certify that
the model will navigate successfully or retrace the same pavement exactly.

## Start an evaluation

From `/home/ys/code/NavGPT-3`, in an environment terminal:

```bash
export CFG=configs/experiments/vln/wanda_plaza_qwen.yaml
/home/ys/.conda/envs/habitat-gs/bin/python -m navgpt.environment --config "$CFG" --gpu 1
```

Full Gaussian parsing takes approximately four minutes at cold service startup
on this machine. A missing semantic-annotation warning is expected for these
RGB/geometry-only assets. Wait for the service to become ready.

In another terminal, reuse VLA 8000 if it is already running and idle. Otherwise
start it with:

```bash
export CFG=configs/experiments/vln/wanda_plaza_qwen.yaml
.envs/vla-cu128/bin/python -m navgpt.vla --config "$CFG" --gpu 0
```

Then run the shorter patrol first:

```bash
export CFG=configs/experiments/vln/wanda_plaza_qwen.yaml
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
.envs/planner/bin/navgpt check-data --config "$CFG"
.envs/planner/bin/navgpt preflight --config "$CFG"
.envs/planner/bin/navgpt run --config "$CFG" --episodes 1
.envs/planner/bin/navgpt view --port 8080 --run wanda_plaza_qwen
```

With the viewer on 8080, episode 1 is at
`http://127.0.0.1:8080/run/wanda_plaza_qwen/ep/1`.
Use `--episodes 0-2` for all three or change the profile suffix to `codex` and
use viewer run `wanda_plaza_codex`. Existing scene56 environment 9400 remains
independent; starting Wanda on 9500 does not require stopping it.

The local Qwen deployment reported a 65,536-token context limit in the
2026-11-23 scene56 ep2 run. That run failed after 25 turns with HTTP 400 because
its prompt plus 2,048 reserved output tokens exceeded the limit. Long patrols
can encounter this runtime limitation; these task files do not alter context
management or guarantee completion. A generated GT success check validates
route/scoring consistency, not model navigation performance.

To regenerate after reviewing/editing landmarks or instructions:

```bash
/home/ys/.conda/envs/habitat-gs/bin/python -m navgpt.environment.build_tasks \
  --config configs/experiments/vln/wanda_plaza_qwen.yaml \
  --spec data/tasks/wanda_plaza_patrol_spec.json --prefix wanda_plaza_patrol \
  --previews outputs/wanda_plaza_patrol_tasks --gpu 1
```
