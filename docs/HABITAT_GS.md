# Habitat-GS environment

NavGPT's Environment can render `.gs.ply` and `.3dgs.ply` scenes using
Habitat-GS. The Planner and VLA HTTP protocols stay the same. Use an existing
Habitat-GS installation; stock Habitat-Sim cannot render Gaussian assets.
The default `environment.backend: habitat` continues to support mesh experiments.

## Configure the service

In `configs/paths.yaml` on this machine:

```yaml
data:
  scenes: /mnt/data/datasets/gs_scenes
  gs_scene_dataset: /mnt/data/datasets/gs_scenes/val.scene_dataset_config.json
python:
  environment: /home/ys/.conda/envs/habitat-gs/bin/python
  vla: .envs/vla/bin/python
```

In the experiment (already set in `scene58_codex.yaml`):

```yaml
environment:
  backend: habitat_gs
  scene_dataset_config: gs_scene_dataset
  url: http://127.0.0.1:9200
```

`scene_dataset_config` also accepts a file path directly. NavGPT selects modern
`CameraSensorSpec` for Habitat-GS and keeps legacy `SensorSpec` compatibility.
The forward RGB sensor and four simultaneous panorama RGB/depth pairs retain
their configured dimensions, FOV, camera height and directions. Depth remains
the Habitat sensor's axial depth in metres, used by the scan and observed map.
GS animation is disabled for this static scene backend.

The scene file is `environment.scene_root / episode.scene_id`, falling back to
`data.scenes` when the experiment does not specify a root. With the root above,
custom episode IDs should look like `val/scene58/scene58.gs.ply`. The supplied
GS dataset instead uses `gs_scenes/val/...`; use `/mnt/data/datasets` as its
scene root, or strip the leading `gs_scenes/` when preparing custom episodes.
Do not change only the root without checking the IDs.

NavMesh names strip the compound suffix: `scene58.gs.ply` uses
`scene58.navmesh`, as does `scene58.mesh.ply`. GS scenes require an existing,
loadable NavMesh and never try to reconstruct it from Gaussian primitives.
The data checker uses the same naming rule. `/health` reports the backend,
scene root and scene dataset config, which `navgpt launch` checks before reusing
an existing service.

## Check rendering without models

From the repository root, run:

```bash
/home/ys/.conda/envs/habitat-gs/bin/python -m navgpt.environment.smoke \
  --episodes-file /mnt/data/datasets/gs_scenes/episodes/vln/val/val.json.gz \
  --scene-root /mnt/data/datasets \
  --scene-dataset-config /mnt/data/datasets/gs_scenes/val.scene_dataset_config.json \
  --episode-index 0 --gpu 0 --output outputs/gs_smoke
```

This isolates one source episode in a temporary file, loads its GS scene and
NavMesh, saves forward and four panorama images, validates depth and RGB-D map
projection, moves forward, turns left, and writes `report.json` with sensor
shapes, depth ranges, poses and geodesic metrics. It makes no model calls.
The selected start can face an obstacle; inspect the reported poses/collisions
instead of assuming every forward command advances exactly 0.25 m.

`--episode-index` selects an index in the source annotation list. Sampling an
episode from another scene also checks another GS asset. The smoke check does
not convert the dataset into a benchmark or create dense ground truth.

## Run your experiment

The outdoor experiment now selects ten custom tasks in `scene58`:

```yaml
# configs/paths.yaml
data:
  scenes: /mnt/data/datasets/gs_scenes
  gs_scene_dataset: /mnt/data/datasets/gs_scenes/val.scene_dataset_config.json
```

```yaml
# configs/experiments/vln/scene58_codex.yaml
dataset:
  name: r2r
  split: scene58_custom
  episodes: all
  episodes_file: /home/ys/code/NavGPT-3/data/tasks/scene58_episodes.json
  ground_truth_file: /home/ys/code/NavGPT-3/data/tasks/scene58_gt.json
```

`r2r` selects the annotation format. Because the episode and GT files are
explicit, neither `data.r2r` nor `data.rxr` is read. Episode/GT aliases under
`episodes` in `paths.yaml` remain supported for other deployments, but these
custom scene profiles use direct paths in their experiment YAML.

Validate the selected tasks and start their environment:

```bash
CFG=configs/experiments/vln/scene58_codex.yaml
.envs/planner/bin/navgpt check-data --config "$CFG"
/home/ys/.conda/envs/habitat-gs/bin/python -m navgpt.environment --config "$CFG" --gpu 0
```

The supplied `gs_scenes/episodes/vln/val/val.json.gz` has episode IDs repeated
across scenes. Current benchmark loading requires globally unique episode IDs
and a separate dense GT mapping. Its sparse `reference_path` is not imported as
dense GT. The smoke command deliberately isolates one episode so these dataset
preparation requirements do not prevent checking the environment.

Model-backed runs also require the VLA service and Planner login. Dataset
creation and validation make no model calls.

## Custom scene58 tasks

The authored source is `data/tasks/scene58_task_spec.json`. It contains reviewed
landmark anchors, route anchors, short English instructions and Chinese
translations. The model receives `instruction.instruction_text` (English);
`instruction_zh` is a review aid. All tasks stay in the same GS scene, with
globally unique IDs `scene58_001` through `scene58_010`. Initial headings face
the first leg. The tasks cover both sides of the tree-lined park, the hedge
cross-path, terrace benches, stone-railed steps and the street-edge flower bed.

The generator finds a NavMesh shortest path between each consecutive reviewed
route anchor, densifies every segment to about 0.1 m, and projects samples onto
the actual NavMesh surface. This projection matters on slopes: the pathfinder's
sparse corner heights alone do not describe every change in ground height.
Every sample must be navigable, and `PathFinder.try_step` must reach every next
sample within 3 cm. The validation JSON records measured spacing and errors.

Rebuild episodes and dense GT, optionally rendering route review sheets:

```bash
/home/ys/.conda/envs/habitat-gs/bin/python -m navgpt.environment.build_tasks \
  --config configs/experiments/vln/scene58_codex.yaml \
  --spec data/tasks/scene58_task_spec.json \
  --previews outputs/scene58_tasks --gpu 0
```

Outputs:

- `data/tasks/scene58_episodes.json`: instructions, start XYZW rotations, goals
  and sparse reference corners; scene IDs are relative to `data.scenes`.
- `data/tasks/scene58_gt.json`: dense `locations` indexed by episode ID.
- `data/tasks/scene58_validation.json`: route statistics, hashes, data check and
  real-environment goal scoring checks.
- `outputs/scene58_tasks/scene58_*.jpg`: start, two route samples and goal views.
- `outputs/scene58_tasks/routes_overview.png`: individual route diagrams.

The previews and reference geometry are authoring artifacts, never observations
provided to the model. Goal checks place the robot at each annotated goal and
confirm success under the existing 3 m rule; they do not measure model navigation
success. These are custom test tasks, not official R2R validation episodes.

The NavMesh also permits some lawn regions. Reference routes deliberately use
the reviewed paved walkways, so they can be longer than the unrestricted
start-to-goal geodesic. nDTW follows the dense reference, while the unchanged SPL
metric uses the unrestricted NavMesh geodesic. Even a faithful reference rollout
can therefore have SPL below 1; both distances are recorded in the validation
file. Instructions and terrain are visually reviewed, but GS reconstruction can
still blur vegetation and leave holes in distant objects.

If HTTP proxy variables are set, exclude the local Environment and VLA services
before launching the Planner:

```bash
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
```

## Regression checks

```bash
.envs/planner/bin/python -m unittest discover -s tests -v
/home/ys/.conda/envs/habitat-gs/bin/python -m unittest discover -s tests -v
```

The environments intentionally have different dependencies: sensor tests run in
the Environment Python, and service reuse tests run in the Planner Python.
Across both commands, all thirteen tests are exercised, including legacy camera
compatibility, missing/unloadable NavMeshes, backend validation and scene config
propagation. The GPU smoke command above checks actual rendering separately.

### Scene57 lawn patrol without dense GT

`configs/experiments/vln/scene57_codex.yaml` and `scene57_qwen.yaml` use the
scene57 assets and an Environment on port 9600. They share three custom patrols
in `data/tasks/scene57_long_patrol_episodes.json`, authored from
`data/tasks/scene57_long_patrol_spec.json`. Episodes 0 and 2 retain the roughly 62 m lawn circuit with instruction
`沿教堂旁草坪的外围巡逻一圈，回到出发点。`. Episode 1 starts on the
stone-paved approach in front of the church at approximately
`[0.19015, 0.43124, 6.97318]`, patrols the wider church grounds for about
319 m, and returns to the same point. Its instruction is
`绕教堂周边园区巡逻一圈，回到出发点。`. Seven private checkpoints check
coverage on multiple sides; either traversal direction is accepted.

These configurations explicitly set `dataset.require_dense_gt: false` and
`ground_truth_file: null`. Goal/STOP and private sparse checkpoint constraints
remain evaluable; nDTW/sDTW are unavailable (`null`). A known missing explicitly
configured GT file is still an error. Other configurations retain the default
requirement for complete dense GT. `check-data` and Planner preflight both honor
the explicit policy. `paths.yaml` needs no scene57-specific entries.

To regenerate episodes and recheck the reference traversal without exporting a
GT file, use the Habitat-GS Python:

```bash
/home/ys/.conda/envs/habitat-gs/bin/python -m navgpt.environment.build_tasks \
  --config configs/experiments/vln/scene57_codex.yaml \
  --spec data/tasks/scene57_long_patrol_spec.json \
  --prefix scene57_long_patrol --no-dense-gt \
  --previews outputs/scene57_review/tasks --gpu 1
```

The builder uses temporary surface samples to check traversability; it saves
only episodes with a sparse reference path/checkpoints, a task spec and a
validation report. The reviewed reference is an authoring/scoring aid, not a
claim that a Planner has completed a patrol. Previews under
`outputs/scene57_review/` are authoring artifacts and are not supplied to the
Planner as an oracle map. Run Codex and Qwen serially when sharing Environment
9600 and VLA 8000.
