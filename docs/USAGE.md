# NavGPT-3 usage reference

Start with the [README](../README.md) for installation, data, checkpoints and a
first run. This reference covers experiment configs, commands, the Planner's
tools, the controlled studies and the service interfaces. All commands run from
the repository root.

## Architecture and naming

The repository uses three executable component names:

- **NavGPT Planner** (`navgpt.planner`) is the semantic decision policy. It
  interprets harness-assembled context, selects registered tools, reasons
  about progress and recovery, and makes the final stop decision. It does not
  own the context store or compilation policy.
- **NavGPT Environment** (`navgpt.environment`) owns Habitat simulator state,
  observations, and simulated movement.
- **NavGPT VLA** (`navgpt.vla`) owns low-level multi-view visual-action
  inference using the **NavGPT3** model and processor.

The **NavGPT-3 harness** owns the model-facing interaction framework. A
**NavGPT-3 Runtime** above the harness governs logical-thread lifecycle,
scheduling, permissions, and motion authority in the wider system design.
This repository contains the harness; the deployment runtime is released
separately.

Process boundaries use `api.py`, orchestration uses `runner.py`, model-visible
functions live in `planner/tools/`, provider adapters live in `planner/runtimes/`,
and checkpoint implementation code lives under `vla/runtime/`.

```text
harness context path ──> NavGPT Planner
          ▲                     │
          │ tool results        │ registered tool call
          │                     v
  route/node state <── MCP capability registry
          ▲                     │
          └── NavGPT Environment┼──> NavGPT VLA
                perception/action     waypoint prediction
```

NavGPT Planner runs on Python 3.10+. NavGPT Environment normally runs in the
older Python environment required by `habitat_sim 0.1.7`. NavGPT VLA runs in a
CUDA/PyTorch environment. Keeping these as HTTP-separated processes avoids an
unmaintainable combined dependency stack.

The control model sees only the navigation information and MCP tools selected by
the configured tool set. Benchmark scoring, when used, is an experimental
wrapper around completed runs rather than a model-visible capability.

The Planner chooses the semantic sequence of registered operations. The harness
shapes that behavior through the active tool set, model-visible context,
schema and argument validation, navigation-state contracts, returned evidence,
and termination semantics. NavGPT Environment commits simulator transitions.

Context management belongs to the harness: what the Planner sees, how it is
presented, and where it came from can be inspected outside the model. Every
episode records its briefing, tool calls, tool results and metrics; the Planner
SDK keeps the conversation itself.


### Repository layout

```text
navgpt/
  cli.py          navgpt launch | run | preflight | merge | view | check-data | check-checkpoint
  launch.py       multi-GPU runs: services per GPU, one shard each, merge
  settings.py     experiment config loading and validation
  planner/        briefings, MCP tools, Claude and Codex runtimes, runner, viewer
  environment/    R2R/RxR loading, Habitat observations, actions, maps, metrics
  vla/            NavGPT3 model, processors, inference service, checkpoint check
configs/
  paths.example.yaml   machine paths template
  experiments/         one self-contained config per experiment
docs/             usage reference, dataset and checkpoint guides
```

## Experiment configs

An experiment config is one self-contained YAML file: a `gpus` list and up to six
sections. The shipped configs list every key below in this order. Unknown sections,
keys or values are an error. The run name, and so the output
directory, is the config's path under `configs/experiments/` joined with
underscores (`representation/astra/heading_up_map.yaml` →
`representation_astra_heading_up_map`) unless `name` is set. Omitting `planner`
runs the VLA alone.

**gpus** — the GPUs `navgpt launch` uses, one shard per entry; default `[0]`.
The shipped configs list `[0, 1, 2, 3, 4, 5, 6, 7]`. A GPU listed twice runs two
shards. `navgpt launch --gpus` overrides it ([multi-GPU runs](#multi-gpu-runs)).

**dataset** — which episodes are run.

| Key | Default | Meaning |
|---|---|---|
| `name` | `r2r` | `r2r` or `rxr` |
| `split` | `val_unseen` | split directory, or a label for `episodes_file` |
| `episodes` | `all` | `all`, or indices such as `0-99` or `3,7` |
| `episodes_file` | — | curated episode file: a key under `episodes` in `paths.yaml`, or a path |
| `ground_truth_split` | — | split whose dense ground truth scores an `episodes_file` |
| `ground_truth_file` | — | explicit dense ground-truth file, or key under `episodes` in `paths.yaml` |
| `languages`, `roles` | `[en-US, en-IN]`, `[guide]` | RxR instruction selection |

**environment** — the Habitat service.

| Key | Default | Meaning |
|---|---|---|
| `url` | `http://127.0.0.1:9200` | service address |
| `backend` | `habitat` | `habitat` for mesh scenes, `habitat_gs` for Gaussian Splatting scenes |
| `scene_dataset_config` | — | Habitat scene dataset JSON path, or a key under `data` in `paths.yaml`; see [Habitat-GS](HABITAT_GS.md) |
| `max_steps` | `500` | episode step limit, shared with the runner |
| `forward_view_px` | `512` | forward camera image size |
| `panorama_view_px` | `400` | size of each panorama view |
| `turn_angle_deg`, `step_size_m`, `allow_sliding` | 15, 0.25, true | VLN-CE action settings; the VLA-only configs turn 30° and stop RxR at 400 steps, as VLNCE-EVAL does |

**vla** — the NavGPT3 service.

| Key | Default | Meaning |
|---|---|---|
| `url` | `http://127.0.0.1:8000` | service address |
| `checkpoint` | `navgpt3-8b` | key under `checkpoints` in `paths.yaml`, or a path |
| `visual_token_budget` | `3072` | visual tokens shared across the multi-view history |
| `frame_cache` | `precompute` | `precompute` or `on_demand` image preprocessing |
| `gpu_memory_fraction` | `0` | cap on this process's GPU memory share (0: none) |
| `seed` | `20260910` | base seed for VLA resets in study runs (plus the episode index) |

**planner** — the model that makes decisions.

| Key | Default | Meaning |
|---|---|---|
| `runtime` | `claude` | `claude` (Claude Agent SDK) or `codex` (Codex SDK) |
| `model` | `claude-opus-5` / `gpt-6-astra` | provider model id; the default follows the runtime |
| `effort` | provider default | reasoning effort: `low`, `medium`, `high` or `xhigh` for either runtime, plus `max` (Claude) or `none`/`minimal` (Codex); the shipped configs use `high` |
| `service_tier` | inherited | Codex service tier |
| `tools` | all eight | the tools the Planner can call ([tool sets](#planner-tools)) |
| `max_turns` | `200` | Planner responses per episode |
| `episode_timeout_s` | `2400` | wall-clock limit per episode |
| `max_budget_usd` | 5 (Claude) / null (Codex) | cost cap per episode; Codex estimates cost but needs null |

**harness** — how the Planner sees and drives the robot.

| Key | Default | Meaning |
|---|---|---|
| `interface` | `standard` | how labels, bearings and the map are drawn ([studies](#controlled-studies)) |
| `review_every` | `0` | VLA steps between Planner reviews of a rollout; 0: only when the VLA stops |
| `route_finding` | true | `navigate_relative` follows the walkable route; false walks straight |
| `vla_steps_per_call` | `200` | step cap on one `navigate_by_instruction` call |

**output**

| Key | Default | Meaning |
|---|---|---|
| `dir` | `outputs` | where run directories are written |
| `save_frames` | false | keep observed frames and an action log for `navgpt view` |

Machine paths live in `configs/paths.yaml` (template: `configs/paths.example.yaml`):
`data.r2r`, `data.rxr` and `data.scenes`; curated episode files under `episodes`;
checkpoint directories under `checkpoints`; optionally `codex_bin`, the Codex CLI
used by the Codex runtime; and optionally `python.environment` and `python.vla`,
the interpreters `navgpt launch` starts the services with (default
`.envs/habitat/bin/python` and `.envs/vla/bin/python`). Every command takes
`--paths` to use another file.

## Commands

| Command | Environment | Purpose |
|---|---|---|
| `navgpt launch --config CFG [--gpus LIST] [--episodes SPEC] [--keep-services]` | Planner | start the services on each GPU, run one shard per GPU, merge |
| `python -m navgpt.environment --config CFG [--port P] [--gpu G] [--blind]` | Habitat | serve the experiment's episodes |
| `python -m navgpt.vla --config CFG [--port P] [--gpu G]` | VLA | serve the experiment's checkpoint |
| `navgpt run --config CFG [--episodes SPEC] [--shard I/N] [--env-url U] [--vla-url U]` | Planner | run or resume the experiment |
| `navgpt preflight --config CFG` | Planner | check services, tools and model without running episodes |
| `navgpt merge --config CFG` | Planner | merge the shards of a sharded run |
| `navgpt view [--output-root DIR] [--host H] [--port P] [--run NAME]` | Planner | read-only result browser |
| `navgpt check-data --config CFG` | Planner | check episodes, dense ground truth and scene files |
| `navgpt check-checkpoint --config CFG` | Planner | check the configured checkpoint's files and tensor names |

`navgpt run` and `navgpt launch` resume from an existing `summary.json`: episodes
with a scored record are kept, and the others, including excluded ones, run again.
Use a new experiment name for changed settings.

## Multi-GPU runs

The Environment and VLA services hold one episode at a time, so parallel runs use
one service pair per shard. `navgpt launch` arranges this from the config:

| Shard | GPU | Environment | VLA | Output |
|---|---|---|---|---|
| *i* of *N* | `gpus[i]` | port of `environment.url` + *i* | port of `vla.url` + *i* | `outputs/<experiment>_s<i>` |

Shard *i* runs every *N*-th episode from *i*, so shards mix scenes. After all
shards finish, the launcher merges them into `outputs/<experiment>`, scored like a
single run. With one GPU it runs unsharded straight into `outputs/<experiment>`.
Tool sets without `navigate_by_instruction` start no VLA services.

- **Memory.** Each VLA service loads the full checkpoint on its GPU, next to that
  GPU's Habitat renderer; there is no model parallelism. List a GPU twice only if
  it can hold two of each.
- **Startup.** Services start in their own interpreters (`python` in
  `paths.yaml`), and the launcher waits up to 40 minutes for every `/health` and
  `/info`. A service that exits during startup stops the launch with the end of
  its log.
- **Reuse.** A service already answering on a shard's port is reused if it serves
  the same dataset, split, episode file, interface, camera and motion settings,
  checkpoint and token budget. Anything else on that port is an error.
  `--keep-services` leaves the started services up for the next launch;
  otherwise they are stopped on exit, including after Ctrl-C.
- **Logs.** `outputs/.launch/<experiment>/` holds `environment_<i>.log`,
  `vla_<i>.log` and `shard_<i>.log`. The launcher prints the finished-episode count
  as it changes; `navgpt view` shows the shards while they run.
- **Failures.** If a shard fails, nothing is merged and the command exits
  non-zero; running it again resumes every shard.

The same layout can be started by hand, for example when the services run on a
different host from the Planner:

```bash
CFG=configs/experiments/vln/navgpt3_astra_r2r.yaml
for i in 0 1 2 3; do
  .envs/habitat/bin/python -m navgpt.environment --config $CFG --port $((9200 + i)) --gpu $i &
  .envs/vla/bin/python -m navgpt.vla --config $CFG --port $((8000 + i)) --gpu $i &
done
# once the services report ready:
for i in 0 1 2 3; do
  .envs/planner/bin/navgpt run --config $CFG --shard $i/4 \
    --env-url http://127.0.0.1:$((9200 + i)) --vla-url http://127.0.0.1:$((8000 + i)) &
done
wait
.envs/planner/bin/navgpt merge --config $CFG
```

## Planner tools

The NavGPT-3 harness gives the Planner eight tools:

- `observe_forward()` returns one full-resolution forward view without movement.
- `observe_panorama()` returns simultaneous front, right, back, and left views
  with direction, bearing, clearance, and pose-relative labels rendered into the
  images.
- `observe_map()` refreshes and returns the observed-only map, route status, and
  chronological node table. It never reveals unseen space, the goal, or the
  reference route.
- `navigate_by_instruction(instruction="")` delegates a route instruction to
  NavGPT VLA. The first call passes the full episode instruction; later
  corrective calls pass a self-contained instruction for the remaining route,
  grounded in the returned observations. An omitted argument resumes the active
  route after a scheduled review pause and otherwise uses the episode instruction.
  It moves the simulated agent, then returns sampled route keyframes, endpoint
  views, execution status, and the observed map (for every VLA tool set except the
  one with waypoint return). VLA
  `should_stop` ends only the delegated leg.
- `navigate_relative(turn_deg, distance_m)` performs charged local motion and
  returns realized motion status plus endpoint views.
- `navigate_to_node(target)` performs a charged return to a visited node or a
  waypoint from the latest VLA rollout and returns updated views/map/status.
- `annotate_node(name, caption, place=None, clause=None)` records an observed
  semantic landmark at the current pose. When `place` is omitted, simulation
  creates a node or reuses one within 0.75 m; an explicit ID labels that node.
  Automatic simulation nodes retain the start and walking-direction changes of
  at least 45 degrees, measured over movements of at least 1 m and separated from
  existing nodes by more than 2.5 m. Straight travel and turning in place add no
  nodes. Simulation has no default node-count cap (`place_max_nodes: 0`); IDs stay
  stable and return navigation includes the full walked tail between nodes.
- `terminate_episode(where="here")` optionally returns to a node and then issues
  the irreversible STOP action. Only this Planner decision ends a normal episode.

Two more tools exist for a Planner without the VLA:
`navigate_primitive(actions)` takes discrete moves (0 stop, 1 forward 0.25 m,
2/3 turn 15°), and `observe_node(place)` shows the picture stored for a named place.

`planner.tools` must be one of these sets, each with a matching briefing:

| Tools | Setting |
|---|---|
| `observe_forward`, `navigate_primitive` | camera and primitive moves only (`tools/<planner>/primitive.yaml`) |
| `observe_forward`, `observe_panorama`, `observe_map`, `navigate_primitive`, `navigate_relative`, `terminate_episode` | Planner drives itself (`tools/<planner>/no_vla.yaml`) |
| the previous set plus `observe_node`, `navigate_to_node`, `annotate_node` | Planner drives itself with named places (`tools/<planner>/no_vla_places.yaml`) |
| `navigate_by_instruction`, `observe_forward`, `observe_panorama`, `terminate_episode` | VLA, views and stopping (`tools/<planner>/vla.yaml`)\* |
| the previous set plus `observe_map`, `navigate_to_node`, `annotate_node` | VLA with the map and visited nodes (`tools/<planner>/vla_map.yaml`)\* |
| all eight | NavGPT-3 (`vln/navgpt3_*.yaml`, `tools/<planner>/vla_all.yaml`) |

\* These two use the controlled-study briefing, so they need a
`harness.interface` other than `standard`. Registration, not the briefing, is
the capability boundary: preflight fails when the registered tools differ from
the configured list.



## Controlled studies

The `tools/`, `representation/` and `review/` experiments change one thing at a
time on the R2R subset (`navgpt/planner/tools/ablation.py`). They share one
briefing that names only the configured tools, seed the VLA per episode, and
require the VLA's history-observation and seeded-reset support.

`harness.interface` sets how spatial information is drawn for the Planner:

| Value | What the Planner sees |
|---|---|
| `standard` | the regular NavGPT-3 display, used by the main experiments |
| `reference` | the study display: labels in fixed margins around each view, a north-up map, relative turns |
| `text_labels` | the reference labels given as text instead of drawn |
| `small_digits` | numbers drawn with 3×5-pixel digits instead of 5×7 |
| `heading_up_map` | the map rotates so the robot's heading points up |
| `absolute_bearings` | compass bearings from map-north instead of relative turns |

Camera labels take identical space in every study display. In every display,
including `standard`, the VLA receives the unannotated images.

`harness.review_every` pauses a VLA rollout for Planner review after that many
committed VLA steps. A natural stop wins over a coincident review, and calling
`navigate_by_instruction` without an argument resumes the paused route with its
trace and step cap. Frames passed during the Planner's own repair moves are
added to the VLA's visual history without a prediction. An uncertain VLA
inference invalidates the episode, which is excluded from scoring.

## Planner runtimes

Both adapters drive the same MCP tool server, briefings and turn accounting.

Signing in is covered in the [README](../README.md#planner-sign-in).

- `runtime: claude` uses the Claude Agent SDK, signed in with a Claude
  subscription (`/login` or `CLAUDE_CODE_OAUTH_TOKEN`) or with API, cloud-provider
  or gateway credentials from the environment, which take precedence. It
  enforces `planner.max_budget_usd` per episode.
- `runtime: codex` uses the pinned Codex Python SDK with your local Codex
  sign-in: a ChatGPT plan or an OpenAI API key.
  Codex records estimated `agent.cost_usd` using user-supplied USD rates per
  million tokens: input $2.00, cached input $0.10, cache write $2.50, output $10.00.
  `agent.usage.input_tokens` excludes cached reads. The current SDK does not
  report cache writes, so those are excluded and listed as missing in
  `agent.cost_estimate`; missing usage remains unknown. This estimate is not an
  actual charge. `max_budget_usd` must remain null; turn and time limits still
  apply. The adapter disables every other configured MCP server and the
  built-in shell, file, browser and search tools, and checks the registered tool
  inventory before the first prompt. Set `codex_bin` in `paths.yaml` when the
  model needs a newer Codex CLI than the one bundled with the SDK.

`preflight` checks the selected runtime. With an API key, the Claude path makes a
4-token model call; with a subscription, it sends one short request through the
CLI. The Codex path checks the local login and the advertised model list without
inference. A spent subscription usage window makes episodes wait and retry every
15 minutes, for up to 6 hours, instead of being scored.

## Service contracts

NavGPT Environment:

| endpoint | purpose |
|---|---|
| `GET /health` | dataset, split, language/role selection, episode count, dense-GT coverage, data fingerprint, step limit, available verbs |
| `POST /call/r2rce__<verb>` | simulator observation/action call |
| `POST /env-panel/field/<name>` | planner-only episode placement |
| `POST /env-panel/action/<name>` | planner-only control action |

NavGPT VLA:

| endpoint | purpose |
|---|---|
| `GET /info` | model identity and inference-service status |
| `POST /reset` | clear temporal state before an episode |
| `POST /act` | one multi-view inference step and waypoint action |
| `POST /observe` | append views to the visual history without predicting (ablation repair) |
| `GET /state` | history, cache and RNG fingerprints for seeded ablation runs |

Both services are stateful at the episode level and are not concurrency-safe:
one service pair serves one run at a time. The `r2rce__` verb prefix is shared
by both datasets; dataset identity comes from `/health`, and the runner refuses
a service whose dataset, split, step limit or ground-truth coverage does not
match the experiment.


## Outputs and viewer

| Path | Contents |
|---|---|
| `summary.json` | run config, per-episode records, aggregate over scored episodes |
| `episode_<i>.jsonl` | event stream: briefing, tool calls and results, metrics |
| `work/ep<i>/raw.jsonl` | raw provider message stream, images stripped |
| `live/ep<i>/` | observed frames and action log (`output.save_frames`) |
| `labels_<i>.json` | node names and captions (tool sets with `annotate_node`) |

An episode is excluded from scoring when it never took a step after an error, when
the provider refused the request, or when an ablation run could not keep a
consistent VLA history; the aggregate and `scored_count` reflect that. `navgpt view`
lists runs under `outputs/` with their aggregates and shows each episode's
trajectory, tool timeline and observations.

## Navigation-state integrity

- The place graph is derived from the append-only walked path. IDs are
  chronological and stable, and teleport-sized jumps do not become graph edges.
- `observed_map` paints only RGB-D-observed cells; unknown space never becomes
  known-free space.
- VLA `should_stop` returns control to the Planner but does not end the episode;
  the Planner decides whether to inspect, continue, return, repair, or terminate.
- A VLA waypoint off the walkable floor becomes one discrete action, as in
  VLNCE-EVAL: a turn toward the VLA's heading change when it exceeds 0.1 rad or
  the previous VLA step left the pose unchanged, otherwise a forward step that
  slides along the obstacle.
- Tool registration, schema validation, movement limits, and state updates are
  enforced independently of the workflow sequence suggested in the briefing.


## Rendering

Real RGB observations require an EGL/OpenGL device. CUDA availability alone is
not enough. Habitat binds its GL context to the thread that creates the
simulator, so all simulator access is serialized through the dedicated simulator
thread in `navgpt/environment/r2r.py`.

`--blind` (on `python -m navgpt.environment`) keeps real episode data, pathfinding, and dynamics but returns synthetic
pixels. It is suitable for API plumbing tests, never for navigation results.


## License and attribution

The source code is released under the Apache License 2.0 in [LICENSE](../LICENSE),
with third-party attribution in [NOTICE](../NOTICE). Model weights and datasets are
distributed separately under their own terms; the source license does not grant
rights to them.

The Planner's evaluation loop, Claude adapter, and MCP tool-server pattern build on
[AgentCanvas](https://github.com/jianzhou0420/AgentCanvas). The NavGPT VLA service files `api.py`, `navigation.py`, and `images.py`
are derived from VLNCE-EVAL, built on EPIC Lab's
[NaVid-VLN-CE](https://github.com/jzhzhang/NaVid-VLN-CE), and keep its MIT license in
[navgpt/vla/LICENSE](../navgpt/vla/LICENSE). The NavGPT3 model and processor classes
extend the Apache-2.0 Qwen3-VL implementation in Hugging Face Transformers.

## Local and API planners

For a local Qwen or another Chat Completions provider, see
[OpenAI-compatible planners](OPENAI_COMPATIBLE_PLANNER.md). The scene58 example
is `configs/experiments/vln/scene58_qwen.yaml`.

## Scene16 / scene56 long navigation and patrol

Each scene has four reviewed tasks. Scene16 uses Chinese instructions: indices
0–1 are long routes and 2–3 are open patrol routes with distinct endpoints. Its
bank landmark is China Merchants Bank (招商银行), verified in native GS renders.
Scene56 retains long navigation at indices 0–1 and closed patrol circuits at
indices 2–3. Configs are
`configs/experiments/vln/scene16_{codex,qwen}.yaml` and
`scene56_{codex,qwen}.yaml`. Environment ports are 9300 and 9400.
The profiles share VLA port 8000: run only one evaluation at a time unless you
deploy independent VLA instances. Each has a 3,000-action budget and four-hour
episode timeout. The Qwen endpoint remains 8001.

`data/tasks/sceneXX_long_patrol_index.csv` lists English/Chinese instructions,
start/goal coordinates, starting XYZW quaternion, route length and GT point
count. The matching `_spec.json`, `_episodes.json`, `_gt.json` and
`_validation.json` are reproducible authoring, runtime, reference and validation
artifacts. Dense references have at most 0.1 m spacing. Review sheets and route
overviews are under `outputs/sceneXX_long_patrol_tasks/`.

To edit an instruction, change the episode's `instruction.instruction_text`
(the text actually sent to the planner/VLA), its `language`, and the matching
task's `instruction`/`language` in `_spec.json` so regeneration preserves it.
`instruction_zh` and `_index.csv` are review text and should be kept in sync.
Scene56 index 2 (`scene56_patrol_001`) now runs in Chinese (`zh-CN`):
“沿多面体建筑巡逻一圈，回到出发点。” Geometry, GT and scoring do not need regeneration
for a wording-only change. Reload the environment episode set (the panel's
`split` field, even with the same value), or restart the environment, before
the next run; an existing service holds episode annotations in memory.

```bash
export CFG=configs/experiments/vln/scene16_qwen.yaml
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
# Start the matching environment if not already running:
/home/ys/.conda/envs/habitat-gs/bin/python -m navgpt.environment --config "$CFG" --gpu 0
# In a separate terminal, with the VLA already available on 8000:
.envs/planner/bin/navgpt preflight --config "$CFG"
.envs/planner/bin/navgpt run --config "$CFG" --episodes 0-3
```

To regenerate after changing reviewed anchors/instructions:

```bash
/home/ys/.conda/envs/habitat-gs/bin/python -m navgpt.environment.build_tasks \
  --config configs/experiments/vln/scene16_codex.yaml \
  --spec data/tasks/scene16_long_patrol_spec.json --prefix scene16_long_patrol \
  --previews outputs/scene16_long_patrol_tasks --gpu 0
```

Use `scene56` in the corresponding paths for the other scene. GT validation
checks navigability and scores the full reference; it does not claim a model
has completed the task. Ordinary scene58 scoring remains unchanged.

Private route annotations require ordered checkpoint visits, a minimum walked
length, and STOP within 3 m of the goal. Scene16 open patrols use `route` scoring
with forward checkpoint order; they finish at the named destination rather than
the start. Instructions identify `1栋B座`, `1栋A座`, `HAIROLOGY／丝域养发`,
`招商银行` and `Earth`/`Mars` lettering. Index 2 finishes at the bank ATM; index 3
finishes outside `1栋B座`. High-resolution sign evidence is saved in
`outputs/scene16_task_review/signs/evidence.json`. Closed patrols
accept either circuit direction;
nDTW uses the better forward/reverse reference. Route-task SPL uses reviewed
full-route reference length instead of start-to-goal distance (zero for patrol).
It is therefore not directly comparable to ordinary single-goal shortest-path
SPL. Coordinates and checkpoints are not sent to the planner. The planner gets
the instruction and a generic long-task briefing. An immediate STOP at a patrol
start fails even though its endpoint distance is zero.

Camera height is configured in the experiment's `environment.camera_height`,
in metres (default 1.25). It changes camera elevation, not robot body geometry
or the clearance already baked into an existing NavMesh. Restart the environment
after changing it.

## Episode timing

New episodes share a unique `trace_id`; individual calls have `span_id` and
`parent_id`. Local durations use `time.perf_counter()`. HTTP clients propagate
opaque identifiers to VLA and environment services, including the simulator
worker thread. No prompts, images, API keys or authorization headers are logged
by the timing recorder. Restart existing environment/VLA processes to activate
server instrumentation.

Raw spans are under `outputs/timing/<pid>.jsonl` by default. Set
`NAVGPT_TIMING_DIR` consistently in planner and services to change this directory.
Each episode automatically writes `<run>/timing/episode_N.json` and `.csv`;
`summary.json` contains the trace id, report path, category summary, coverage and
absolute Unix start/end timestamps. The JSON includes per-call spans for drilldown.

Categories distinguish planner response waiting/request round trips, MCP tools,
VLA queue/preprocessing/model/action conversion, environment queue/action/render/
map operations, image preparation/encoding/decoding and HTTP round trips. VLA
model spans include wall time plus CUDA-event elapsed milliseconds when CUDA is
active. The device interval is GPU-stream elapsed time, not a sum of kernel times.

`total_s` is inclusive and nested categories overlap. `self_s` subtracts the
union of direct child intervals on the same host; it is not a sum over nested
inclusive categories. Client HTTP minus matched server duration is reported as
`communication_and_client_residual_s`, including serialization, client overhead
and communication; it is not pure network latency. Cross-host one-way latency is
not inferred. `coverage` flags missing service/request measurements explicitly.

The native Codex SDK hides its internal model HTTP calls: `planner.response_wait`
includes model/queue/network/SDK time and records the first visible event and
stream delta when exposed by the SDK, not server-side first-token compute time.
The nonstreaming OpenAI-compatible adapter records
`planner.request` and first-response-header time; first-token latency is unavailable.
Remote GPT pure inference cannot be derived from these client spans. Historical
episodes cannot recover service spans they did not record.

For a column-by-column CSV explanation and an actual bottleneck/failure review,
see [Timing and scene56 Qwen ep0](TIMING_AND_SCENE56_EP0.md).

## Custom scene configuration names

Custom profiles use `<scene>_<codex|qwen>.yaml`. They were migrated by
`scripts/rename_scene_configs.py --apply --wait`. Migration waits for all running
scene56 planner commands to exit, backs up the original configs and paths.yaml
under `outputs/config_migration/`, writes direct scene58 episode/GT paths in the
experiment YAML, and updates documentation references. Historical output
folders remain in place; future runs use the new explicit `name` values.
`outputs/config_migration/status.json` records completion. Do not start a new
scene56 run during migration. The existing scene16/scene56 episode and GT data
files retain their `_long_patrol` names; only experiment profiles are renamed.

`paths.yaml` holds shared machine paths and service interpreters. A custom
experiment can override `environment.scene_root` with a path or a key under
`data`, so a second asset directory does not require changing every scene's
shared root. For independently registered GS/mesh assets,
`environment.gaussian_transform` points to a G-to-H JSON similarity transform
(`source: G`, `target: H`, finite 4x4 matrix, positive uniform scale and proper
rotation). NavMesh, episode positions and scoring remain in the H frame. The
current Habitat-GS renderer ignores visual-node transforms, so observations
use the inverse camera pose during rendering and restore the navigation pose
in a `finally` block. Original asset bytes are unchanged.

For the registered Wanda Plaza assets and executable patrols, see [Wanda Plaza](WANDA_PLAZA.md).

### Repeated map feedback

Consecutive `observe_map` calls return a short JSON response with
`map_unchanged: true` and `map_reference: observe_map:N` when pose, movement
history, exact observed-cell count, map geometry and place descriptions are
unchanged. The duplicate response contains no map image or repeated place list;
the most recent full map remains available in the OpenAI-compatible planner's
image batch. PNG view numbers and encoding differences do not count as new
information. Even one newly observed cell causes a full response.

Any intervening tool resets this suppression, so a fresh full map can follow
movement, annotation or a panorama that replaced the model's latest images.
Each episode starts a new MCP process. Older environment services that omit
`seen_cells` continue returning full maps. The tool still refreshes observations
and queries the environment to check for changes; this reduces planner context
growth, not the environment's map-rendering cost. It does not add context-window
compaction or force the model to move.

The change takes effect on the next planner run; VLA/environment restarts are
not required for the current services.
