# Timing CSV and scene56 Qwen ep0 review

The reviewed files are `outputs/scene56_long_patrol_qwen/timing/episode_0.csv`,
its sibling JSON, `episode_0.jsonl`, and the images in `live/ep0000/`.
Trace: `21ac1056c75e474b9cb9688f843278c4`.

## CSV columns

| Column | Meaning |
| --- | --- |
| `category` | Instrumented operation family; a row aggregates all spans in this family. |
| `count` | Number of instrumented spans, not necessarily actions or model calls. |
| `total_s` | Sum of inclusive wall durations, including measured child calls. |
| `self_s` | Wall duration after subtracting the union of measured direct child intervals on the same host. Uninstrumented work remains here. |
| `max_s` | Longest single inclusive span in the category. |

Average inclusive duration is `total_s/count`. Do not add `total_s` across rows:
`episode` includes tools, tools include HTTP, HTTP includes service time, and
service time includes preprocessing/model/rendering. `self_s` is useful for
attribution, but its sum is not guaranteed to be an exact wall-clock partition
when asynchronous, overlapping, missing or cross-host spans occur.

| Category | Scope |
| --- | --- |
| `episode` | Entire traced episode, including setup/reset and final evaluation. |
| `planner.response_wait` | Time awaiting each planner response, including SDK overhead; excludes MCP tool execution. |
| `planner.request` | OpenAI-compatible model HTTP round trip; remote queue, inference and network cannot be separated with this client measurement. |
| `mcp.tool` | Navigation/observation/termination tool, including its child calls. |
| `http.vla`, `http.environment` | Client HTTP round trip to the corresponding local service. |
| `vla.server`, `environment.server` | HTTP request handled at that service, including measured work beneath it. |
| `vla.queue`, `environment.queue` | Waiting for the service lock or simulator worker. |
| `vla.preprocess` | History/image cache and assembling the model input; JSON span names distinguish these two stages. |
| `vla.model` | Model invocation wall duration. JSON also records CUDA-stream elapsed time; this is not GPU utilization. |
| `vla.action_conversion` | Conversion of predicted waypoints/actions. |
| `vla.client` | Client action wrapper, including the VLA HTTP call. |
| `environment.action` | Applying movements, teleports and STOP. Rendering is measured separately where instrumented. |
| `environment.observe`, `environment.render` | Observation wrapper and sensor rendering respectively. |
| `environment.map_path` | Top-down map, navigation graph, path and clearance queries. |
| `environment.operation` | Remaining environment operations, including episode setup/evaluation. |
| `image.prepare`, `image.encode`, `image.decode` | Preparing, encoding and decoding images. |
| `client.decode` | Decoding HTTP JSON responses. |

In the sibling JSON, inspect `spans` by `name`, `span_id`, `parent_id` and `error`
for a specific slow call. `coverage` indicates which components emitted timing;
`first_response_measurements` records available client first-response information.
`communication_and_client_residual_s` is HTTP round trip minus matching server
duration. It includes client/serialization/communication overhead, not pure
network latency. Pure remote GPT inference time cannot be recovered here.

## Observed ep0 bottlenecks

Traced episode wall time: **862.21 s**. The earlier event-sink `wall_s=856.9`
starts after some setup; these numbers have different boundaries.

| Component | Measured time | Interpretation |
| --- | ---: | --- |
| VLA preprocessing | 606.64 s | 70.36% of episode wall time; 400 spans = two stages for each of 200 VLA calls. |
| Model-input assembly | 545.02 s | Subset of preprocessing; average 2.725 s per VLA call. |
| History/image cache | 61.62 s | Other preprocessing stage; average 0.308 s per call. |
| VLA model | 59.64 s | Wall time; CUDA stream elapsed aggregate 57.63 s. |
| Environment map/path | 95.67 s self | 96.13 s inclusive across six calls; slowest 62.74 s. |
| Image encoding | 42.35 s self | 1,632 encodes; image count differs from step count. |
| Sensor rendering | 15.70 s | 202 render spans. |
| High-level Qwen request | 8.88 s | Three requests; client round trips, not pure inference. |

The HTTP-minus-server residuals aggregate to 1.23 s for VLA and 1.33 s for the
environment. The dominant measured cost is VLA model-input preprocessing,
followed by map/path processing; remote planner latency is small in this run.
MCP tool inclusive time is 845.94 s and is already represented by its children.

## Why ep0 failed

The instruction was: “Follow the outside of the angular building past the large
exhibition poster. Stop beside the tree seats beyond its far entrance.”

1. Qwen passed the full instruction to `navigate_by_instruction` once.
2. VLA reached the per-call cap of **200 steps**, travelled **40.51 m**, reported
   `vla_suggests_arrival=false`, and had no blocked events.
3. Qwen described the red seats visible on its right as the required tree seats,
   called `observe_map`, then asserted that the final clause was satisfied.
4. Qwen called `terminate_episode(where="here")`. This was an explicit STOP,
   with **2,799 environment steps remaining**.
5. Final goal distance was **58.19 m**; the exhibition-poster checkpoint was
   **not visited (0/1)**. Success, oracle success and route completion were zero.

There is no recorded planner HTTP error, VLA exception, collision, episode
step-cap termination or timeout. The agent result `subtype=success` means its
software session finished successfully; navigation success is the separate
`metrics.success=0`.

Instruction ambiguity contributes: “outside,” “far entrance” and repeated
seating features do not uniquely identify a side/endpoint. But the observed
failure is also a verification mistake: Qwen accepted a matching final object
without confirming the preceding poster condition and stopped despite the
VLA arrival flag being false. This single run cannot isolate ambiguity as the
sole cause. A clearer future instruction can identify the poster-facing side
and require passing that poster before stopping, using a visually unique goal
landmark if available. Existing tasks/results are retained for comparability.

## Separate follow-up: ep2 completed during this review

The later `scene56_patrol_001` run (episode index 2) ended after 25 turns with
`openai_compatible_error`: HTTP 400, maximum context 65,536 tokens, at least
63,489 input tokens plus 2,048 requested output tokens (65,537 total). It had
walked 78.20 m and visited 1/13 checkpoints. This is a separate context-budget
failure, unlike ep0's explicit mistaken STOP. The experiment configs were
renamed only after this planner process exited. Historical results stay in
`outputs/scene56_long_patrol_qwen/`; new evaluations use `outputs/scene56_qwen/`.

## Detailed ep2 diagnosis

The episode was not cut off by its VLA step cap, planner turn cap or environment
budget. Recorded tool calls are 2 VLA legs, 6 relative moves, 15 map observations
and 2 panoramas (25 planner turns). There was no STOP call. Final environment
steps were 393/3,000, checkpoint coverage 1/13, walked length 78.20 m versus a
252.02 m reference (minimum scoring length 201.62 m), and distance back to start
38.54 m geodesic. The model request failed after approximately 1,135 seconds,
well before the four-hour episode timeout.

| Phase | Evidence | Interpretation |
| --- | --- | --- |
| First VLA leg, t=2–616 s | 175 movements, 28.41 m walked, 14.48 m displacement, arrival heuristic true | Local looping/backtracking and early VLA halt; did not hit 200. |
| Second VLA leg, t=636–803 s | 32 movements, 2.79 m walked; distance from start decreases to 12.39 m; arrival true | VLA continues backtracking and halts early again. |
| Planner correction, t=812–867 s | Five relative moves of 7+8+8+8+8 m, none blocked | Makes real progress along the lower part of the reference circuit. |
| Stalled planning, t=874–1091 s | Eleven consecutive `observe_map` calls; walked distance stays 70.19 m; repeated near-identical assistant text | About 218 seconds without movement; no repetition/progress guard. |
| Last correction, t=1108 s | Another 8 m move succeeds, then one more map query | Still trying to continue, not voluntarily ending the patrol. |
| Final model request, t=1135 s | HTTP 400, 63,489 input + 2,048 reserved output > 65,536 | Context exhaustion aborts the agent before it can finish. |

The final position was `[21.301, -0.479, 17.413]`. Its actual trajectory only
reached Z≈17.41, whereas the reviewed circuit reaches Z≈92.68. Thus the later
path direction is locally plausible but does not cover most of the building.
Qwen repeatedly described itself as being at the building's “far end” while
still on the starting-side region. The observed map is cropped to explored
space; it is not a complete building footprint. Interpreting its visible extent
as the full circuit is a spatial-reasoning error, not evidence of completing
the far side. A diagnostic overlay is saved at
`outputs/scene56_long_patrol_qwen/diagnostics/episode_2_trajectory_vs_gt.png`.

The correction instruction also switches side assumptions: the second VLA call
says to keep the building on the left, while Qwen later describes it on the
right. Either patrol direction is accepted by the evaluator, but a consistent
circuit direction and explicit “circling / return” phase are not enforced by
the controller. The coarse instruction alone does not explain the observed
repeated identical map queries and the concrete API error. The first-leg
behavior supports a VLA patrol/route-progress limitation; recorded logs do not
identify the internal model reason for choosing each turn.

### Why context grew despite image trimming

`openai_compatible.tool_content` returns both text-only `texts` and a mixed
`visual` list containing the same texts plus images. The adapter appends texts
as a `tool` message, then the mixed list as a `user` message. Consequently,
image-bearing tool result text is stored twice. `trim_old_images` removes image
payloads but keeps both copies of all prior text, with no token-budgeted history
compaction. During the stationary map loop, prompt token counts grew from
24,399 to 61,837, often by exactly 3,460 per call. The 65,536 limit, rather than
200 turns, ended the run. Reducing the requested output by one token would only
postpone failure; deduplication and bounded context management are needed.

Suggested implementation priorities are text deduplication and token budgeting
while preserving valid tool-call/result pairs; detection of repeated observations
without motion; and explicit, observation-grounded patrol phase/direction memory.
Those changes should retain private GT/checkpoints for scoring only. Larger
VLA or planner caps alone do not resolve the failure chain.

## VLA preprocessing stages and cache mismatch

`vla.preprocess/history_and_image_cache` appends four camera images to history,
optionally hashes them for reproducibility, and in `precompute` mode resizes,
normalizes and patchifies each new image at every precomputed token budget.
It then prunes cache entries when they exceed twice the sampled-history limit.

Before `build_model_input`, the agent samples at most 16 history steps (up to
64 camera images), retaining first/latest frames and randomly sampling the
middle by default. The timed block computes 64x64 image-change scores,
allocates the 3,072 visual-token budget across cameras/times, looks up patches,
rebuilds missing resolutions/frames, concatenates patches and constructs tensors.
`encode_patches` expands image placeholders, tokenizes the prompt, constructs
multimodal token type IDs and packages the model inputs. CPU-to-device transfer
and the forward call are inside `vla.model`, not this preprocessing block.
HTTP base64/image decoding is separately recorded as `image.decode`.

An important mismatch is visible in the implementation: sampling draws from the
entire stored history, but cache pruning keeps only the latest 32 steps. The
always-retained first frame and randomly sampled older frames are therefore
repeatedly evicted and reprocessed, at all precomputed resolutions, inside
`build_model_input`. This undermines `precompute` for long histories.

| Inference calls | ep0 mean build-input time | ep2 mean build-input time |
| --- | ---: | ---: |
| 1–16 | 0.127 s | 0.123 s |
| 17–32 | 0.161 s | 0.174 s |
| 33–64 | 1.743 s | 1.520 s |
| 65–128 | 3.373 s | 3.065 s |
| 129–end | 3.732 s | 3.731 s |

For ep2, image decoding totals 3.42 s, history/cache 62.85 s, build-input
544.30 s and model wall time 62.17 s over 207 calls. The cache/sampler mismatch
is a concrete performance issue and timing growth is consistent with it. The
existing spans do not separately measure cache misses, patchification within
input assembly, concatenation and tokenization, so they cannot assign the
entire 544.30 s precisely to a single sub-operation. A fix should align cache
retention with the sampling policy without silently changing temporal sampling
or visual-token allocation, then compare timings and model outputs.

## Later rerun: scene56_qwen ep2, Chinese instruction “走一圈”

Trace `a0a48cc5a5c44a0eacdb28c1fee449ff` used “沿多面体建筑走一圈，回到出发点。”
It walked 211.91 m in 1,467 actions, with 25 VLA delegations and one explicit
map query. Its trajectory remained mainly on the west side: X ranged from
-26.79 to 5.78, Z from 2.84 to 72.25. At trajectory index 580 it reached
`[-8.6443, -0.5399, 72.2514]`, then returned along the same side rather than
continuing through the northern plaza and east-side circuit. Only 1/13 ordered
checkpoints scored; this is ordered route completion, not a claim that only one
checkpoint was ever approached. The full reference reaches Z≈92.68 and X≈30.89.

The final failure was again a 65,536-token context rejection, after about
7,930 seconds. There was no STOP. Later VLA calls returned after only 1–8
steps, sometimes moving 0.02–0.07 m, yet Qwen repeatedly claimed that the VLA
had hit the 200-step cap and reissued the same broad continuation instruction.
It never switched to relative movement or a new supported subgoal. The map
short-feedback change does not address this pattern: here only one
`observe_map` call occurred; context accumulated through the repeated full
VLA tool results.

### Back-side rendering verification

A separate native Habitat-GS simulator on GPU 1 rendered four views each from
`west_tree_corner`, `tree_seats`, `north_entrance` and `exhibition_poster`, using
the same scene56 GS asset and NavMesh. Buildings, paving, tree seats and
entrances were visible in these back/opposite-side samples. They were not
blank or an entirely missing back side. The live user environment and its
trajectory were not moved by this check. Artifacts are under
`outputs/scene56_qwen/diagnostics/`:

- `rear_panorama_review.jpg`: four-view samples at all four locations.
- `episode_2_trajectory_vs_gt.png`: current run against the full circuit.
- `rear_visibility_check.json`: surface positions, render statistics and
  NavMesh tests.
- `episode_2_diagnosis.json`: metrics, extents, farthest pose and per-leg results.

These snapshots establish usable imagery at the tested positions, not perfect
reconstruction quality over every possible viewpoint.

### Additional execution issue: waypoint height is not projected to terrain

Most of the actual VLA route kept Y=-0.5398767. The model predicts planar
relative displacements and `navigation.update_agent_state` preserves height;
`R2RCEEnv.teleport` checks `is_navigable(target)` but uses that target directly
without projecting it to the NavMesh surface. The back-side tree-seat ground
position is Y=-1.0901428, a 0.5503 m difference. At its actual surface position
`is_navigable` succeeds; at the same X/Z and this run's fixed Y it fails.
Other reviewed back-side anchor positions were navigable at both heights.
Thus the GS imagery and surface can exist while a planar VLA target is rejected
because its height is wrong. Fixing this requires bounded, continuous NavMesh
projection of proposed movements, not arbitrary snapping across obstacles or
large height gaps. Preserve legitimate blocked-movement handling and inspect
rendering at the resulting surface pose.

This height issue is verified but cannot alone explain the observed reversal:
the farthest reached region still permits the run's height, and only three
teleport fallbacks were recorded in the whole run. The log-supported primary
behavior is premature VLA turning/halting followed by repetitive high-level
redelegation. There is no evidence that an entirely invisible building back
side forced the reversal. A controlled rerun after correcting terrain height
and progress/context management is needed to separate their contributions.
