# OpenAI-compatible planners

The `openai_compatible` runtime uses `/v1/models` and `/v1/chat/completions`.
It starts the existing stdio MCP navigation server, derives function schemas
from its inventory, executes one navigation call at a time, and feeds tool
text and camera/map images back to the model. Codex login is not used.

For the scene58 Qwen deployment:

```bash
cd /home/ys/code/NavGPT-3
export CFG=configs/experiments/vln/scene58_qwen.yaml
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
.envs/planner/bin/navgpt preflight --config "$CFG"
# Environment (9200), VLA (8000), and Qwen (8001) must already be running.
.envs/planner/bin/navgpt run --config "$CFG" --episodes 0
.envs/planner/bin/navgpt view --port 8080 --run scene58_qwen
```

The existing viewer can browse the new run without restarting. Results use
`outputs/scene58_qwen`, separate from the Codex run.

Essential planner settings:

```yaml
planner:
  runtime: openai_compatible
  base_url: http://127.0.0.1:8001/v1
  model: qwen3.8-27b
  api_key_env: null
  max_budget_usd: null
  request_timeout_s: 120
  request_max_retries: 2
  request_retry_delay_s: 1
  max_tokens: 2048
  temperature: 0.2
  image_max_edge: 448
  context_budget_tokens: 48000
  context_recent_turns: 6
  context_memory_chars: 12000
  extra_body:
    chat_template_kwargs:
      enable_thinking: false
```

For authenticated endpoints, set `api_key_env` to the name of an environment
variable holding the key. Keys are not written into experiment summaries.
For other compatible providers, omit Qwen-specific `extra_body` parameters;
optional `effort` is sent as `reasoning_effort` only when configured.
Loopback HTTP traffic bypasses environment proxies; remote endpoints respect
the usual proxy environment variables.

The server must support automatic tool calling and image inputs, including
multiple images per request. Listing a model successfully does not prove these
capabilities. Configure vLLM with `--enable-auto-tool-choice` and a tool parser
appropriate to the installed model/template. The actual parser depends on the
vLLM version; the client does not extract tool calls from arbitrary prose.
See https://docs.vllm.ai/en/latest/features/tool_calling/.

Preflight lists models without inference. It does not check tool or vision
support. `request_timeout_s` bounds each complete model request, including reading
the response body, and also configures HTTP connection/read/write/pool timeouts.
Network errors, remote disconnects, and timeouts close the old HTTP client and
create a fresh connection for the next attempt. `request_max_retries` limits
additional attempts (default 2; 0 disables retries). Retries retain the current
prompt and use exponential delays starting at `request_retry_delay_s`, capped at
30 seconds. Retry events record the error, delay, and reconnection in `task.jsonl`.
Cancellation interrupts requests and retry delays. The runtime reconnects HTTP
through the configured endpoint; it does not restart an external SSH tunnel or
the model server. Persistent failures end the run with an error and Go2 stops.
Idle client connections expire after 2 seconds to reduce races with vLLM's
default 5-second HTTP keep-alive timeout between robot actions.

No navigation action is executed until a complete model response is received;
already executed MCP actions are never replayed. Invalid/parallel action calls
and ordinary HTTP errors stop the run. Tool errors are returned to the model for
correction. Recognized context-length rejections can use the same retry allowance
to retry with a compressed prompt.

Images are resized to `image_max_edge`; only the newest tool-result image batch
is retained in subsequent requests. History is compacted when estimated input
exceeds `context_budget_tokens`, or more than `context_recent_turns + 4` completed
tool exchanges accumulate. The default input budget is 48,000, leaving headroom
for a 2,048-token response in the current 65,536-token deployment. Set the budget
below the server context window minus output tokens and multimodal/template
overhead; this is a soft estimate, not an exact tokenizer count. Provider-reported
prompt usage supplies a conservative correction to subsequent estimates.

The original system briefing and initial task prompt remain verbatim. Compaction
normally retains the latest six complete exchanges, plus the exchange containing
the newest image batch if necessary. Archived action requests, tool observations,
and model interpretations become bounded extractive memory (12,000 characters,
plus fixed explanatory labels). The earliest archived record is pinned as a
start reference. Interpretations are explicitly marked unverified. No additional
model call or ground truth is used to summarize. Older details can be lost;
landmarks can be recovered with navigation tools. This bounds prompt history;
it does not guarantee correct route planning or successful patrol completion.

If the provider still rejects the context, the runtime reduces retained exchanges
and memory further and retries only that model request within the configured allowance. It never
repeats an already executed MCP action. If the immutable task plus newest
observation alone is too large, the error remains explicit; reduce image size or
increase server capacity. Ordinary provider errors still terminate the episode.

Each compaction emits `kind: context_compaction` into `episode_<index>.jsonl`,
including reason, estimated tokens before/after, removed/retained turns, memory
characters, retry number, and the existing trace ID. Complete tool results,
frames, and raw successful model responses remain on disk; only subsequent
model prompts are compacted. Restart the planner run to use these settings;
the VLA/environment services and the Qwen deployment need no restart.
Existing frame capture, viewer, scoring, turn accounting and episode timeout apply.
The runtime reports token usage but cannot calculate or enforce a USD budget.

For the standard `planner_vla_memory` tool set, Codex and compatible planners share
the whole-task briefing in `navgpt/planner/prompts.py`. It requires tracking completed
and unfinished route requirements, correcting unexpected reversals, and using
observed-accessible new ground when necessary. A patrol must establish the circuit
before its final return; arriving at a known start node alone is insufficient.
The first prompt and MCP navigation/STOP descriptions use the same completion
criteria. STOP remains an explicit model decision, with no hidden-GT completion
gate added to the tools. These instructions guide judgment; they cannot guarantee
correct execution or prevent an erroneous STOP. New planner processes load the
updated wording; existing runs and their saved briefings remain unchanged.

`navigate_relative` now distinguishes physical obstruction (`blocked`) from
movement-budget exhaustion (`budget_exhausted`, `end_reason: step_budget_exhausted`).
Routed movement executes the affordable prefix, including a partial final route
segment, and reports actual `steps_used`. At the step limit the episode truncates;
budget shortage is not reported as an obstacle. Each started step_size_m of routed
travel is charged, including a short final step.

After two consecutive requested translations with less than 0.01 m of actual
travel, the shared MCP tool rejects a previously failed identical action before
executing another turn or walk (`action_rejected: true`,
`reason: repeated_zero_progress`). The Planner must shorten the distance, change
the bearing, explicitly inspect the current views/map, or replan the segment.
Automatic images accompanying a move do not reset this guard. Successful movement
clears it. An intentional turn-only correction also clears it. This protects both
Codex and compatible planners; it does not automatically choose the correct route.
Restart the environment service and start a new planner process to load both
fixes. The VLA service needs no restart for these changes.
