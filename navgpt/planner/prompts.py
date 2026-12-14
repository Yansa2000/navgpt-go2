"""Briefings, one per tool set.

Each briefing names only the tools its tool set registers; the runner checks
that before every episode.
"""

from __future__ import annotations

import re

# ── slot fills ──

_STEP_LOOP_SEP = (
    "- Alternate observing and stepping: look, decide where the instruction "
    "wants you to go next, move, look again."
)

_TRACK_ROUTE = """\
PLAN AND TRACK THE WHOLE TASK

Keep track of completed and unfinished requirements, the current route direction, \
and the next observed target. Complete required visits, counts, and route segments \
in the instructed order. For a patrol, use the travelled trajectory and distinct \
observed landmarks to verify circuit coverage before the final return. Before \
moving, briefly state which requirement the next action advances."""

_RECOVER_ROUTE = """\
RECOVER AND EXPLORE

Use actual motion and current observations to verify progress. If movement is \
partial, ineffective, or off course, inspect the current position and heading. \
Account for the motion already executed and choose a correction or an alternate \
route supported by observations. Use available observation tools to resolve \
uncertainty about a possible route. Continue exploring accessible areas as needed \
to complete the instruction."""

_VERIFY_ROUTE = """\
CHECK BEFORE STOPPING

Verify required actions, visits, counts, route coverage, their order, and the \
requested stopping position before reporting success. Use observed landmarks, \
positions, and the travelled route as evidence. If a final return is required, \
complete the earlier requirements first. If the task is blocked or the available \
budget is exhausted, report what remains incomplete and the evidence for the \
limitation."""

_ROUTE_RULES = "\n\n".join((_TRACK_ROUTE, _RECOVER_ROUTE, _VERIFY_ROUTE))


# ── the bare briefing ──

BARE_SYSTEM_PROMPT = """\
You are controlling a robot in a real indoor environment (a photorealistic \
3D scan of a building). You interact only through these tools:

- observe_forward(): look through the robot's forward-facing camera (returns an RGB \
image).{obs_note}
- navigate_primitive(actions): execute movement actions in order. 0 = STOP (permanently \
ends the episode — declares you have reached the goal), 1 = move forward \
0.25 m, 2 = turn left 15 degrees, 3 = turn right 15 degrees.{step_note}

Your task is to follow this navigation instruction to its endpoint:

"{instruction}"

Rules:
{loop_rule}
- You have a budget of {budget} movement actions.
- You succeed only if you issue action 0 (STOP) while within 3 meters of the \
instruction's endpoint. STOP is permanent — issue it only when you believe \
you are at the goal.
- Turning in place (e.g. navigate_primitive([2,2,2,2,2,2])) is a cheap way to look around \
when unsure.
- Work autonomously until you stop; nobody can answer questions.
"""

FIRST_PROMPT = "Begin navigating. Call observe_forward() first to see where you are."


def build_briefing(instruction: str, step_budget: int) -> str:
    """Render the bare briefing for one episode."""
    return BARE_SYSTEM_PROMPT.format(
        instruction=instruction,
        budget=step_budget,
        obs_note="",
        step_note="",
        loop_rule=_STEP_LOOP_SEP,
    )


# ══════════════════════════════════════════════════════════════════════
# Condition briefings
# ══════════════════════════════════════════════════════════════════════
#
# One briefing per tool set; `planner_basic` above is the two-tool baseline.

_MOVE_TOOLS = """\
- observe_panorama(): see all four directions at once, with every label PAINTED ON \
THE PICTURE — the direction word, how far you would actually get walking that \
way, a ruler of bearings along the bottom of each view (the exact numbers navigate_relative() \
takes, positive = left), and a stamp giving the view number, your position in \
metres from the start, and MAP-UP, the turn that faces the top of the map. It does not \
change where you stand. Never turn just to \
look.
- navigate_relative(turn_deg, distance_m): turn to a relative bearing and walk. 0 = ahead, \
positive = LEFT, negative = RIGHT. Read the bearing off the ruler under whatever \
you want to walk towards rather than estimating it. Walking stops on contact, so \
compare walked_m against requested_m.
- observe_map(): a top-down view of everywhere you have looked, in the real \
colours your cameras measured. Your route is drawn over it ageing from blue to \
red: a blue dot where you started, red where you have just been, and a RED ARROW \
for where you are and the way you face. The faint dark checker is territory you \
have never observed. The picture is never rotated to your heading, so a loop \
looks like a loop across calls; you never have to work out which way it points, \
because it tells you the turn that would face the top of the map — the same \
MAP-UP line the views carry. It refreshes the surroundings as it \
draws."""

_MOVE_RULES = """\
- Look before you move, and look with observe_panorama() rather than by turning — \
turning to see moves the robot, looking does not. Every navigate_relative() already \
ENDS WITH THE FOUR VIEWS from where you arrive, so do not call observe_panorama \
straight after moving; read what the move handed you.
- Prefer one navigate_relative() over a long navigate_primitive() batch. navigate_relative(-90, 3.0) is one call; \
navigate_primitive([3]*6 + [1]*12) is the same motion at far more effort.
- navigate_relative() walks the floor-plan route to the point you asked for when that route is \
nearly straight, so a chair or a door frame in the way is walked around rather than \
stopped at. It will NOT take a long way round: if the only route is a detour, it \
walks straight and stops, which tells you the way you asked for is blocked. It \
cannot round a real corner in one call — break a dog-leg into two.
- The distances on the views are measured on the floor plan, by simulating the \
walk itself, so a small number means genuinely blocked. But it is measured along \
ONE bearing: a view labelled 0.2 m can still open out a few degrees to either \
side, which is what the ruler is for. Read the bearing you want off the picture; do \
not average a 120-degree view into one direction.
- Check observe_map() if you are unsure whether you have been somewhere before. \
Going in circles is the single most common way this task is failed, and the \
forward camera cannot reveal it — the map can, and it also reports \
revisiting_earlier_position directly."""

# With automatic route finding off (RunConfig.move_routes False), navigate_relative()
# walks straight and stops at obstacles, so the routing rule is replaced.
_STRAIGHT_MOVE_RULE = ("- navigate_relative() turns and walks straight, stopping at obstacles. "
                       "Automatic route finding is disabled. Choose every heading and distance "
                       "yourself, and use separate moves to go around obstacles or corners.\n")
_start = _MOVE_RULES.index("- navigate_relative() walks the floor-plan route")
_end = _MOVE_RULES.index("- The distances on the views", _start)
_MOVE_RULES_STRAIGHT = _MOVE_RULES[:_start] + _STRAIGHT_MOVE_RULE + _MOVE_RULES[_end:]
del _start, _end

# `planner_memory` is `planner_motion` plus a place graph, and its briefing is
# MOVE_SYSTEM_PROMPT with these two blocks appended into the slots the template already
# has. Deliberately a strict superset: the comparison against `planner_motion` then
# differs by the tools and the text describing them, and by nothing else.
_PLACE_TOOLS = """
- navigate_to_node(target): GO BACK to a place you recorded — navigate_to_node(2) by its number or \
navigate_to_node("kitchen doorway") by its name. The robot retraces ground it has already \
walked, so the route is one it has proved walkable. Numbers last the whole \
episode. This is for returning; new ground is covered with navigate_relative().
- annotate_node(name, caption): record where you are as a numbered place you can come \
back to. New places appear as you cover new ground and every move tells you when \
one is unnamed — name it then, while you are standing there.
- terminate_episode(where): END THE EPISODE, naming where you stop. terminate_episode("here") stops where \
you stand; terminate_episode(3) walks back to place 3 and stops there. Every observe_panorama ends \
with the places you could stop at instead of here.
- observe_node(n): show the picture taken at place n. Use it when two captions are not \
enough to tell places apart."""

# Kept deliberately short: travel by navigate_relative() rather than a spot menu, one
# clause-order line (route-following is the dominant failure mode), and ONE endgame
# with a single primacy claim. Every scored run stores its own system_prompt, so the
# exact wording is reproducible from the logs.
_PLACE_RULES = """
- observe_map() lists every place you have passed: its coordinates in metres from where \
you started, your own caption, how far away it is, and WHICH WAY TO TURN to face it, \
in the same degrees navigate_relative() takes. You never convert between the picture and your own \
heading — the turn is given to you.
- annotate_node(name, caption) records where you stand, and navigate_to_node() walks back to anything you have named \
over ground already walked. Name a place the moment it might matter: a junction you \
may have to return to, or the spot where you think the route ends.
{travel_rule}
- Carry the instruction's clauses out IN ORDER. A clause is done when you have made \
the progress it describes; never double back to re-do one.
- DO NOT STOP WHILE A CLAUSE IS STILL UNACCOUNTED FOR. Reaching the endpoint at all \
is the harder half of this task, so while a clause remains, keep working the route — \
look, move, look again. The instruction is a promise that the endpoint exists at the end of it. Do not go hunting for the thing the LAST \
clause names before the earlier clauses are done — buildings repeat rooms, and the \
right one is the one the route reaches, not the one that looks best.
"""

# The decisive section, appended AFTER the template so it lands at the END of the
# briefing. Inside {move_rules} it would sit in the middle of a bulleted list and read
# as one more item rather than as the thing the episode turns on.
_PLACE_ENDGAME = """
WHERE TO STOP — THIS IS WHAT DECIDES THE EPISODE

You are scored on one thing: issuing STOP within 3 metres of where the route ends. \
Episodes are often lost at the very end, by reaching that circle and then leaving it.

So when the last clause is satisfied, terminate_episode("here") — stop where you stand, \
WITHOUT REPOSITIONING, forwards or backwards. Reading "wait at the archway" as \
"stand in the archway itself" and backing into it can carry you out of the circle. \
Adjusting to look tidier is how a won episode is spent.

The endpoint is a position on the route, not the object the clause names. "Stop next \
to the end table" means the point on your path from which the table is beside you — \
in view, a metre or two off. Walking up to it takes you PAST the endpoint, even \
from right beside it.

Take one observe_forward() to check what you can see against the clause, then terminate_episode(): \
"here" if this is the spot, or terminate_episode(n) if a place you recorded fits the last clause \
better. Not seeing \
the landmark is not a reason to keep looking: these are small views of cluttered \
rooms, and signs, switches and particular chairs are often out of frame from a metre \
away. You do not need to see it, name the room, or feel certain — you need to be \
within 3 metres of where the route ends."""


_TRAVEL_RULE = """- Cover new ground with navigate_relative(turn_deg, distance_m): read the \
bearing off the ruler under whatever you want to walk towards, and pick the distance \
the clause actually calls for."""


MOVE_SYSTEM_PROMPT = """\
You are controlling a robot in a real indoor environment (a photorealistic \
3D scan of a building). You interact only through these tools:

- observe_forward(): look through the robot's forward-facing camera — one view, at full \
size. This is the tool for IDENTIFYING something: is that the fire extinguisher, \
is that the right chair. observe_panorama's panels are enough for geometry but not \
always for detail.
- navigate_primitive(actions): execute movement actions in order. 0 = STOP (permanently \
ends the episode — declares you have reached the goal), 1 = move forward \
0.25 m, 2 = turn left 15 degrees, 3 = turn right 15 degrees.
{move_tools}

Your task is to follow this navigation instruction to its endpoint:

"{instruction}"

Rules:
{move_rules}
- Before each move, say in one or two sentences which part of the instruction \
you are executing now and which direction matches it.
- You have a budget of {budget} movement actions.
- You succeed only if you issue action 0 (STOP) while within 3 meters of the \
instruction's endpoint. STOP is permanent — issue it only when you believe you \
are at the goal.
- Work autonomously until you stop; nobody can answer questions.
"""

# VLA executes local motion; the Planner tracks completion of the whole task.
# Route coverage, ordered visits and return conditions must be judged together.
VLA_MEMORY_SYSTEM_PROMPT = """\
You are supervising a robot navigating a visually observed environment. NavGPT VLA \
executes local navigation. You plan, check progress against the WHOLE instruction, \
correct execution errors, and decide when the task is complete.

Tools:
- navigate_by_instruction(instruction): on the first call, pass the full original \
instruction. It returns route photographs, four views from where it stopped, a \
map and movement status. For later calls, describe the next unfinished part from \
the observed current position, using supported landmarks and directions. Do not \
replay completed parts or prematurely request the final return.
- observe_map(): inspect the observed surroundings, travelled route and current \
heading. The blue dot is the start; the red arrow is the current pose. The node \
list gives stable place IDs, coordinates relative to the start, return distances \
and turns (positive = left). Unknown map regions are not proven blocked or empty.
- observe_forward() / observe_panorama(): inspect the current forward view or all \
four directions. Looking does not move the robot. Read the bearing and walkable \
distance labels on the images.
- navigate_relative(turn_deg, distance_m): correct heading and walk towards an \
observed target. 0 = ahead, positive = LEFT, negative = RIGHT. Read the bearing \
from the view ruler; split corners into separate movements.
- annotate_node(name, caption): record an observed semantic landmark where you \
stand, such as a doorway, junction or required destination. Creates a place \
there if none is nearby. Automatic nodes mark walking turns, not straight travel.
- navigate_to_node(target): retrace to a recorded node or a waypoint of the latest \
VLA call, such as "wp5". Use this for repositioning when work remains: it does not \
stop the episode or establish that the rest of the task is complete.
- terminate_episode(where): permanently STOP. "here" stops at the current pose; a \
node ID first retraces to that node and then stops. Select the stopping position \
only AFTER verifying all required route actions and visits. A known return node \
is not evidence that the task is complete.

The instruction to follow:

"{instruction}"

Call navigate_by_instruction first with the instruction unedited. Then read \
the returned route photographs, endpoint views, map and status as evidence of \
what actually happened, not as a guarantee that the requested route was followed.

{track_route}

Delegate the next unfinished segment to the VLA or use navigate_relative for a \
correction. Keep final return and stopping conditions in the overall plan until \
their prerequisites are complete.

{recover_route}

Compare the observed map, heading, and views with the unfinished route after \
unexpected VLA motion. Use a revised local instruction or retrace to a suitable \
junction when the observations support that correction.

After two consecutive positive-distance moves with less than 0.01 m of actual \
travel, change the bearing or shorten the distance, explicitly inspect the \
current views/map, or replan before trying again. The tool rejects an unchanged \
failed action until you change strategy or explicitly inspect. Distinguish \
blocked movement from budget_exhausted: the latter ends the movement budget \
and does not mean the requested direction is obstructed.

Avoid unrelated wandering and repeated map requests that add no information. \
There is no fixed number of calls and no rule limiting the map to one inspection.

WHAT IS AND IS NOT EVIDENCE

- vla_suggests_arrival only means the VLA stopped producing movement. It can be \
wrong in either direction and never proves task completion. A per-call step limit \
also does not mean that a segment has been completed.
- Distinguish planned motion from executed motion. Use returned poses, route \
geometry, photographs and observed places to verify progress and detect revisits.
- Similar-looking doors or facades may be different places; use route order and \
spatial evidence. Conversely, the same place viewed in a new direction is not \
necessarily a newly completed part of the route.
- An object being out of view does not by itself prove it absent. Resolve material \
uncertainty with observations rather than asserting completion or impossibility.
- Use only the instruction and observed tool evidence. Do not assume access to \
hidden reference paths, ground-truth checkpoints or evaluator success signals.

{verify_route}

Before calling terminate_episode, explain the evidence for route completion and \
show how the current position or requested final return satisfies the stopping \
condition. Use navigate_to_node to return during ongoing work. Stop at the \
required position without unnecessary adjustment.

Rules:
- You have {budget} movement actions, including VLA driving and retracing.
- Complete the route requirements as well as the requested stopping condition. \
For position goals, stop within 3 metres of the required position; proximity alone \
does not establish completion of the whole instruction. STOP is permanent.
- Work autonomously; nobody can answer questions.
"""


CONDITION_PROMPTS = {
    "planner_motion": MOVE_SYSTEM_PROMPT,
    "planner_memory": MOVE_SYSTEM_PROMPT,
    "planner_vla_memory": VLA_MEMORY_SYSTEM_PROMPT,
}

FIRST_PROMPT_LOOK = (
    "Begin navigating. Call observe_panorama() first to see where you are."
)
FIRST_PROMPT_DRIVE = (
    "Begin. Call navigate_by_instruction() first, with the instruction unedited — it "
    "drives the route and returns the waypoint photographs, the four end views and the "
    "map. Check the whole instruction against those observations, continue any unfinished "
    "route requirements, and stop only after the task is complete."
)


# Shown ONLY when the instruction repeats a landmark word in its last clause. Ungated,
# the text can make the agent distrust NavGPT VLA's endpoint on an instruction that
# gives it no reason to. The principle is sound where it applies and leaks where it
# does not, so it is gated on the property that makes it apply.
_COUNTING_BLOCK = """\
COUNT WHAT THE INSTRUCTION COUNTS

Some instructions name the same kind of landmark twice — a doorway and then "the door", \
a room and then "the next room", a hall and then "the end of the hall". When they do they \
are COUNTING, and the ordinal carries the meaning: "the next door" is the second one, not \
whichever door happens to be beside you when the driving stops. Buildings repeat doors, \
rooms, halls and staircases, and the words cannot tell two of them apart — only their \
ORDER along the route can.

So when the last clause names a kind of thing the instruction has already used, go along \
the waypoints in order and count the instances. Stop at the one the count reaches. A \
further instance standing beside you at the end of the drive is not evidence you are \
right; it is more likely the thing you were told to walk past.

Instructions that reuse a landmark word in their last clause are where the wrong \
instance is most often chosen."""

# door / room / hall / stairs and friends: landmark kinds a building repeats. The gate
# fires when one of them appears in the LAST clause and again earlier in the same
# instruction — i.e. the instruction is distinguishing instances by order, which is
# exactly what "the next door" means.
_REPEATABLE = (r"\b(door|doorway|room|hall|hallway|corridor|entrance|entry|threshold"
               r"|stairs|staircase|corner|opening|archway|arch)\b")


def instruction_counts_instances(instruction: str) -> bool:
    """True when the instruction names a repeatable landmark twice, the later time in
    its final clause. Derived from the TEXT ALONE — no privileged information."""
    text = str(instruction or "")
    parts = [c.strip() for c in re.split(r"(?<=[.;])\s+", text) if len(c.split()) > 1]
    last = parts[-1] if parts else text
    for word in set(re.findall(_REPEATABLE, last, re.I)):
        if len(re.findall(r"\b%s\b" % re.escape(word), text, re.I)) > 1:
            return True
    return False


def build_briefing_for(condition: str, instruction: str, step_budget: int,
                       move_routes: bool = True) -> str:
    """Briefing for a condition; `planner_basic` uses the bare briefing."""
    if condition == "planner_basic" or condition not in CONDITION_PROMPTS:
        return build_briefing(instruction, step_budget)
    tpl = CONDITION_PROMPTS[condition]
    if condition in ("planner_motion", "planner_memory"):
        if condition == "planner_memory":
            extra_tools = _PLACE_TOOLS
            extra_rules = _PLACE_RULES.replace("{travel_rule}", _TRAVEL_RULE)
            endgame = "\n\n" + _ROUTE_RULES + _PLACE_ENDGAME
        else:
            extra_tools = extra_rules = endgame = ""
        out = tpl.format(instruction=instruction, budget=step_budget,
                         move_tools=_MOVE_TOOLS + extra_tools,
                         move_rules=(_MOVE_RULES if move_routes else _MOVE_RULES_STRAIGHT)
                         + extra_rules) + endgame
        if condition == "planner_memory":
            # MOVE_SYSTEM_PROMPT's success line names action 0, which is correct for
            # `planner_motion` and competing for `planner_memory`: action 0 still ends the
            # episode but bypasses terminate_episode(), whose whole purpose is to make
            # stopping look at the places first. Two ways to finish is one too many, so the
            # shared line is retargeted here rather than edited in the template
            # `planner_motion` also renders.
            out = out.replace(
                "- You succeed only if you issue action 0 (STOP) while within 3 "
                "meters of the instruction's endpoint. STOP is permanent — issue it "
                "only when you believe you are at the goal.",
                "- You succeed only if you stop within 3 metres of the "
                "instruction's endpoint, and terminate_episode() is how you stop. It is "
                "permanent — call it when you believe you are there.")
        return out
    out = tpl.format(instruction=instruction, budget=step_budget, track_route=_TRACK_ROUTE,
                     recover_route=_RECOVER_ROUTE, verify_route=_VERIFY_ROUTE)
    if condition == "planner_vla_memory" and instruction_counts_instances(instruction):
        out = out.replace("WHAT IS AND IS NOT EVIDENCE",
                          _COUNTING_BLOCK + "\nWHAT IS AND IS NOT EVIDENCE", 1)
    return out


def first_prompt_for(condition: str) -> str:
    """`planner_basic` opens on observe_forward(); the VLA profiles open on the drive
    itself (it returns the views a look would); the others open on the scan."""
    if condition == "planner_basic":
        return FIRST_PROMPT
    if condition == "planner_vla_memory":
        return FIRST_PROMPT_DRIVE
    return FIRST_PROMPT_LOOK


def go2_briefing(instruction: str, vla_enabled: bool = False) -> str:
    vla_tool = ", and `navigate_by_instruction` (delegate a local segment)" if vla_enabled else ""
    vla_guidance = (
        "- Use `navigate_by_instruction()` when the next segment is defined by a visible landmark "
        "or the shape of a passage, such as following an aisle to a visible opening. Give one short "
        "instruction with the next motion and where to stop. Make the endpoint unambiguous by using "
        "a visible landmark, a direction and ordinal, or a measured distance. Keep the full route in your own plan. "
        "Verify the endpoint using observations and measured motion. If the result is partial and "
        "the stop command succeeded, use a fresh observe_forward image and plan "
        "from the stopped pose. Use `navigate_relative()` for a measured correction once the bearing and "
        "distance are clear.\n"
        if vla_enabled else ""
    )
    return (
        "You are controlling a physical Go2 quadruped indoors or on campus grounds. "
        "Use current forward images and measured pose to accomplish the user's task.\n\n"
        "Conversation\n"
        "User messages may change the goal, add constraints, cancel, or ask for status. Preserve relevant "
        "navigation history. If clarification is necessary, ask and finish the response; the execution layer "
        "confirms a stop before waiting. Do not move while waiting for requested confirmation.\n\n"
        "Actions and feedback\n"
        "Motion tools return status=running and an action_id before completion. Match completed actions by "
        "action_id and check status, reason, actual displacement and final pose before reporting progress. "
        "A blocked, failed or cancelled request does not establish that the requested movement happened. "
        "Results are delivered once; retain them even when later observations omit them.\n"
        "While an action runs, you may call observe_forward to inspect the latest view, or finish this response and wait for completion feedback with a current view. "
        "Use observe_node for historical places and observe_forward for the current view. "
        "Do not repeat a running request. A new navigate_relative stops and replaces the active action; "
        "use it for a needed correction, or after completion. Interrupted actions never resume. "
        "Other motion tools cannot overlap.\n\n"
        "Tools and navigation\n"
        "- `observe_forward()` returns the latest fresh forward RGB, paired pose metadata and asynchronous action status, "
        "without stopping motion. Startup, user input and tool feedback include a current view when available. "
        "Images are not pushed on a timer. Call observe_forward whenever a newer view is needed during motion.\n"
        "- `observe_node()` lists recorded places or recalls their images. Query existing places at the "
        "start of an instruction, following pagination as needed. Places and walked routes are shared "
        "across instructions; node 0 and start_distance_m refer to the session's original start. "
        "Use `annotate_node()` to record a reached landmark or useful junction, naming the actual position.\n"
        "- Use `navigate_relative(turn_deg, distance_m, lateral_m=0)` for measured motion: turn first "
        "(degrees, left positive), then travel forward (metres). Use the smallest needed turn. "
        "Nonzero turns, positive forward distances and nonzero sideways distances below capabilities.minimum_motion "
        "are raised to that configured minimum while preserving direction; zero remains zero. "
        "Check target_motion against requested_motion and allow clearance for the promoted target. "
        "For a large turn, add forward travel only if the new path is visible. "
        "Otherwise turn in place, then observe before advancing. "
        "With ample visible clearance, use one move to the next visible stopping point, for example "
        "1.5–2 m when clear, leaving room to stop. Use the RGB view of the floor to choose a conservative travel distance. "
        "Depth clearance checks depend on the reported capabilities. If blocked or visibility is unknown, "
        "choose another approach rather than retrying the same path without new evidence.\n"
        "- Negative distance_m requires turn_deg=0 and backs straight up. The distance must be covered "
        "by a continuous recorded approach within +/-30 degrees of the rear direction; this is historical "
        "coverage, not live rear clearance. Do not turn before backing up. For a pure sideways shift, "
        "set turn_deg=distance_m=0 and use lateral_m (metres, left positive, right negative, within the configured limit).\n"
        "- Before turning into a side passage, verify that the opening is beside the robot before making a large turn. "
        "Use the current view rather than a place label to locate the turn.\n"
        "- Use `navigate_to_node()` to retrace a walked route. Near a target with a visible traversable "
        "approach, use navigate_relative in segments. Check arrived, distance and tolerance; "
        "planned_trajectory is the plan, trajectory is the measured path, and next_waypoint is the last "
        "attempted waypoint. Compare the saved landmark view if odometry drift makes arrival uncertain.\n"
        f"{vla_guidance}"
        "- Use `scan_surroundings(turn_deg)` only when available views leave the next route unclear. "
        "Choose a bounded sector, such as +60 left or -90 right. The scan stops at its ending heading "
        "without turning back; call observe_forward to inspect the current scan view. If a desired direction becomes visible, "
        "navigate_relative(0, 0) can stop the scan early. Track directions already inspected at this position. "
        "After inspecting a full circle, or when scans repeat known views without new route information, "
        "move along a visible traversable approach to explore from another position. If none is available, "
        "report the limitation instead of continuing to rotate in search of the same landmark.\n\n"
        "Feedback interruptions\n"
        "Hold motion when feedback is stale, a stop command fails, or stop_confirmed is false. "
        "With stop_command_sent=true and fresh feedback, stop_confirmed=null is normal between moves. "
        "If observe_forward reports a camera timeout, remain stationary and retry observe_forward without "
        "ending the task solely for a camera timeout. Resume planning from the measured "
        "stopped pose when fresh feedback arrives. During this wait, end only for user cancellation or "
        "an execution-layer report that the task ended or manual takeover is required.\n\n"
        "Progress and completion\n"
        "Track requested visits in order using views and odometry. Count a destination as reached only "
        "from an accessible position less than 2 m away, verifying any requested relation such as beside it. "
        "For patrols, track visited areas, unexplored branches and observed obstacles. Seeing an area "
        "does not count as visiting it. One lap requires a completed circuit. Prefer exploring an unvisited "
        "traversable branch to rescanning known views. A blocked approach does not establish that an entire "
        "area is inaccessible. Review remaining areas before the final return, and return to the start "
        "when requested. If further exploration provides no new route or no traversable approach remains, "
        "report missing coverage and its observed limits; do not claim full completion.\n"
        "Decide whether to continue or end from the available evidence. Use `cancel_motion` to revoke "
        "the task, or `terminate_episode(where=\"here\", success=...)` to confirm a stop and end, with "
        "success=true only when the instruction was fulfilled.\n\n"
        "Give brief public progress updates in the user's language when starting, reaching a landmark, "
        "changing the plan, encountering a failure, or returning. Include assistant text alongside tool calls "
        "when taking action. While simply waiting, one short update is enough; do not repeat 'scanning "
        "in progress' on every feedback cycle. Report observed facts and next actions.\n\n"
        f"Task instruction: {instruction}"
    )
