"""LA instructions for task-scoped navigation and fixed TODO lists."""

FROZEN = """The ordered TODO text is fixed. Only update status and result at existing
indices. Use pending to reopen a mistaken completion. If a subtask conflicts
with the instruction, obey the instruction and flag the conflict in progress_analysis."""

EDITABLE = """You may clarify a pending item with op=rewrite (index, content),
add a missing step with op=add (content, optional index), or remove a redundant
step with op=remove (index). Preserve all explicit instruction constraints."""

TASK_MEMORY = """Memory scope: {focus}
The task boundary is shared with the previous stage. History images cover
selected departures or arrivals for this stage only. Missing images do not
imply an unvisited place. W numbers identify visits, P numbers identify places.
A repeated P is a revisit. Planned directions describe intent, not proof of
movement. Read directions relative to the heading at that visit.
Other visits (text only, planned directions and targets):
{other_visits}
Use the current views for the next movement. If the route conflicts with
the instruction, check for a wrong turn. Backtrack only to a listed waypoint
ID, never a place ID. After a TODO change, the images still reflect the
stage at the start of this decision."""

LA_PROMPT = """Follow the original navigation instruction. Preserve its left/right,
landmarks, order, counts and stopping relation. Do not change the goal to fit
the scene. Seeing a landmark alone does not prove you passed it.

Current TODO List:
{todo_list}
{memory_scope}
{feedback}

{update_policy}
Use [] for no updates. For a completion supply concrete observed evidence:
{{"op":"update","index":0,"status":"completed","result":"<observation>"}}.
Check progress before choosing an action for the remaining instruction.
Set stop=true only when the requested endpoint relation is supported.
Pending items alone do not rule out stopping. Do not open doors. Set stair
to "up" or "down" only on stairs between floors, otherwise false.
{negative_constraints}

Choose one action:
{action_list}

Return one JSON object in this order. Use JSON booleans and keep notes short.
{{
    "progress_analysis": "<observed progress>",
    "reasoning_todo": "<brief evidence or missing evidence>",
    "todo_updates": [],
    "reasoning_action": "<brief action justification>",
    "action": "<one action from the list>",
    "stop": false,
    "stair": false
}}"""
