# Long-Horizon Exploration Harness Plan

Date: 2026-11-24

## Objective

Turn the existing one-shot VLM navigation loop into a task-driven exploration
harness. The operator enters one text instruction in RViz, such as "find the
office door". The robot starts without prior route knowledge, explores its
environment, records where it actually stopped, inspects suspected junctions,
backtracks out of dead ends, and finishes only after the requested target is
detected and confirmed.

The existing safety boundaries remain:

- SCAN-Planner owns collision checking, path planning, and trajectory execution.
- The VLM chooses semantic navigation actions from the current camera and
  top-down view; it does not decide whether a physical path is collision-free.
- Every physical action still requires operator approval in RViz.
- The target candidate and all junction decisions require operator approval.

## State Machine

```text
IDLE
  -> OBSERVE
  -> WAIT_APPROVAL
  -> MOVING or TURNING
  -> CHECK_RESULT
  -> OBSERVE

OBSERVE
  -> INSPECT_APPROVAL
  -> INSPECT_360
  -> JUNCTION_DECISION

DEAD_END
  -> BACKTRACK
  -> JUNCTION_DECISION

TARGET_PENDING
  -> TARGET_FOUND

No useful action remaining
  -> EXPLORATION_EXHAUSTED

Operator stop
  -> ABORTED
```

The Mission Manager, not the VLM, owns the state transitions. It consumes
explicit VLM, SCAN, turn, and odometry events. It must not infer arrival or
planning failure from a fixed sleep.

## Stop Memory

The only route memory is a chronological list of actual completed stops:

```text
(x, y, z, theta_deg) | reason
```

- Record the initial pose at mission start with `theta_deg = 0`.
- Read the actual Go2 pose from `/LIO/odom_vehicle` after the robot is stopped.
- `x/y/z` are world-frame Go2 positions in metres.
- `theta_deg` is `normalize(yaw - yaw_initial)` in `[-180, 180]`.
- Positive theta is left/CCW; negative theta is right/CW.
- `reason` is one short sentence explaining the completed action.
- Record once when a goal is reached, a turn completes, a 360-degree
  inspection completes, planning fails and the robot is stationary, or an
  emergency stop becomes stationary.
- Never record during motion, at each camera frame, or for an unapproved VLM
  candidate.

The same list is rendered in RViz, used to draw the blue route on the VLM
top-down image, and returned in compact VLM chat history. Do not persist a
coverage grid, full-image history, generic blocked-point list, or duplicate
VLM decision history.

## VLM Context

Every task-mode decision request keeps the normal system/user/assistant chat
form. The system prompt defines the task and every historical field. Assistant
history contains only completed stops in the format above. Images, timestamps,
and analysis are not stored.

The camera and top-down image are sent separately in that order. They are not
combined into one panel. The camera image is the source of `point: x y`.

Allowed current outputs:

```text
point: 0.52 0.71
reason: 直行进入前方通道，避开桌椅。
```

```text
turn: 30
reason: 前方被墙挡住，向左寻找通道。
```

```text
inspect: 360
reason: 相机和俯视图疑似分叉，需要环视确认。
```

```text
target: 1
reason: 已看到任务要求的办公室大门。
```

The target candidate remains locked and requires RViz approval before the task
enters `TARGET_FOUND`.

## Junction Inspection

When the VLM suspects a fork or dead end, it requests `inspect: 360`. After
operator approval:

1. Execute one native Sport 360-degree in-place rotation.
2. Capture approximately eight camera frames at 45-degree intervals.
3. Accumulate a temporary in-memory fused top-down image for the full turn.
4. Leave the normal five-second rolling LiDAR history unchanged.
5. Do not save the inspection images to long-term route memory.
6. Send the eight camera frames separately in rotation order, followed by the
   temporary top-down image.

The VLM then returns one concise decision:

```text
junction: 1
dead_end: 0
point: 0.30 0.40
reason: 前方分叉，左右均可走，选择左侧。
```

```text
junction: 0
dead_end: 0
reason: 环视后确认只是普通通道。
```

```text
junction: 0
dead_end: 1
reason: 一圈只有原路可走，确认是死路。
```

Junction metadata is attached to the relevant stop record: the chosen branch
bearing and its eventual outcome. The VLM only receives a one-line summary for
the current junction; the full topology is not added to every request.

## Dead Ends and Backtracking

When the VLM confirms a dead end, mark the active branch exhausted so normal
exploration cannot choose it again.

`BACKTRACK` uses the recorded stop list in reverse. Send one nearby historical
world point at a time to SCAN, with operator approval for every segment. Do not
ask the VLM to select backtrack points because revisiting known route is
intentionally blocked during normal exploration.

Stop backtracking at the nearest junction with an untried branch. Reinspect the
junction if necessary and ask the VLM to choose a different branch. If no
junction has an untried branch, return to the initial stop and finish as
`EXPLORATION_EXHAUSTED`.

## Interfaces

| Interface | Type | Purpose |
| --- | --- | --- |
| `/mission/control` | `std_msgs/String` | JSON start/stop/restart commands |
| `/mission/status` | `std_msgs/String` | Phase, candidate, approval owner, stop count, result |
| `/mission/context` | `std_msgs/String` | Current task and compact stop history for VLM |
| `/mission/visualization` | `MarkerArray` | Stop route, junctions, dead branches, backtrack target |
| `/go2/vlm_approval` | `std_msgs/String` | Existing VLM candidate and inspection approval |
| `/go2/mission_approval` | `std_msgs/String` | Mission-owned backtrack goal approval |
| `/planning/navigation_status` | `std_msgs/String` | Explicit SCAN planning and arrival events |

SCAN must publish:

- `goal_accepted`
- `goal_reached`
- `plan_rejected`
- `emergency_stop`
- `recovery_backup`
- `plan_failed`

The Wi-Fi bridge forwards the new SCAN status topic. Mission-owned topics stay
on the workstation-local graph.

## RViz

- Add a task instruction text box.
- Add mission start, stop, and restart controls.
- Show a compact phase and status label.
- Keep the current top-down image and streaming VLM output.
- Route the approval button to either the VLM or Mission Manager according to
  the current approval owner.
- Show the stop route and junction/dead-branch markers on the world view.

## Tests

Pure Python tests:

- Relative theta normalization.
- Initial stop and all completed stop event types.
- No recording during motion or for unapproved candidates.
- One-sentence reason handling.
- State transitions for VLM point, turn, target, and inspection.
- Junction branch bookkeeping and dead-end exclusion.
- Reverse-record backtracking and nearest-junction selection.
- Exploration exhaustion and mission restart.

VLM/parser tests:

- Streaming point coordinate is emitted before the trailing reason.
- `inspect: 360`, `junction`, `dead_end`, `branch`, `target`, and `reason`
  parsing.
- Temporary 360 inspection does not alter the normal five-second cloud history.
- Eight ordered camera frames and one temporary top-down image are built without
  persistent image storage.

ROS/build tests:

- Compile the new SCAN status publisher.
- Verify the Wi-Fi bridge forwards navigation status.
- Verify mission, VLM, and SCAN start/stop scripts.

Real-robot acceptance:

- Start a text mission and record the initial four-value pose.
- Drive forward and record the actual stopped pose and reason.
- Suspect a junction, inspect 360 degrees, and obtain a concise decision.
- Enter one branch, identify a dead end, and backtrack along recorded stops.
- Return to the junction and choose another branch.
- Detect a target and complete only after RViz confirmation.
- Stop, restart, and ensure memory is reset only for a new mission.

Do not perform an intentional collision test.

## Defaults

- Manual approval for every physical action.
- Camera-first normal navigation.
- VLM decides suspected junctions, dead ends, and visual target candidates.
- Geometry and SCAN remain authoritative for physical safety.
- The 10 m x 10 m, 5 cm top-down map remains unchanged.
- Exploration is best effort because FAST-LIO may drift and only a local map is
  guaranteed.
