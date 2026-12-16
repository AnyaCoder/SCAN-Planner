"""Pure planning state, candidate choices, and model clients for Jev navigation."""

from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass, replace
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from memory import PlanDecision, SubtaskMemory, one_line as _one_line


JEV_SCENE_DESCRIPTION = (
    "Current Go2 front-camera overlay.\n"
    "Yellow center line: robot heading on the floor. Red side lines: forward "
    "clearance corridor boundaries.\n"
    "HIT: farthest forward ground point before an obstacle after double-cylinder "
    "clearance. MID: halfway from the robot to HIT, useful before a wall or bend.\n"
    "HIT/MID require visible labels; the two 15-degree turns require no label.\n"
)
JEV_ACTION_INSTRUCTION = (
    "Choose HIT when HIT and MID are visible and the floor between the red lines "
    "is clear. This is a forward case; do not turn. Choose MID only when HIT is "
    "at a wall or bend and MID reaches the turn. If an obstacle enters or touches "
    "the floor between the red lines, choose the turn that clears it: right for "
    "an obstacle on the left, left for an obstacle on the right, and toward the "
    "wider clear floor for a centered obstacle. Keep the chosen turn direction "
    "while the obstacle stays on that side. The current image overrides older "
    "action history. A HIT or MID option is valid only when its label is visible."
)


@dataclass(frozen=True)
class Candidate:
    id: str
    kind: str
    description: str
    distance_m: float | None = None
    target_xyz: tuple[float, float, float] | None = None
    pixel: tuple[int, int] | None = None
    radius_px: int = 10
    yaw_delta_rad: float | None = None

    @property
    def option(self) -> str:
        return f"{self.id}: {self.description}"


@dataclass(frozen=True)
class JevDecision:
    action_id: str
    request_vlm: bool
    reason: str
    request_text: str = ""
    response_text: str = ""


def _history_text(history: list[dict[str, str]] | None) -> str:
    if not history:
        return "无"
    blocks = []
    for item in history:
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if role and content:
            blocks.append(f"[{role}]\n{content}")
    return "\n\n".join(blocks) or "无"


@dataclass
class MacroCandidate:
    id: str
    direction: str
    distance_m: float
    angle_deg: float
    target_xy: tuple[float, float] | None = None
    world_angle_deg: float = 0.0
    active: bool = True
    reachable: bool = True
    visited: bool = False
    visits: int = 0
    failures: int = 0
    evidence: str = ""
    origin_xy: tuple[float, float] | None = None
    travelled_m: float = 0.0

    @property
    def description(self) -> str:
        route_state = "visited" if self.visited else "unvisited"
        reachable = "reachable" if self.reachable else "unreachable"
        visibility = "visible" if self.active else "not currently visible"
        evidence = f", evidence: {self.evidence}" if self.evidence else ""
        return (
            f"{self.id}: {self.direction} passage, {self.distance_m:.2f} m, "
            f"bearing {self.angle_deg:+.1f} deg, {reachable}, {route_state}, "
            f"{visibility}, failures={self.failures}{evidence}"
        )


def navigation_candidate(
    candidate_id: str,
    description: str,
    distance_m: float,
    target_xyz: tuple[float, float, float],
    pixel: tuple[int, int] | None,
    radius_px: int | None = None,
) -> Candidate:
    distance = float(distance_m)
    return Candidate(
        id=str(candidate_id),
        kind="forward",
        description=str(description),
        distance_m=distance,
        target_xyz=tuple(float(value) for value in target_xyz),
        pixel=(
            None
            if pixel is None
            else (int(pixel[0]), int(pixel[1]))
        ),
        radius_px=int(radius_px or 10),
    )


def turn_candidate(side: str) -> Candidate:
    direction = side.strip().lower()
    if direction not in {"left", "right"}:
        raise ValueError(f"unknown turn direction: {side}")
    sign = 1.0 if direction == "left" else -1.0
    return Candidate(
        id=f"TURN_{direction.upper()}",
        kind="turn",
        description=f"turn {direction} 15 degrees",
        yaw_delta_rad=sign * math.radians(15.0),
    )


def _candidate_id(direction: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", direction.lower()).strip("_")
    return "M_" + (slug or "passage")


def _angle_difference_deg(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


class MacroCandidateManager:
    def __init__(self) -> None:
        self.candidates: dict[str, MacroCandidate] = {}
        self._stable_signature: frozenset[str] | None = None
        self._pending_signature: frozenset[str] | None = None

    def reset(self) -> None:
        self.candidates.clear()
        self._stable_signature = None
        self._pending_signature = None

    def snapshot(self, active_only: bool = False) -> list[MacroCandidate]:
        candidates = [
            replace(candidate)
            for candidate in self.candidates.values()
            if candidate.active or not active_only
        ]
        return sorted(
            candidates,
            key=lambda candidate: (
                not candidate.active,
                candidate.visited,
                not candidate.reachable,
                candidate.id,
            ),
        )

    def status(self) -> list[dict]:
        return [
            {
                "id": candidate.id,
                "direction": candidate.direction,
                "distance_m": round(candidate.distance_m, 3),
                "angle_deg": round(candidate.angle_deg, 1),
                "target_xy": (
                    None
                    if candidate.target_xy is None
                    else [round(value, 3) for value in candidate.target_xy]
                ),
                "active": candidate.active,
                "reachable": candidate.reachable,
                "visited": candidate.visited,
                "visits": candidate.visits,
                "failures": candidate.failures,
                "evidence": candidate.evidence,
            }
            for candidate in self.snapshot()
        ]

    def update(
        self,
        metadata: dict,
        robot_xy: tuple[float, float],
        yaw_rad: float,
    ) -> tuple[list[MacroCandidate], bool, list[MacroCandidate]]:
        raw_by_direction: dict[str, tuple[str, float, float]] = {}
        for item in metadata.get("candidate_directions") or []:
            try:
                distance = float(item.get("distance_m", 0.0))
                angle = float(item.get("angle_deg", 0.0))
            except (TypeError, ValueError):
                continue
            if distance < 0.5:
                continue
            direction = _one_line(item.get("direction", "passage"))
            previous = raw_by_direction.get(direction)
            if previous is None or distance > previous[1]:
                raw_by_direction[direction] = (direction, distance, angle)

        if not raw_by_direction:
            for direction, key, angle in (
                ("front", "forward_travel_m", 0.0),
                ("left", "left_travel_m", 90.0),
                ("right", "right_travel_m", 270.0),
            ):
                try:
                    distance = float(metadata.get(key, 0.0))
                except (TypeError, ValueError):
                    distance = 0.0
                if distance >= 0.5:
                    raw_by_direction[direction] = (direction, distance, angle)

        active_ids: set[str] = set()
        newly_visited = []
        for direction, distance, angle_deg in raw_by_direction.values():
            candidate_id = _candidate_id(direction)
            candidate = self.candidates.get(candidate_id)
            if candidate is None:
                candidate = MacroCandidate(
                    id=candidate_id,
                    direction=direction,
                    distance_m=distance,
                    angle_deg=angle_deg,
                    origin_xy=robot_xy,
                )
                self.candidates[candidate_id] = candidate
            candidate.distance_m = distance
            candidate.angle_deg = angle_deg
            candidate.active = True
            world_angle = math.radians(angle_deg) + yaw_rad
            candidate.world_angle_deg = math.degrees(world_angle) % 360.0
            candidate.target_xy = (
                robot_xy[0] + distance * math.cos(world_angle),
                robot_xy[1] + distance * math.sin(world_angle),
            )
            active_ids.add(candidate_id)

            if candidate.origin_xy is not None:
                dx = robot_xy[0] - candidate.origin_xy[0]
                dy = robot_xy[1] - candidate.origin_xy[1]
                travelled = dx * math.cos(world_angle) + dy * math.sin(world_angle)
                candidate.travelled_m = max(candidate.travelled_m, travelled)
                visit_distance = min(2.0, max(0.7, 0.75 * distance))
                if not candidate.visited and travelled >= visit_distance:
                    candidate.visited = True
                    newly_visited.append(candidate)

        for candidate in self.candidates.values():
            if candidate.id not in active_ids:
                candidate.active = False

        signature = frozenset(
            candidate.id
            for candidate in self.candidates.values()
            if candidate.active
        )
        changed = False
        if self._stable_signature is None:
            self._stable_signature = signature
        elif signature != self._stable_signature:
            if signature == self._pending_signature:
                changed = True
                self._stable_signature = signature
                self._pending_signature = None
            else:
                self._pending_signature = signature
        else:
            self._pending_signature = None
        return list(self.candidates.values()), changed, newly_visited

    def mark_action(
        self,
        success: bool,
        heading_rad: float,
        reason: str,
    ) -> MacroCandidate | None:
        heading_deg = math.degrees(heading_rad) % 360.0
        candidates = [
            candidate
            for candidate in self.candidates.values()
            if candidate.active
        ]
        if not candidates:
            return None
        candidate = min(
            candidates,
            key=lambda item: _angle_difference_deg(
                item.world_angle_deg,
                heading_deg,
            ),
        )
        if _angle_difference_deg(
            candidate.world_angle_deg,
            heading_deg,
        ) > 45.0:
            return None
        note = _one_line(reason)
        if success:
            candidate.visits += 1
            candidate.failures = 0
            candidate.reachable = True
        else:
            candidate.failures += 1
            candidate.reachable = candidate.failures < 2
        candidate.evidence = (
            f"{candidate.evidence} | {note}" if candidate.evidence else note
        )[-300:]
        return candidate

    def apply_assessments(self, assessments: tuple[dict, ...]) -> None:
        for assessment in assessments:
            candidate_id = str(assessment.get("id", ""))
            candidate = self.candidates.get(candidate_id)
            if candidate is None:
                continue
            evidence = _one_line(assessment.get("evidence", ""))
            if evidence:
                candidate.evidence = evidence[-300:]
            if isinstance(assessment.get("visited"), bool):
                candidate.visited = assessment["visited"]
            if isinstance(assessment.get("reachable"), bool):
                candidate.reachable = assessment["reachable"]


def build_jev_decision(
    state: str,
    candidates: list[Candidate],
    image_jpeg: bytes,
    jev_url: str,
    timeout_s: float = 20.0,
    history: list[dict[str, str]] | None = None,
) -> JevDecision:
    if not candidates:
        raise RuntimeError("Jev request has no executable candidate")
    payload = {
        "state": (
            f"Conversation:\n{_history_text(history)}\n\n"
            f"Current state:\n{state}"
        ),
        "questions": [
            {
                "name": "action",
                "instruction": JEV_ACTION_INSTRUCTION,
                "options": [candidate.option for candidate in candidates],
            },
            {
                "name": "slow_plan",
                "instruction": (
                    "Choose yes when the image changes the subtask assessment "
                    "or the next motion needs a new plan."
                ),
                "options": [
                    "no: keep the current subtask",
                    "yes: ask VLM to update the subtask",
                ],
            },
        ],
        "image_base64": (
            "data:image/jpeg;base64,"
            + base64.b64encode(image_jpeg).decode("ascii")
        ),
    }
    response = post_json(jev_url, payload, timeout_s)
    answers = {
        str(answer.get("name")): str(answer.get("decision", ""))
        for answer in response.get("answers") or []
    }
    valid_ids = {candidate.id for candidate in candidates}
    action_id = answers.get("action", "").split(":", 1)[0].strip()
    if action_id not in valid_ids:
        raise RuntimeError(f"Jev returned an unknown action: {answers.get('action')!r}")
    slow = answers.get("slow_plan", "").lower()
    return JevDecision(
        action_id=action_id,
        request_vlm=slow.startswith("yes"),
        reason=_one_line(answers.get("action", "")),
        request_text=state,
        response_text=json.dumps(
            {
                "action": answers.get("action", ""),
                "slow_plan": answers.get("slow_plan", ""),
            },
            ensure_ascii=False,
        ),
    )


def build_plan_payload(
    task: str,
    memory: SubtaskMemory,
    macro: list[MacroCandidate],
    front_jpeg: bytes,
    navigation_state: dict | None = None,
) -> tuple[str, list[bytes], str]:
    macro_text = ", ".join(
        f"{item.id}={item.distance_m:.1f}m"
        for item in macro
    ) or "none"
    navigation_state = navigation_state or {}
    pose = navigation_state.get("robot_pose") or {}
    pose_text = (
        f"x={float(pose.get('x', 0.0)):.2f} m, "
        f"y={float(pose.get('y', 0.0)):.2f} m, "
        f"yaw={float(pose.get('yaw_deg', 0.0)):.1f} deg"
        if pose else "unavailable"
    )
    recent_route = navigation_state.get("recent_route") or []
    route_text = " | ".join(
        (
            f"({float(item.get('x', 0.0)):.2f},"
            f"{float(item.get('y', 0.0)):.2f})"
        )
        for item in recent_route[-8:]
    ) or "none"
    action = navigation_state.get("current_action") or {}
    if action:
        distance = action.get("distance_m")
        action_text = (
            f"{action.get('id', '')} at {float(distance):.2f} m"
            if distance is not None
            else f"{action.get('id', '')} executing"
        )
    else:
        action_text = "none"
    user_prompt = f"""原任务：
{task}

当前子任务：
{memory.subtask}

完成条件：
{memory.completion}

子任务记忆：
{memory.text}

已完成子任务：
{" | ".join(memory.trajectory[-3:]) or "无"}

当前位姿：
{pose_text}

最近路线：
{route_text}

当前动作：
{action_text}

通道距离：
{macro_text}

图片：
图1：前置相机，标有 Jev 可选的 HIT/MID 地面点。
"""
    images = [front_jpeg]
    system_prompt = (
        "你是 Go2 长程导航的慢规划器，负责管理子任务、完成条件和子任务记忆。"
        "Jev 根据当前画面选择可见的 HIT/MID 地面点或左转、右转 15 度。你的输出只包含子任务"
        "状态、下一子任务、完成条件和一句画面依据。\n\n"
        "判断当前子任务：\n"
        "- continue：继续当前子任务，subtask 和 completion 为空。\n"
        "- advance：当前子任务完成，给出下一个子任务和完成条件。\n"
        "- complete：整个原任务完成，subtask 和 completion 为空。\n"
        "evidence 用一句中文说明决定性画面证据。\n\n"
        '只返回 JSON：{"status":"continue|advance|complete","subtask":"...",'
        '"completion":"...","evidence":"..."}'
    )
    return user_prompt, images, system_prompt


def request_plan_update(
    api_url: str,
    api_key: str,
    model: str,
    memory: SubtaskMemory,
    macro: list[MacroCandidate],
    front_jpeg: bytes,
    timeout_s: float = 60.0,
    navigation_state: dict | None = None,
    on_context: Callable[
        [str, str, list[tuple[str, bytes]], list[dict[str, str]]],
        None,
    ]
    | None = None,
) -> PlanDecision:
    user_prompt, images, system_prompt = build_plan_payload(
        memory.task,
        memory,
        macro,
        front_jpeg,
        navigation_state,
    )
    if on_context is not None:
        on_context(
            system_prompt,
            user_prompt,
            [("图1 前置相机", front_jpeg)],
            [dict(item) for item in memory.vlm_history],
        )
    content = [{"type": "text", "text": user_prompt}]
    for image in images:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": (
                        "data:image/jpeg;base64,"
                        + base64.b64encode(image).decode("ascii")
                    )
                },
            }
        )
    messages = [
        {"role": "system", "content": system_prompt},
        *[dict(item) for item in memory.vlm_history],
        {"role": "user", "content": content},
    ]
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 320,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    response = post_json(
        api_url,
        payload,
        timeout_s,
        headers={"Authorization": "Bearer " + api_key},
    )
    message = response["choices"][0]["message"]
    text = message.get("content") or message.get("reasoning_content") or ""
    return replace(
        parse_plan_decision(text),
        request_text=user_prompt,
        response_text=str(text).strip(),
    )


def parse_plan_decision(text: str) -> PlanDecision:
    cleaned = str(text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match is None:
            raise RuntimeError("VLM plan response has no JSON object") from exc
        data = json.loads(match.group(0))
    status = str(data.get("status", "")).strip().lower()
    if status not in {"continue", "advance", "complete"}:
        raise RuntimeError(f"VLM plan status is invalid: {status!r}")
    subtask = _one_line(data.get("subtask", ""))
    completion = _one_line(data.get("completion", ""))
    evidence = _one_line(data.get("evidence", ""))
    if status == "advance" and (not subtask or not completion):
        raise RuntimeError("VLM advance response has no next subtask or completion")
    assessments = []
    for item in data.get("candidate_assessment") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        assessment = {
            "id": str(item["id"]),
            "evidence": _one_line(item.get("evidence", "")),
        }
        for key in ("visited", "reachable"):
            if isinstance(item.get(key), bool):
                assessment[key] = item[key]
        assessments.append(assessment)
    return PlanDecision(
        status,
        subtask,
        completion,
        evidence,
        tuple(assessments),
    )


def post_json(
    url: str,
    payload: dict,
    timeout_s: float,
    headers: dict | None = None,
) -> dict:
    request_headers = {"Content-Type": "application/json"}
    request_headers.update(headers or {})
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[-500:]}") from exc
    except (URLError, OSError, ValueError) as exc:
        raise RuntimeError(str(exc)) from exc
