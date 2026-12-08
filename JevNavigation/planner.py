"""Pure planning state, candidate choices, and model clients for Jev navigation."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Candidate:
    id: str
    kind: str
    description: str
    distance_m: float | None = None
    target_xyz: tuple[float, float, float] | None = None
    pixel: tuple[int, int] | None = None
    radius_px: int = 10

    @property
    def option(self) -> str:
        return f"{self.id}: {self.description}"


@dataclass(frozen=True)
class JevDecision:
    action_id: str
    request_vlm: bool
    reason: str


@dataclass(frozen=True)
class PlanDecision:
    status: str
    subtask: str
    completion: str
    evidence: str


@dataclass
class SubtaskMemory:
    task: str = ""
    subtask: str = ""
    completion: str = ""
    lines: list[str] = field(default_factory=list)
    trajectory: list[str] = field(default_factory=list)

    def begin(self, task: str) -> None:
        clean_task = _one_line(task)
        self.task = clean_task
        self.subtask = clean_task
        self.completion = "完成原任务"
        self.lines = [f"子任务开始：{clean_task}。"]
        self.trajectory = []

    def append(self, text: str) -> None:
        line = _one_line(text)
        if line:
            self.lines.append(line)

    def append_action(self, text: str) -> None:
        self.append(text)

    def apply_plan(self, plan: PlanDecision) -> None:
        if plan.status == "continue":
            self.append(f"VLM 判断：继续当前子任务；{plan.evidence}")
            return
        if plan.status == "complete":
            self.append(f"VLM 判断：整个任务完成；{plan.evidence}")
            return
        completed = "；".join(self.lines)
        self.trajectory.append(completed)
        self.subtask = _one_line(plan.subtask)
        self.completion = _one_line(plan.completion)
        self.lines = [
            f"VLM 判断：上一个子任务完成；{plan.evidence}",
            f"子任务开始：{self.subtask}。",
            f"完成条件：{self.completion}。",
        ]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass(frozen=True)
class MacroCandidate:
    direction: str
    distance_m: float
    angle_deg: float

    @property
    def description(self) -> str:
        return (
            f"{self.direction} passage, {self.distance_m:.2f} m, "
            f"bearing {self.angle_deg:+.1f} deg"
        )


def _one_line(value: str) -> str:
    return " ".join(str(value or "").split()).strip()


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


def macro_candidates(metadata: dict) -> list[MacroCandidate]:
    result = []
    for item in metadata.get("candidate_directions") or []:
        try:
            distance = float(item.get("distance_m", 0.0))
            angle = float(item.get("angle_deg", 0.0))
        except (TypeError, ValueError):
            continue
        if distance <= 0.0:
            continue
        result.append(
            MacroCandidate(
                _one_line(item.get("direction", "passage")),
                distance,
                angle,
            )
        )
    return result[:4]


def build_jev_decision(
    state: str,
    candidates: list[Candidate],
    image_jpeg: bytes,
    jev_url: str,
    timeout_s: float = 20.0,
) -> JevDecision:
    if not candidates:
        raise RuntimeError("Jev request has no executable candidate")
    payload = {
        "state": state,
        "questions": [
            {
                "name": "action",
                "instruction": (
                    "Choose one executable action that advances the current subtask. "
                    "HIT reaches the forward obstacle intersection; MID stops halfway."
                ),
                "options": [candidate.option for candidate in candidates],
            },
            {
                "name": "slow_plan",
                "instruction": "Request a slower VLM update when scene evidence or subtask progress needs reevaluation.",
                "options": [
                    "no: continue with the current subtask",
                    "yes: request a VLM update",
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
    )


def build_plan_payload(
    task: str,
    memory: SubtaskMemory,
    macro: list[MacroCandidate],
    front_jpeg: bytes,
    topdown_jpeg: bytes | None,
) -> tuple[str, list[bytes], str]:
    macro_text = "; ".join(item.description for item in macro) or "none"
    prompt = f"""Update the long-horizon navigation plan from the current robot stop.

Original task:
{task}

Current subtask:
{memory.subtask}

Completion condition:
{memory.completion}

Append-only subtask memory:
{memory.text}

Earlier completed subtask summaries:
{" | ".join(memory.trajectory[-3:]) or "none"}

Program-generated reachable macro choices:
{macro_text}

Use the front camera and top-down map as current evidence. Return only JSON:
{{"status":"continue|advance|complete","subtask":"...","completion":"...","evidence":"..."}}

- continue: the current subtask remains appropriate.
- advance: the current subtask is complete; provide the next executable subtask.
- complete: the whole original task is complete.
"""
    images = [front_jpeg]
    if topdown_jpeg:
        images.append(topdown_jpeg)
    return prompt, images, (
        "You are the slow planner for a Go2 office-navigation system. "
        "Use the supplied visual evidence and compact route memory. "
        "Return the requested JSON object."
    )


def request_plan_update(
    api_url: str,
    api_key: str,
    model: str,
    memory: SubtaskMemory,
    macro: list[MacroCandidate],
    front_jpeg: bytes,
    topdown_jpeg: bytes | None,
    timeout_s: float = 60.0,
) -> PlanDecision:
    prompt, images, system_prompt = build_plan_payload(
        memory.task, memory, macro, front_jpeg, topdown_jpeg
    )
    content = [{"type": "text", "text": prompt}]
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
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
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
    return parse_plan_decision(text)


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
    return PlanDecision(status, subtask, completion, evidence)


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
