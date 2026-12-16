"""Text-only task memory and action history, independent of ROS and model I/O."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field


def one_line(value: str) -> str:
    return " ".join(str(value or "").split())


@dataclass(frozen=True)
class PlanDecision:
    status: str
    subtask: str
    completion: str
    evidence: str
    candidate_assessments: tuple[dict, ...] = ()
    request_text: str = ""
    response_text: str = ""


@dataclass
class ActionRecord:
    id: str
    text: str
    timestamp: str
    line_index: int
    assessment: str = ""

    @property
    def line(self) -> str:
        verdict = {
            "blocked": "仍有障碍，需要继续转弯避开",
            "passable": "面前有可行区域，推荐前行，不推荐继续转弯",
        }.get(self.assessment, "")
        return f"[历史 {self.timestamp}] {self.text}" + (f"，{verdict}" if verdict else "")


@dataclass
class SubtaskMemory:
    task: str = ""
    subtask: str = ""
    completion: str = ""
    lines: list[str] = field(default_factory=list)
    actions: list[ActionRecord] = field(default_factory=list)
    action_ids: set[str] = field(default_factory=set)
    short_term: str = ""
    trajectory: list[str] = field(default_factory=list)
    vlm_history: list[dict[str, str]] = field(default_factory=list)
    jev_history: list[dict[str, str]] = field(default_factory=list)
    revision: int = 0

    def begin(self, task: str) -> None:
        self.task = self.subtask = one_line(task)
        self.completion = "完成原任务"
        self.lines = [f"子任务开始：{self.task}。"]
        self.actions.clear()
        self.action_ids.clear()
        self.short_term = ""
        self.trajectory.clear()
        self.vlm_history.clear()
        self.jev_history.clear()
        self.revision += 1

    def append(self, text: str) -> None:
        line = one_line(text)
        if line:
            self.lines.append(line)

    def record_action(self, text: str, action_id: str) -> str:
        action = one_line(text)
        if not action or not action_id or action_id in self.action_ids:
            return ""
        record = ActionRecord(action_id, action, time.strftime("%H:%M:%S"), len(self.lines))
        self.action_ids.add(action_id)
        self.actions.append(record)
        self.lines.append(record.line)
        return record.line

    def assess_action(self, action_id: str, assessment: str) -> str:
        if assessment not in {"blocked", "passable"}:
            return ""
        for action in reversed(self.actions):
            if action.id == action_id:
                if action.assessment == assessment:
                    return ""
                action.assessment = assessment
                self.lines[action.line_index] = action.line
                return action.line
        return ""

    def apply_plan(self, plan: PlanDecision) -> None:
        self.append_vlm_exchange(plan.request_text, plan.response_text)
        if plan.status == "continue":
            self.append(f"VLM 判断：继续当前子任务；{plan.evidence}")
        elif plan.status == "complete":
            self.append(f"VLM 判断：整个任务完成；{plan.evidence}")
        else:
            self.trajectory.append("；".join(self.lines))
            self.subtask = one_line(plan.subtask)
            self.completion = one_line(plan.completion)
            self.lines = [
                f"VLM 判断：上一个子任务完成；{plan.evidence}",
                f"子任务开始：{self.subtask}。",
                f"完成条件：{self.completion}。",
            ]
            self.actions.clear()
            self.vlm_history.clear()
            self.jev_history.clear()
            self.revision += 1

    def append_vlm_exchange(self, user: str, assistant: str) -> None:
        append_exchange(self.vlm_history, user, assistant)

    def append_jev_exchange(self, user: str, assistant: str) -> None:
        append_exchange(self.jev_history, user, assistant)
        del self.jev_history[:-4]

    def clear_local(self) -> None:
        if not (self.actions or self.short_term or self.jev_history):
            return
        action_indices = {action.line_index for action in self.actions}
        self.lines = [line for index, line in enumerate(self.lines) if index not in action_indices]
        self.actions.clear()
        self.short_term = ""
        self.jev_history.clear()
        self.revision += 1

    def set_short_term(self, text: str) -> None:
        clean = str(text or "").strip()
        if clean != self.short_term:
            self.short_term = clean
            self.revision += 1

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def local_text(self) -> str:
        return "\n".join(action.line for action in self.actions[-6:])

    def snapshot(self) -> SubtaskMemory:
        return copy.deepcopy(self)


def append_exchange(history: list[dict[str, str]], user: str, assistant: str) -> None:
    user, assistant = str(user or "").strip(), str(assistant or "").strip()
    if user and assistant:
        history.extend([
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ])
