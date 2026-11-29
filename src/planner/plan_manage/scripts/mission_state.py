#!/usr/bin/env python3
"""ROS-independent mission state and stop-route memory for Go2 exploration."""

from dataclasses import dataclass, field
from enum import Enum
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple


def normalize_angle_deg(angle_deg: float) -> float:
    angle = float(angle_deg)
    if not math.isfinite(angle):
        raise ValueError("angle must be finite")
    normalized = (angle + 180.0) % 360.0 - 180.0
    if normalized == -180.0 and angle > 0.0:
        return 180.0
    return normalized


def compact_reason(value: Any, fallback: str = "完成导航动作") -> str:
    text = " ".join(str(value or "").split())
    if not text:
        text = fallback
    sentence_end = re.search(r"[。！？!?]|\.(?=\s|$)", text)
    if sentence_end:
        text = text[:sentence_end.end()]
    if len(text) > 80:
        text = text[:77].rstrip() + "..."
    if text[-1] not in ".!?。！？":
        text += "。"
    return text


@dataclass(frozen=True)
class PoseSample:
    x: float
    y: float
    z: float
    yaw_rad: float
    speed_mps: float = 0.0


@dataclass
class StopRecord:
    x: float
    y: float
    z: float
    theta_deg: float
    reason: str

    @property
    def xyz(self) -> Tuple[float, float, float]:
        return self.x, self.y, self.z

    def as_dict(self) -> Dict[str, Any]:
        return {
            "pose": [
                round(self.x, 3),
                round(self.y, 3),
                round(self.z, 3),
                round(self.theta_deg, 1),
            ],
            "reason": self.reason,
        }


@dataclass
class JunctionBranch:
    world_bearing_deg: float
    outcome: str = "selected"
    reason: str = ""


@dataclass
class JunctionRecord:
    stop_index: int
    branches: List[JunctionBranch] = field(default_factory=list)
    exhausted: bool = False

    def summary(self, yaw_deg: float) -> str:
        if not self.branches:
            return "当前路口尚无已尝试分支。"
        parts = []
        for branch in self.branches:
            parts.append(
                "%+.0f° %s%s"
                % (
                    normalize_angle_deg(branch.world_bearing_deg - yaw_deg),
                    branch.outcome,
                    (" " + branch.reason) if branch.reason else "",
                )
            )
        return "；".join(parts)


class Phase(str, Enum):
    IDLE = "IDLE"
    OBSERVE = "OBSERVE"
    WAIT_APPROVAL = "WAIT_APPROVAL"
    MOVING = "MOVING"
    TURNING = "TURNING"
    INSPECT_APPROVAL = "INSPECT_APPROVAL"
    INSPECTING = "INSPECTING"
    JUNCTION_DECISION = "JUNCTION_DECISION"
    BACKTRACK_APPROVAL = "BACKTRACK_APPROVAL"
    BACKTRACKING = "BACKTRACKING"
    RECOVERING = "RECOVERING"
    STOPPING = "STOPPING"
    TARGET_PENDING = "TARGET_PENDING"
    TARGET_FOUND = "TARGET_FOUND"
    EXPLORATION_EXHAUSTED = "EXPLORATION_EXHAUSTED"
    ABORTED = "ABORTED"


@dataclass
class MissionAction:
    kind: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PendingStop:
    reason: str
    after: str
    stable_since: Optional[float] = None
    stable_yaw_rad: float = 0.0


class MissionMachine:
    """Owns mission phase, approved stop history, and backtracking policy."""

    stop_speed_mps = 0.06
    stop_hold_sec = 0.45
    stop_yaw_tolerance_deg = 2.0
    arrival_radius_m = 0.45
    repeat_radius_m = 0.45
    max_vlm_errors = 5
    max_branch_retries = 3
    scan_ack_timeout = 5.0
    scan_motion_timeout = 90.0
    stop_timeout = 8.0

    def __init__(self) -> None:
        self.phase = Phase.IDLE
        self.mission_id = 0
        self.instruction = ""
        self.initial_pose: Optional[PoseSample] = None
        self.pose: Optional[PoseSample] = None
        self.stops: List[StopRecord] = []
        self.junctions: List[JunctionRecord] = []
        self.current_goal: Optional[Tuple[float, float, float]] = None
        self.current_goal_source = ""
        self.goal_id = ""
        self.motion_deadline: Optional[float] = None
        self.active_reason = ""
        self.pending_stop: Optional[PendingStop] = None
        self.reason = ""
        self.vlm_errors = 0
        self.repeat_rejections = 0
        self.last_rejected_key: Optional[Tuple[int, int]] = None
        self.active_junction_index: Optional[int] = None
        self.active_branches: List[Tuple[int, JunctionBranch]] = []
        self.pending_branch: Optional[Tuple[int, JunctionBranch]] = None
        self.branch_retries = 0
        self.rejected_turn: Optional[float] = None
        self.backtrack_points: List[Tuple[float, float, float]] = []
        self.backtrack_destination_index: Optional[int] = None
        self.completion_reason = ""

    def active(self) -> bool:
        return self.phase not in {
            Phase.IDLE,
            Phase.TARGET_FOUND,
            Phase.EXPLORATION_EXHAUSTED,
            Phase.ABORTED,
        }

    def start(
        self, instruction: str, pose: PoseSample, now: float
    ) -> List[MissionAction]:
        del now
        clean_instruction = " ".join(str(instruction or "").split())
        if not clean_instruction:
            return [
                MissionAction(
                    "status",
                    {"ok": False, "error": "任务指令不能为空"},
                )
            ]
        if self.active() or pose.speed_mps > self.stop_speed_mps:
            return [
                MissionAction(
                    "status",
                    {
                        "ok": False,
                        "error": "已有任务运行中，或机器人尚未停稳",
                        "phase": self.phase.value,
                        "instruction": self.instruction,
                    },
                )
            ]

        self.mission_id += 1
        self.instruction = clean_instruction[:200]
        self.initial_pose = pose
        self.pose = pose
        self.stops = [
            StopRecord(
                pose.x,
                pose.y,
                pose.z,
                0.0,
                "任务开始，记录初始位置。",
            )
        ]
        self.junctions = []
        self.current_goal = None
        self.current_goal_source = ""
        self.goal_id = ""
        self.motion_deadline = None
        self.active_reason = ""
        self.pending_stop = None
        self.reason = "任务开始，正在观察环境。"
        self.vlm_errors = 0
        self.repeat_rejections = 0
        self.last_rejected_key = None
        self.active_junction_index = None
        self.active_branches = []
        self.pending_branch = None
        self.branch_retries = 0
        self.rejected_turn = None
        self.backtrack_points = []
        self.backtrack_destination_index = None
        self.completion_reason = ""
        self.phase = Phase.OBSERVE
        return [
            MissionAction("context"),
            MissionAction("vlm", {"command": "reselect"}),
            self._status_action(),
        ]

    def stop(self, reason: str = "操作员停止任务", *, now: float = 0.0) -> List[MissionAction]:
        if not self.active() or self.phase == Phase.STOPPING:
            return [self._status_action()]
        self.completion_reason = compact_reason(reason, "任务停止")
        actions = [
            MissionAction("vlm", {"command": "hold"}),
        ]
        if self.phase in {
            Phase.MOVING, Phase.BACKTRACKING, Phase.RECOVERING, Phase.TURNING, Phase.INSPECTING,
        } or self.pending_stop is not None:
            self.phase = Phase.STOPPING
            self.reason = "已请求停止，等待里程计确认停稳。"
            self.motion_deadline = now + self.stop_timeout
            if self.goal_id:
                actions.append(MissionAction("cancel_scan"))
            if self.pending_stop is not None:
                self.pending_stop.after = "abort"
        else:
            return actions + self._complete(Phase.ABORTED, self.completion_reason)
        return actions + [
            MissionAction("context"), self._status_action(),
        ]

    def tick(self, now: float) -> List[MissionAction]:
        if self.motion_deadline is None or now < self.motion_deadline:
            return []
        if self.phase == Phase.STOPPING:
            return self._complete(Phase.ABORTED, self.completion_reason + " 未收到停车确认。")
        return self.stop("等待 SCAN 回执或执行结果超时。", now=now)

    def update_pose(
        self, pose: PoseSample, now: float
    ) -> List[MissionAction]:
        self.pose = pose
        actions: List[MissionAction] = []
        if self.pending_stop is None:
            return actions
        if pose.speed_mps > self.stop_speed_mps:
            self.pending_stop.stable_since = None
            return actions
        yaw_change = abs(normalize_angle_deg(math.degrees(
            pose.yaw_rad - self.pending_stop.stable_yaw_rad
        )))
        if self.pending_stop.stable_since is None or yaw_change > self.stop_yaw_tolerance_deg:
            self.pending_stop.stable_since = now
            self.pending_stop.stable_yaw_rad = pose.yaw_rad
            return actions
        if now - self.pending_stop.stable_since < self.stop_hold_sec:
            return actions
        actions.extend(self._commit_stop())
        return actions

    def handle_vlm_status(
        self, status: Dict[str, Any], now: float
    ) -> List[MissionAction]:
        if not self.active() or not isinstance(status, dict) or status.get("preliminary"):
            return []
        actions: List[MissionAction] = []
        event = str(status.get("mission_event", "")).strip()
        if self.phase == Phase.STOPPING:
            if event == "turn_rejected":
                return self._complete(Phase.ABORTED, self.completion_reason)
            if event in {"turn_completed", "turn_failed", "inspect_completed", "inspect_failed"}:
                self.pending_stop = PendingStop(
                    compact_reason(status.get("reason"), "已批准的动作结束"), "abort"
                )
            return []
        if event == "turn_rejected" and self.phase in {Phase.TURNING, Phase.INSPECTING}:
            self.rejected_turn = float(status["turn_delta_deg"])
            self.pending_branch = None
            if status.get("control_mode") == "junction_branch":
                return self._retry_junction("SCAN 拒绝了该分支的原地转向。")
            self.phase = Phase.OBSERVE
            self.reason = "SCAN 拦截了转向，正在重新观察。"
            return [MissionAction("vlm", {"command": "reselect"}), self._status_action()]
        if event == "motion_blocked" and self.phase in {
            Phase.OBSERVE, Phase.WAIT_APPROVAL, Phase.INSPECT_APPROVAL,
            Phase.TARGET_PENDING, Phase.JUNCTION_DECISION,
        }:
            self.phase = Phase.OBSERVE
            self.pending_branch = None
            self.reason = compact_reason(status.get("reason"), "当前没有可批准的动作")
            return [self._status_action()]
        if not status.get("ok", True):
            if event in {"turn_failed", "inspect_failed"}:
                self.pending_stop = PendingStop(
                    compact_reason(status.get("detail") or status.get("reason"), "原地转向失败"),
                    "abort",
                )
                self.completion_reason = self.pending_stop.reason
                return []
            if self.phase not in {
                Phase.OBSERVE, Phase.WAIT_APPROVAL, Phase.INSPECT_APPROVAL,
                Phase.JUNCTION_DECISION, Phase.TARGET_PENDING,
            }:
                return []
            self.vlm_errors += 1
            self.reason = "VLM 请求失败：%s" % status.get("error", "unknown")
            if self.vlm_errors >= self.max_vlm_errors:
                return self._complete(Phase.ABORTED, self.reason)
            command = "decide" if self.phase == Phase.JUNCTION_DECISION else "reselect"
            return [MissionAction("vlm", {"command": command}), self._status_action()]

        if not event and not status.get("approval_required"):
            return []
        if (status.get("approval_required") or event in {
            "target_candidate", "inspect_candidate", "junction_decision",
        }) and self.phase not in {
            Phase.OBSERVE, Phase.WAIT_APPROVAL, Phase.TARGET_PENDING,
            Phase.INSPECT_APPROVAL, Phase.JUNCTION_DECISION,
        }:
            return []
        self.vlm_errors = 0
        reason = compact_reason(
            status.get("reason"),
            "VLM 完成一次导航判断",
        )
        self.active_reason = reason
        self.reason = reason

        if event == "target_approved":
            if self.phase != Phase.TARGET_PENDING:
                return []
            return self._complete(Phase.TARGET_FOUND, "已确认任务目标：%s" % reason)

        if event == "junction_decision":
            return self._handle_junction_decision(status, reason)

        if status.get("approval_required") or event in ("target_candidate", "inspect_candidate"):
            self.pending_branch = None
            if event == "target_candidate" or status.get("control_mode") == "target_candidate":
                phase = Phase.TARGET_PENDING
            elif event == "inspect_candidate":
                phase = Phase.INSPECT_APPROVAL
            else:
                if self._candidate_repeats_route(status):
                    return self._reject_repeated_candidate(status)
                phase = Phase.WAIT_APPROVAL
            return self._request_vlm_approval(phase, status)

        if event == "inspect_executing":
            self.phase = Phase.INSPECTING
            return [self._status_action()]

        if event == "inspect_completed":
            self.pending_stop = PendingStop(
                reason or "完成360度环视。",
                "junction_decision",
            )
            return []

        if event == "turn_executing":
            self.phase = Phase.TURNING
            return [self._status_action()]

        if event == "branch_approved" and self.pending_branch:
            self._activate_branch()
            self.phase = Phase.OBSERVE
            return [
                MissionAction("context"),
                MissionAction("vlm", {"command": "reselect"}),
                self._status_action(),
            ]

        if event == "turn_completed":
            if status.get("control_mode") == "junction_branch":
                self._activate_branch()
            self.pending_stop = PendingStop(reason or "原地转向完成。", "observe")
            return []

        if event == "goal_publishing":
            if self.phase not in {Phase.OBSERVE, Phase.WAIT_APPROVAL}:
                return []
            target = status.get("target_xyz")
            if isinstance(target, (list, tuple)) and len(target) >= 3:
                self.current_goal = (
                    float(target[0]),
                    float(target[1]),
                    float(target[2]),
                )
                self.current_goal_source = "vlm"
                self.goal_id = status.get("goal_id", "")
                self.motion_deadline = now + self.scan_ack_timeout
                self.phase = Phase.MOVING
                actions.append(self._status_action())
            return actions

        actions.append(self._status_action())
        return actions

    def _request_vlm_approval(
        self, phase: Phase, candidate: Dict[str, Any]
    ) -> List[MissionAction]:
        self.phase = phase
        return [
            MissionAction("context"),
            self._status_action(
                approval_required=True,
                approval_owner="vlm",
                candidate=candidate,
            ),
        ]

    def handle_scan_status(
        self, status: Dict[str, Any], now: float
    ) -> List[MissionAction]:
        if self.current_goal is None or not isinstance(status, dict):
            return []
        if self.goal_id and status.get("goal_id") != self.goal_id:
            return []
        event = str(status.get("event", "")).strip()
        if event == "goal_accepted":
            if self.phase == Phase.STOPPING:
                return []
            self.reason = "SCAN 已接受目标。"
            self.motion_deadline = now + self.scan_motion_timeout
            return [self._status_action()]
        if event == "goal_cancelled":
            label = "SCAN 已取消目标，等待停稳。"
            if self.phase != Phase.STOPPING:
                self.phase = Phase.STOPPING
                self.completion_reason = (
                    "Go2 已取消目标，工作站与规划器的连接中断。"
                    if status.get("detail") == "Mission connection lease expired"
                    else "SCAN 已取消目标。"
                )
                self.motion_deadline = now + self.stop_timeout
            self.pending_stop = PendingStop(label, "abort")
            self.reason = label
            return [self._status_action()]
        if event == "goal_reached":
            after = "backtrack_next" if self.current_goal_source == "backtrack" else "observe"
            self.pending_stop = PendingStop(
                self.active_reason or "到达SCAN目标。",
                "abort" if self.phase == Phase.STOPPING else after,
            )
            return []
        if event == "emergency_stop":
            if self.phase != Phase.STOPPING:
                self.phase = Phase.RECOVERING
                self.reason = "SCAN 已紧急停止，等待规划器确认结果。"
                return [self._status_action()]
            return []
        if event in ("plan_rejected", "plan_failed"):
            label = {
                "plan_rejected": "规划失败",
                "plan_failed": "连续规划失败",
            }[event]
            detail = compact_reason(status.get("detail"), label)
            after = "backtrack_retry" if self.current_goal_source == "backtrack" else "observe"
            self.pending_stop = PendingStop(
                "%s，%s" % (label, detail),
                "abort" if self.phase == Phase.STOPPING else after,
            )
            self.reason = self.pending_stop.reason
            return [self._status_action()]
        if event == "recovery_backup":
            if self.phase == Phase.STOPPING:
                return []
            self.phase = Phase.RECOVERING
            self.reason = "SCAN 正在自动后退恢复。"
            return [self._status_action()]
        return []

    def handle_mission_approval(
        self, command: str, now: float
    ) -> List[MissionAction]:
        normalized = str(command or "").strip().lower()
        if self.phase != Phase.BACKTRACK_APPROVAL:
            return [self._status_action()]
        if normalized == "reject":
            return self._complete(Phase.ABORTED, "操作员拒绝回退目标。")
        if normalized != "approve":
            return []
        if not self.backtrack_points:
            return self._finish_backtrack()
        point = self.backtrack_points.pop(0)
        self.current_goal = point
        self.current_goal_source = "backtrack"
        self.motion_deadline = now + self.scan_ack_timeout
        self.active_reason = "沿已记录轨迹回退。"
        self.phase = Phase.BACKTRACKING
        self.reason = self.active_reason
        return [
            MissionAction(
                "scan_goal",
                {
                    "x": point[0],
                    "y": point[1],
                    "z": point[2],
                    "source": "backtrack",
                },
            ),
            self._status_action(),
        ]

    def context_payload(self) -> Dict[str, Any]:
        junction = None
        if (
            self.active_junction_index is not None
            and 0 <= self.active_junction_index < len(self.junctions)
        ):
            record = self.junctions[self.active_junction_index]
            junction = {
                "summary": record.summary(math.degrees(self.pose.yaw_rad)),
                "exhausted": record.exhausted,
            }
        return {
            "mission_id": self.mission_id,
            "instruction": self.instruction,
            "phase": self.phase.value,
            "stops": [record.as_dict() for record in self.stops],
            "current_junction": junction,
            "rejected_turn": self.rejected_turn,
        }

    def status_payload(
        self,
        message: str = "",
        approval_required: bool = False,
        approval_owner: str = "",
        candidate: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        junction = None
        if (
            self.active_junction_index is not None
            and 0 <= self.active_junction_index < len(self.junctions)
        ):
            junction = self.junctions[self.active_junction_index].summary(
                math.degrees(self.pose.yaw_rad)
            )
        payload = {
            "ok": True,
            "mission_id": self.mission_id,
            "phase": self.phase.value,
            "instruction": self.instruction,
            "stop_count": len(self.stops),
            "reason": message or self.reason,
            "approval_required": bool(approval_required),
            "approval_owner": approval_owner,
            "junction_summary": junction,
            "completion_reason": self.completion_reason,
        }
        if candidate:
            payload["candidate"] = {
                "control_mode": candidate.get("control_mode"),
                "target_xyz": candidate.get("target_xyz"),
                "turn_delta_deg": candidate.get("turn_delta_deg"),
                "candidate_id": candidate.get("candidate_id"),
                "reason": compact_reason(
                    candidate.get("reason"),
                    self.reason or "等待审批",
                ),
            }
        if self.phase == Phase.BACKTRACK_APPROVAL and self.backtrack_points:
            payload["candidate"] = {
                "control_mode": "backtrack_goal",
                "target_xyz": list(self.backtrack_points[0]),
                "reason": "沿已记录轨迹回退。",
            }
        return payload

    def _status_action(
        self,
        message: str = "",
        approval_required: bool = False,
        approval_owner: str = "",
        candidate: Optional[Dict[str, Any]] = None,
    ) -> MissionAction:
        return MissionAction(
            "status",
            self.status_payload(
                message=message,
                approval_required=approval_required,
                approval_owner=approval_owner,
                candidate=candidate,
            ),
        )

    def _reject_repeated_candidate(
        self, status: Dict[str, Any]
    ) -> List[MissionAction]:
        target = status.get("target_xyz")
        key = self._point_key(target) if target else None
        self.repeat_rejections = (
            self.repeat_rejections + 1
            if key is not None and key == self.last_rejected_key
            else 1
        )
        self.last_rejected_key = key
        self.phase = Phase.OBSERVE
        command = "inspect" if self.repeat_rejections >= 2 else "reselect"
        self.reason = (
            "候选重复，要求环视确认新方向。"
            if command == "inspect"
            else "候选重复，要求VLM重选。"
        )
        return [
            MissionAction("vlm", {"command": command}),
            MissionAction("context"),
            self._status_action(),
        ]

    def _candidate_repeats_route(self, status: Dict[str, Any]) -> bool:
        target = status.get("target_xyz")
        if not isinstance(target, (list, tuple)) or len(target) < 2:
            return False
        point = (float(target[0]), float(target[1]))
        for record in self.stops:
            if math.hypot(point[0] - record.x, point[1] - record.y) <= (
                self.repeat_radius_m
            ):
                return True
        for first, second in zip(self.stops, self.stops[1:]):
            if self._distance_to_segment(
                point, (first.x, first.y), (second.x, second.y)
            ) <= 0.30:
                return True
        return False

    def _handle_junction_decision(
        self, status: Dict[str, Any], reason: str
    ) -> List[MissionAction]:
        is_junction = bool(status.get("junction"))
        is_dead_end = bool(status.get("dead_end"))
        if is_dead_end:
            self.branch_retries = 0
            return self._begin_backtrack(reason)
        if not is_junction:
            self.branch_retries = 0
            self.phase = Phase.OBSERVE
            self.reason = reason
            return [
                MissionAction("vlm", {"command": "reselect"}),
                MissionAction("context"),
                self._status_action(),
            ]

        branch = status.get("branch")
        if branch is None:
            return self._retry_junction("VLM 未给出分叉方向。")
        relative = normalize_angle_deg(float(branch))
        if self.pose is None:
            return [self._status_action("缺少当前位姿，不能处理分叉")]
        world_bearing = normalize_angle_deg(
            math.degrees(self.pose.yaw_rad) + relative
        )
        junction_index = self._current_or_new_junction()
        if junction_index is None:
            return [self._status_action("缺少路口记录")]
        junction = self.junctions[junction_index]
        for existing in junction.branches:
            if (
                existing.outcome == "dead_end"
                and abs(
                    normalize_angle_deg(
                        existing.world_bearing_deg - world_bearing
                    )
                )
                <= 20.0
            ):
                self.active_junction_index = junction_index
                return self._retry_junction("VLM 选择了已确认的死路。")
        branch_record = JunctionBranch(
            world_bearing_deg=world_bearing,
            reason=reason,
        )
        self.pending_branch = (junction_index, branch_record)
        self.branch_retries = 0
        self.active_junction_index = junction_index
        return self._request_vlm_approval(Phase.WAIT_APPROVAL, status)

    def _retry_junction(self, reason: str) -> List[MissionAction]:
        self.branch_retries += 1
        if self.branch_retries >= self.max_branch_retries:
            return self._complete(Phase.ABORTED, reason + " 多次重选后仍无法确定可用出口。")
        self.phase = Phase.JUNCTION_DECISION
        self.reason = reason
        return [MissionAction("vlm", {"command": "decide"}), self._status_action()]

    def _activate_branch(self) -> None:
        if self.pending_branch is None:
            return
        junction_index, branch = self.pending_branch
        self.junctions[junction_index].branches.append(branch)
        self.active_branches.append(self.pending_branch)
        self.pending_branch = None

    def _begin_backtrack(self, reason: str) -> List[MissionAction]:
        current = self._junction_at_pose()
        if current is not None:
            self.junctions[current].exhausted = True
        destination = None
        while self.active_branches:
            index, branch = self.active_branches.pop()
            branch.outcome = "dead_end"
            branch.reason = reason
            if not self.junctions[index].exhausted:
                destination = index
                break

        if destination is None:
            self.active_junction_index = None
            destination_index = 0
        else:
            self.active_junction_index = destination
            destination_index = self.junctions[destination].stop_index

        destination_stop = self.stops[destination_index]
        points = []
        previous = (self.pose.x, self.pose.y)
        for record in reversed(self.stops[destination_index:]):
            if math.hypot(record.x - destination_stop.x, record.y - destination_stop.y) <= self.arrival_radius_m:
                if math.hypot(previous[0] - destination_stop.x, previous[1] - destination_stop.y) > self.arrival_radius_m:
                    points.append(destination_stop.xyz)
                break
            if math.hypot(record.x - previous[0], record.y - previous[1]) <= self.arrival_radius_m:
                continue
            points.append(record.xyz)
            previous = (record.x, record.y)
        self.backtrack_points = points
        self.backtrack_destination_index = destination_index
        if not points:
            return self._finish_backtrack()

        self.phase = Phase.BACKTRACK_APPROVAL
        self.reason = "确认死路，准备沿记录轨迹回退到最近路口。"
        return [
            MissionAction("context"),
            self._status_action(
                approval_required=True,
                approval_owner="mission",
            ),
        ]

    def _junction_at_pose(self) -> Optional[int]:
        if self.pose is None:
            return None
        for index, junction in enumerate(self.junctions):
            record = self.stops[junction.stop_index]
            if math.hypot(
                record.x - self.pose.x,
                record.y - self.pose.y,
            ) <= self.arrival_radius_m:
                return index
        return None

    def _current_or_new_junction(self) -> Optional[int]:
        index = self._junction_at_pose()
        if index is not None:
            return index
        self.junctions.append(
            JunctionRecord(stop_index=max(0, len(self.stops) - 1))
        )
        return len(self.junctions) - 1

    def _commit_stop(self) -> List[MissionAction]:
        if self.pending_stop is None or self.pose is None:
            return []
        pending = self.pending_stop
        theta = 0.0
        if self.initial_pose is not None:
            theta = normalize_angle_deg(
                math.degrees(
                    self.pose.yaw_rad - self.initial_pose.yaw_rad
                )
            )
        self.stops.append(
            StopRecord(
                self.pose.x,
                self.pose.y,
                self.pose.z,
                theta,
                compact_reason(pending.reason),
            )
        )
        self.pending_stop = None
        self.current_goal = None
        self.current_goal_source = ""
        self.goal_id = ""
        self.motion_deadline = None
        self.rejected_turn = None
        actions: List[MissionAction] = []

        if pending.after == "abort":
            return self._complete(Phase.ABORTED, self.completion_reason)

        if pending.after == "backtrack_next":
            if self.backtrack_points:
                self.phase = Phase.BACKTRACK_APPROVAL
                self.reason = "继续沿记录轨迹回退。"
                actions.append(
                    self._status_action(
                        approval_required=True,
                        approval_owner="mission",
                    )
                )
            else:
                actions.extend(self._finish_backtrack())
            return actions

        if pending.after == "backtrack_retry":
            return self._complete(Phase.ABORTED, pending.reason)

        if pending.after == "junction_decision":
            self.phase = Phase.JUNCTION_DECISION
            self.reason = "环视完成，等待VLM判断路口或死路。"
            actions.extend(
                [
                    MissionAction("context"),
                    MissionAction("vlm", {"command": "decide"}),
                    self._status_action(),
                ]
            )
            return actions

        self.phase = Phase.OBSERVE
        self.reason = "停靠点已记录，开始下一次环境观察。"
        actions.extend(
            [
                MissionAction("context"),
                MissionAction("vlm", {"command": "reselect"}),
                self._status_action(),
            ]
        )
        return actions

    def _finish_backtrack(self) -> List[MissionAction]:
        destination = self.stops[self.backtrack_destination_index]
        if math.hypot(self.pose.x - destination.x, self.pose.y - destination.y) > self.arrival_radius_m:
            return self._complete(Phase.ABORTED, "回退结束时尚未到达记录位置。")
        if self.active_junction_index is None:
            return self._complete(
                Phase.EXPLORATION_EXHAUSTED, "已回到起点，当前记录里没有可继续探索的路口。"
            )
        self.phase = Phase.INSPECT_APPROVAL
        self.reason = "已回到分叉路口，重新环视选择其他分支。"
        self.backtrack_points = []
        return [
            MissionAction("vlm", {"command": "inspect"}),
            MissionAction("context"),
            self._status_action(),
        ]

    def _complete(self, phase: Phase, reason: str) -> List[MissionAction]:
        self.phase = phase
        self.reason = self.completion_reason = reason
        self.pending_branch = None
        self.backtrack_points = []
        self.current_goal = None
        self.goal_id = ""
        self.motion_deadline = None
        self.pending_stop = None
        return [
            MissionAction("context"),
            self._status_action(),
        ]

    @staticmethod
    def _point_key(point: Iterable[float]) -> Tuple[int, int]:
        values = list(point)
        return (
            int(round(float(values[0]) / 0.25)),
            int(round(float(values[1]) / 0.25)),
        )

    @staticmethod
    def _distance_to_segment(
        point: Tuple[float, float],
        first: Tuple[float, float],
        second: Tuple[float, float],
    ) -> float:
        dx = second[0] - first[0]
        dy = second[1] - first[1]
        length_sq = dx * dx + dy * dy
        if length_sq <= 1e-9:
            return math.hypot(point[0] - first[0], point[1] - first[1])
        t = (
            (point[0] - first[0]) * dx
            + (point[1] - first[1]) * dy
        ) / length_sq
        t = max(0.0, min(1.0, t))
        nearest = (first[0] + t * dx, first[1] + t * dy)
        return math.hypot(point[0] - nearest[0], point[1] - nearest[1])
