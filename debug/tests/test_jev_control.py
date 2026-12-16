"""Offline regressions for request replay, action identity, and frame consistency."""

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

JEV = Path(__file__).resolve().parents[2] / "JevNavigation"
sys.path.insert(0, str(JEV))

from camera import FrameHistory, OverlayFrame
from control import CommandLedger
from memory import PlanDecision, SubtaskMemory
from motion import run_turn
from node import JevNavigation
from planner import MacroCandidateManager, navigation_candidate
from builtin_interfaces.msg import Time


class Controller:
    on_mission_control = JevNavigation.on_mission_control
    apply_control = JevNavigation.apply_control
    execute_candidate = JevNavigation.execute_candidate
    finish_action = JevNavigation.finish_action
    on_navigation_status = JevNavigation.on_navigation_status
    stop_mission = JevNavigation.stop_mission
    fast_cycle = JevNavigation.fast_cycle
    plan_cycle = JevNavigation.plan_cycle

    def __init__(self, dry_run=True):
        self.lock = threading.Lock()
        self.args = SimpleNamespace(dry_run=dry_run, frame_id="world", jev_url="", jev_timeout=1)
        self.memory = SubtaskMemory()
        self.commands = CommandLedger()
        self.control_result = {}
        self.macro_manager = MacroCandidateManager()
        self.active = False
        self.task_epoch = 1
        self.action_in_progress = False
        self.action_goal_id = self.action_id = ""
        self.action_candidate = None
        self.action_manual = False
        self.turn_cancel = threading.Event()
        self.latest_odom = (np.zeros(3), np.eye(3), 0.0)
        self.stop_count = 0
        self.pending_assessment = None
        self.events = []
        self.goals = []
        self.marker_pub = self.navigation_command_pub = SimpleNamespace(publish=lambda msg: None)
        self.goal_pub = SimpleNamespace(publish=self.goals.append)
        self.get_clock = lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=1, nanosec=len(self.goals)))
        )
        self.frame_history = FrameHistory()
        self.candidate = navigation_candidate("HIT", "forward", 2.0, (2.0, 0.0, 0.0), (8, 8))
        self.latest_overlay_frame = OverlayFrame(
            np.zeros((16, 16, 3), dtype=np.uint8),
            SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=2)),
            (self.candidate,), time.monotonic(),
        )
        self.frame_history.add(self.latest_overlay_frame)

    def publish_mission_status(self):
        pass

    def publish_stream_event(self, event, epoch):
        self.events.append(event)

    def publish_status(self, data):
        pass

    def publish_goal_marker(self, candidate, goal_id):
        pass

    def delete_goal_markers(self):
        return []

    def request_slow_plan(self, *args):
        pass

    def is_stationary(self):
        return True

    def send(self, **command):
        self.on_mission_control(SimpleNamespace(data=json.dumps(command)))


def test_actions_in_the_same_second_have_independent_assessments(monkeypatch):
    monkeypatch.setattr("memory.time.strftime", lambda _: "12:00:00")
    memory = SubtaskMemory()
    memory.begin("出门")
    memory.record_action("左转 15 度", "a")
    memory.record_action("左转 15 度", "b")
    memory.assess_action("a", "blocked")
    memory.assess_action("b", "passable")
    assert "仍有障碍" in memory.lines[1]
    assert "推荐前行" in memory.lines[2]
    assert memory.record_action("左转 15 度", "a") == ""
    assert memory.assess_action("b", "passable") == ""


def test_clear_local_preserves_task_plan_and_replay_protection():
    memory = SubtaskMemory()
    memory.begin("出门")
    memory.append("VLM 判断：继续当前子任务")
    memory.record_action("右转 15 度", "a")
    memory.set_short_term("贴左墙")
    memory.append_jev_exchange("观察", "右转")
    memory.clear_local()
    assert memory.task == memory.subtask == "出门"
    assert "VLM 判断" in memory.text
    assert not (memory.actions or memory.short_term or memory.jev_history)
    assert not memory.record_action("右转 15 度", "a")
    assert not memory.assess_action("a", "blocked")
    revision = memory.revision
    memory.clear_local()
    assert memory.revision == revision


def test_vlm_lines_do_not_replace_recent_actions_and_snapshot_is_independent():
    memory = SubtaskMemory()
    memory.record_action("前行 2 米", "a")
    snapshot = memory.snapshot()
    for _ in range(10):
        memory.apply_plan(PlanDecision("continue", "", "", "保持方向"))
    memory.assess_action("a", "passable")
    assert "前行 2 米" in memory.local_text
    assert "VLM" not in memory.local_text
    assert "推荐前行" not in snapshot.text


def test_replayed_manual_request_executes_and_records_once():
    controller = Controller()
    command = dict(command="execute_manual_action", request_id="manual-a", task_epoch=1,
                   frame_stamp_ns=1_000_000_002, action_id="HIT")
    controller.send(**command)
    controller.send(**command)
    assert controller.control_result["accepted"]
    assert len(controller.memory.actions) == controller.stop_count == 1


def test_terminal_receipt_replay_and_old_action_cannot_finish_new_action():
    controller = Controller(dry_run=False)
    controller.execute_candidate(controller.candidate, 1, manual=True, request_id="a")
    receipt = SimpleNamespace(data=json.dumps(dict(
        goal_id=controller.action_goal_id, event="goal_reached",
    )))
    controller.on_navigation_status(receipt)
    controller.on_navigation_status(receipt)
    assert len(controller.goals) == controller.stop_count == len(controller.memory.actions) == 1
    controller.execute_candidate(controller.candidate, 1, manual=True, request_id="b")
    controller.finish_action(1, "a", True, "旧回执")
    assert controller.action_in_progress and controller.action_id == "b"


def test_stop_invalidates_inflight_action_and_is_idempotent():
    controller = Controller(dry_run=False)
    controller.execute_candidate(controller.candidate, 1, manual=True, request_id="a")
    controller.stop_mission("停止")
    epoch = controller.task_epoch
    controller.stop_mission("停止")
    controller.finish_action(1, "a", True, "迟到结果")
    assert controller.task_epoch == epoch
    assert not controller.action_in_progress
    assert not controller.memory.actions


def test_old_epoch_and_expired_frame_cannot_execute():
    controller = Controller()
    controller.send(command="execute_manual_action", request_id="old", task_epoch=0,
                    frame_stamp_ns=1_000_000_002, action_id="HIT")
    assert not controller.control_result["accepted"]
    expired = OverlayFrame(controller.latest_overlay_frame.image,
                           controller.latest_overlay_frame.header,
                           (controller.candidate,), time.monotonic() - 11)
    controller.frame_history.frames.clear()
    controller.frame_history.add(expired)
    controller.send(command="execute_manual_action", request_id="expired", task_epoch=1,
                    frame_stamp_ns=expired.stamp_ns, action_id="HIT")
    assert not controller.control_result["accepted"]
    assert not controller.memory.actions


def test_manual_execution_uses_decision_frame_coordinates():
    controller = Controller(dry_run=False)
    newer = navigation_candidate("HIT", "forward", 3.0, (3.0, 1.0, 0.0), (9, 9))
    controller.frame_history.add(OverlayFrame(
        controller.latest_overlay_frame.image,
        SimpleNamespace(stamp=SimpleNamespace(sec=2, nanosec=0)),
        (newer,), time.monotonic(),
    ))
    controller.send(command="execute_manual_action", request_id="a", task_epoch=1,
                    frame_stamp_ns=1_000_000_002, action_id="HIT")
    assert controller.goals[0].pose.position.x == 2.0
    assert controller.goals[0].pose.position.y == 0.0


def test_clear_memory_discards_inflight_fast_decision(monkeypatch):
    controller = Controller()
    controller.active = True
    controller.memory.record_action("左转 15 度", "prior")
    controller.decision_state = lambda choices: ("state", [], [])

    def decide(*args, **kwargs):
        controller.memory.clear_local()
        return SimpleNamespace(action_id="HIT", request_vlm=False)

    monkeypatch.setattr("node.build_jev_decision", decide)
    controller.fast_cycle(1)
    assert not controller.memory.actions
    assert not controller.action_in_progress


def test_turn_timeout_closes_child_stdin_and_reaps_process():
    success, detail = run_turn(
        [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
        JEV, threading.Event(), 0.01,
    )
    assert not success and "超时" in detail


def test_old_plan_worker_starts_pending_request_for_new_task():
    controller = Controller()
    controller.active = True
    controller.task_epoch = 2
    controller.plan_worker_epoch = 1
    controller.plan_worker = object()
    controller.pending_slow_reason = "任务启动"
    controller.read_metadata = lambda: {}
    requests = []
    controller.request_slow_plan = lambda *args: requests.append(args)
    controller.plan_cycle(1, "旧任务")
    assert requests == [("任务启动", 2)]
    assert controller.pending_slow_reason == ""
