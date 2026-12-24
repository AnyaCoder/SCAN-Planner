"""Exercise the Foxy bridge without starting nodes or opening sockets."""

import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

if find_spec("rclpy") is None:
    raise unittest.SkipTest("Requires a sourced ROS 2 installation")

from tools import scan_wifi_bridge as bridge


class ServerReconnectTests(unittest.TestCase):
    def test_stale_subscription_does_not_stop_server(self):
        executor = Mock()
        executor.spin.side_effect = [bridge.InvalidHandle("released"), None]
        with patch.object(bridge.rclpy, "ok", return_value=True):
            bridge.spin_server(executor, Mock())
        self.assertEqual(executor.spin.call_count, 2)

    def test_unrelated_executor_errors_propagate(self):
        executor = Mock()
        executor.spin.side_effect = RuntimeError("unrelated")
        with patch.object(bridge.rclpy, "ok", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "unrelated"):
                bridge.spin_server(executor, Mock())


class FootprintTests(unittest.TestCase):
    def test_pending_and_snapshot_keep_both_cylinders(self):
        spec = next(s for s in bridge.UPLINK if s.name == "/self_inflation")
        server = Mock(store=bridge.FrameStore([spec.name]), last_emit={})
        session = bridge.ClientSession(None, None, {spec.name})
        server.store.add_client(session)
        for marker_id in (0, 1, 0):
            marker = bridge.Marker(id=marker_id)
            bridge.ServerNode.on_uplink(server, spec, bridge.serialize_message(marker))
        snapshot = server.store.snapshot(session)
        self.assertNotIn(spec.name, server.last_emit)
        self.assertEqual([f.marker_id for f in snapshot], [1, 0])
        self.assertEqual([session.pop(0), session.pop(0)], snapshot)
        self.assertIsNone(session.pop(0))
        other = bridge.ClientSession(None, None, {"/tf"})
        self.assertEqual(server.store.snapshot(other), [])

    def test_throttled_topic_still_limits_updates(self):
        spec = next(s for s in bridge.UPLINK if s.name == "/goal_point")
        server = Mock(last_emit={})
        with patch.object(bridge.time, "monotonic", side_effect=[1.0, 1.1, 1.3]):
            for payload in (b"first", b"skipped", b"last"):
                bridge.ServerNode.on_uplink(server, spec, payload)
        self.assertEqual(server.store.push.call_count, 2)
        self.assertEqual(server.last_emit, {spec.name: 1.3})

    def test_regular_topics_still_coalesce(self):
        session = bridge.ClientSession(None, None)
        session.offer(bridge.EncodedFrame("/tf", b"old", False))
        session.offer(bridge.EncodedFrame("/tf", b"new", False))
        self.assertEqual(session.pop(0).wire, b"new")
        self.assertIsNone(session.pop(0))
