"""Exercise the Foxy bridge without starting nodes or opening sockets."""

import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

if find_spec("rclpy") is None:
    raise unittest.SkipTest("Requires a sourced ROS 2 installation")

from geometry_msgs.msg import TransformStamped

from tools import scan_wifi_bridge as bridge


def decode_frame(wire):
    header = bridge.HEADER.unpack_from(wire)
    magic, version, flags, type_size, topic_size, payload_size = header
    if magic != bridge.MAGIC or version != bridge.VERSION:
        raise ValueError("invalid frame")
    offset = bridge.HEADER.size
    type_name = wire[offset:offset + type_size].decode("utf-8")
    offset += type_size
    topic = wire[offset:offset + topic_size].decode("utf-8")
    offset += topic_size
    if flags & bridge.FLAG_ZLIB:
        raise ValueError("unexpected compressed test frame")
    return topic, type_name, wire[offset:offset + payload_size]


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
    def test_snapshot_keeps_paired_cylinders(self):
        spec = next(s for s in bridge.UPLINK if s.name == "/self_inflation")
        server = Mock(store=bridge.FrameStore([spec.name]), last_emit={})
        session = bridge.ClientSession(None, None, {spec.name})
        server.store.add_client(session)
        markers = bridge.MarkerArray()
        markers.markers.extend((
            bridge.Marker(id=0),
            bridge.Marker(id=1),
        ))
        bridge.ServerNode.on_uplink(
            server, spec, bridge.serialize_message(markers))
        snapshot = server.store.snapshot(session)
        self.assertNotIn(spec.name, server.last_emit)
        self.assertEqual(len(snapshot), 1)
        self.assertEqual(snapshot[0].topic, spec.name)
        topic, type_name, payload = decode_frame(snapshot[0].wire)
        self.assertEqual(topic, spec.name)
        self.assertEqual(type_name, spec.type_name)
        decoded = bridge.deserialize_message(payload, bridge.MarkerArray)
        self.assertEqual([marker.id for marker in decoded.markers], [0, 1])
        self.assertEqual(session.pop(0), snapshot[0])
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

    def test_static_tf_ignores_repeated_timestamp_only_changes(self):
        spec = next(s for s in bridge.UPLINK if s.name == "/tf_static")
        server = Mock(
            last_emit={},
            _persistent_payloads={},
        )
        first = bridge.TFMessage()
        item = TransformStamped()
        item.header.stamp.sec = 1
        item.header.frame_id = "world"
        item.child_frame_id = "base"
        item.transform.translation.x = 1.0
        item.transform.rotation.w = 1.0
        first.transforms.append(item)
        bridge.ServerNode.on_uplink(
            server, spec, bridge.serialize_message(first))
        item.header.stamp.sec = 2
        bridge.ServerNode.on_uplink(
            server, spec, bridge.serialize_message(first))
        self.assertEqual(server.store.push.call_count, 1)
