"""Exercise marker throttling and queueing without starting a ROS graph."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from rclpy.serialization import deserialize_message
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray


spec = importlib.util.spec_from_file_location(
    "scan_wifi_bridge", Path(__file__).resolve().parents[2] / "tools/scan_wifi_bridge.py"
)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


def make_server(topic):
    session = bridge.ClientSession(None, "test", {topic.name})
    store = bridge.FrameStore()
    store.add_client(session)
    return SimpleNamespace(store=store, last_emit={}), session


def marker(marker_id, namespace="self_inflation", x=0.0):
    msg = Marker()
    msg.ns = namespace
    msg.id = marker_id
    msg.pose.position.x = x
    return msg


def test_front_and_rear_survive_throttling_queue_and_snapshot():
    topic = next(t for t in bridge.UPLINK if t.name == "/self_inflation")
    server, session = make_server(topic)
    for msg in [marker(0), marker(1), marker(0, x=9.0)]:
        bridge.ServerNode.on_uplink(server, topic, msg)

    frames = [session.pop(0), session.pop(0)]
    received = [deserialize_message(frame[2], Marker) for frame in frames]
    assert {m.id for m in received} == {0, 1}
    assert all(m.pose.position.x == 0.0 for m in received)
    assert session.pop(0) is None
    cached = [deserialize_message(frame[2], Marker) for frame in server.store.snapshot(session)]
    assert {m.id for m in cached} == {0, 1}


def test_queue_replaces_only_the_same_marker_identity():
    topic = bridge.Topic("/markers", "visualization_msgs/msg/Marker", Marker)
    server, session = make_server(topic)
    for msg in [marker(0, x=1.0), marker(1), marker(0, x=2.0), marker(0, "other")]:
        bridge.ServerNode.on_uplink(server, topic, msg)
    frames = [session.pop(0) for _ in range(3)]
    received = [deserialize_message(frame[2], Marker) for frame in frames]
    assert {(m.ns, m.id): m.pose.position.x for m in received} == {
        ("self_inflation", 0): 2.0,
        ("self_inflation", 1): 0.0,
        ("other", 0): 0.0,
    }
    assert session.pop(0) is None


def test_non_marker_topics_still_keep_only_latest_message():
    topic = bridge.Topic("/status", "std_msgs/msg/String", String)
    server, session = make_server(topic)
    for text in ["old", "new"]:
        bridge.ServerNode.on_uplink(server, topic, String(data=text))
    assert deserialize_message(session.pop(0)[2], String).data == "new"
    assert session.pop(0) is None
    assert len(server.store.snapshot(session)) == 1


def test_centerline_marker_array_keeps_frame_and_shifts_each_timestamp():
    topic = next(t for t in bridge.UPLINK if t.name == "/planning/centerline_branches")
    server, session = make_server(topic)
    clear = Marker(action=Marker.DELETEALL)
    line = marker(0, "local_centerline")
    line.header.stamp.sec = 100
    bundle = MarkerArray(markers=[clear, line])
    bridge.ServerNode.on_uplink(server, topic, bundle)
    received = deserialize_message(session.pop(0)[2], MarkerArray)
    bridge.shift_message_time(received, 2.0)
    assert len(received.markers) == 2
    assert received.markers[0].action == Marker.DELETEALL
    assert received.markers[1].header.stamp.sec == 102
