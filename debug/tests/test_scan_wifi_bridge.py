"""Exercise marker and multi-client queues without starting a ROS graph."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from rclpy.serialization import deserialize_message, serialize_message
from std_msgs.msg import String
from visualization_msgs.msg import Marker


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


def test_slow_client_and_disconnect_do_not_interrupt_other_clients():
    store = bridge.FrameStore()
    fast = bridge.ClientSession(None, "fast", {"/LIO/clouds_lidar"})
    slow = bridge.ClientSession(None, "slow", {"/LIO/clouds_lidar"})
    pose_only = bridge.ClientSession(None, "pose", {"/tf"})
    for session in (fast, slow, pose_only):
        store.add_client(session)

    def frame(value):
        return ("/LIO/clouds_lidar", "sensor_msgs/msg/PointCloud2", value, False)

    for value in (b"first", b"second"):
        store.push(frame(value))
        assert fast.pop(0)[2] == value
    slow_frame = slow.pop(0)
    assert slow_frame[2] == b"second"
    store.push(frame(b"third"))
    fast_frame = fast.pop(0)
    slow_frame = slow.pop(0)
    assert fast_frame[4] is slow_frame[4]
    assert slow.pop(0) is None
    assert pose_only.pop(0) is None

    store.remove_client(fast)
    fast.close()
    store.push(frame(b"after_disconnect"))
    assert fast.pop(0) is None
    assert slow.pop(0)[2] == b"after_disconnect"
    assert store.wants("/LIO/clouds_lidar")


def test_requested_topics_only_include_connected_clients():
    store = bridge.FrameStore()
    assert store.requested_topics() == set()

    pose = bridge.ClientSession(None, "pose", {"/tf"})
    cloud = bridge.ClientSession(None, "cloud", {"/LIO/clouds_lidar"})
    all_topics = bridge.ClientSession(None, "all", None)
    store.add_client(pose)
    store.add_client(cloud)
    assert store.requested_topics() == {"/tf", "/LIO/clouds_lidar"}

    store.add_client(all_topics)
    assert store.requested_topics() is None
    store.remove_client(all_topics)
    assert store.requested_topics() == {"/tf", "/LIO/clouds_lidar"}

    store.remove_client(pose)
    store.remove_client(cloud)
    assert store.requested_topics() == set()


def test_raw_serialized_messages_are_forwarded_without_reserialization():
    topic = bridge.Topic("/status", "std_msgs/msg/String", String)
    server, session = make_server(topic)
    raw = serialize_message(String(data="raw"))
    bridge.ServerNode.on_uplink(server, topic, raw)
    frame = session.pop(0)
    assert frame[2] is raw
    assert deserialize_message(frame[2], String).data == "raw"
