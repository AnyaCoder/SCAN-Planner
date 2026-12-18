"""Exercise marker and multi-client queues without starting a ROS graph."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from rclpy.serialization import deserialize_message
from std_msgs.msg import String
from visualization_msgs.msg import Marker


spec = importlib.util.spec_from_file_location(
    "scan_wifi_bridge", Path(__file__).resolve().parents[2] / "tools/scan_wifi_bridge.py"
)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


def make_server(topic):
    session = bridge.ClientSession(None, "test", {topic.name})
    store = bridge.FrameStore({topic.name})
    store.add_client(session)
    return SimpleNamespace(store=store, last_emit={}), session


def decode_frame(frame, message_cls):
    _, _, _, type_size, topic_size, payload_size = bridge.HEADER.unpack_from(
        frame.wire
    )
    offset = bridge.HEADER.size + type_size + topic_size
    return deserialize_message(
        frame.wire[offset : offset + payload_size],
        message_cls,
    )


def marker(marker_id, namespace="self_inflation", x=0.0):
    msg = Marker()
    msg.ns = namespace
    msg.id = marker_id
    msg.pose.position.x = x
    return msg


def test_marker_topics_keep_only_the_latest_message():
    topic = bridge.Topic("/markers", "visualization_msgs/msg/Marker", Marker)
    server, session = make_server(topic)
    for msg in [marker(0, x=1.0), marker(1), marker(0, x=2.0), marker(0, "other")]:
        bridge.ServerNode.on_uplink(server, topic, msg)
    frame = session.pop(0)
    received = decode_frame(frame, Marker)
    assert (received.ns, received.id, received.pose.position.x) == (
        "other",
        0,
        0.0,
    )
    assert session.pop(0) is None
    assert len(server.store.snapshot(session)) == 1


def test_non_marker_topics_still_keep_only_latest_message():
    topic = bridge.Topic("/status", "std_msgs/msg/String", String)
    server, session = make_server(topic)
    for text in ["old", "new"]:
        bridge.ServerNode.on_uplink(server, topic, String(data=text))
    assert decode_frame(session.pop(0), String).data == "new"
    assert session.pop(0) is None
    assert len(server.store.snapshot(session)) == 1


def test_slow_client_and_disconnect_do_not_interrupt_other_clients():
    known_topics = {"/LIO/clouds_lidar", "/tf"}
    store = bridge.FrameStore(known_topics)
    fast = bridge.ClientSession(None, "fast", {"/LIO/clouds_lidar"})
    slow = bridge.ClientSession(None, "slow", {"/LIO/clouds_lidar"})
    pose_only = bridge.ClientSession(None, "pose", {"/tf"})
    for session in (fast, slow, pose_only):
        store.add_client(session)

    def frame(value):
        return bridge.EncodedFrame(
            "/LIO/clouds_lidar",
            bridge.encode_frame(
                "/LIO/clouds_lidar",
                "sensor_msgs/msg/PointCloud2",
                value,
            ),
            True,
        )

    for value in (b"first", b"second"):
        store.push(frame(value))
        assert fast.pop(0).wire.endswith(value)
    assert slow.pop(0).wire.endswith(b"second")
    assert slow.pop(0) is None
    assert pose_only.pop(0) is None

    store.remove_client(fast)
    fast.close()
    store.push(frame(b"after_disconnect"))
    assert fast.pop(0) is None
    assert slow.pop(0).wire.endswith(b"after_disconnect")
    assert store.wants("/LIO/clouds_lidar")


def test_topic_profiles_and_heavy_topics():
    assert bridge.parse_topic_filter("") is None
    assert bridge.parse_topic_filter("rviz") == set(bridge.SCAN_RVIZ_TOPICS)
    assert bridge.parse_topic_filter("relocalization") == set(
        bridge.RELOCALIZATION_TOPICS
    )
    assert bridge.is_heavy_topic("/LIO/clouds_lidar")
    assert not bridge.is_heavy_topic("/tf")
