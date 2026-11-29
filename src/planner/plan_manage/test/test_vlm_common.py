from pathlib import Path
import sys


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from vlm_common import StreamValueParser, parse_decision_values  # noqa: E402


def test_parse_decision_accepts_normalized_point():
    values = parse_decision_values("point: 0.31 0.72")
    assert values["map_x"] == 0.31
    assert values["map_y"] == 0.72


def test_stream_parser_waits_for_complete_topdown_token():
    parser = StreamValueParser()
    assert parser.feed("top") == {}
    values = parser.feed("down", final=True)
    assert values["navigation_view"] == "topdown"
    assert parse_decision_values("topdown") == values
    assert parse_decision_values("topdown\nreason: 看不到地面。") == values


def test_parse_decision_accepts_signed_in_place_turn():
    values = parse_decision_values("turn: -72 deg")
    assert values["turn_deg"] == -72.0


def test_parse_decision_accepts_positive_in_place_turn():
    values = parse_decision_values("turn: +45")
    assert values["turn_deg"] == 45.0


def test_parse_decision_finds_turn_after_short_prefix():
    values = parse_decision_values("Use the right passage. turn: -70 deg")
    assert values["turn_deg"] == -70.0


def test_stream_parser_waits_for_complete_turn_angle():
    parser = StreamValueParser()
    assert parser.feed("turn: -") == {}
    values = parser.feed("72", final=True)
    assert values["turn_deg"] == -72.0


def test_parse_decision_rejects_missing_point():
    try:
        parse_decision_values("I cannot decide")
    except RuntimeError as exc:
        assert "inspection" in str(exc)
    else:
        raise AssertionError("a response without a point must be rejected")


def test_point_stream_is_visible_before_reason_finishes():
    parser = StreamValueParser()
    assert "map_x" not in parser.feed("point: 0.42")
    partial = parser.feed(" 0.66\nreason: 直行")
    assert partial["map_x"] == 0.42
    assert partial["map_y"] == 0.66
    values = parser.feed("进入通道。", final=True)
    assert values["reason"] == "直行进入通道。"


def test_parse_decision_accepts_360_inspection():
    values = parse_decision_values(
        "inspect: 360\nreason: 疑似分叉，需要环视。"
    )
    assert values["inspect"] == 360
    assert values["reason"] == "疑似分叉，需要环视。"


def test_parse_decision_accepts_target_candidate():
    values = parse_decision_values(
        "target: 1\nreason: 已看到办公室大门。"
    )
    assert values["target_found"] == 1
    assert values["reason"] == "已看到办公室大门。"


def test_parse_decision_accepts_junction_branch():
    values = parse_decision_values(
        "junction: 1\ndead_end: 0\nbranch: -90\n"
        "reason: 右侧有通道。"
    )
    assert values["junction"] == 1
    assert values["dead_end"] == 0
    assert values["branch"] == -90.0


def test_parse_decision_accepts_dead_end():
    values = parse_decision_values(
        "junction: 0\ndead_end: 1\nreason: 一圈只有原路。"
    )
    assert values["dead_end"] == 1
    assert parse_decision_values("blocked: 1\nreason: 没有可见通道。")["blocked"] == 1
