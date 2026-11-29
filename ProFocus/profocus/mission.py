"""Proactive perception and search, with explicit I/O at each yield."""

from math import atan2, cos, pi, sin

from .protocol import Action, Ask, BatchAsk, Candidates, Observe, Reachable, View
from .search import Pose, SearchTree
from .vision import normalized_box, signed_degrees


def capture_panorama(observation):
    origin = observation.pose
    frames = []
    for index in range(1, 9):
        yaw = origin.yaw + index * pi / 4
        target = Pose(origin.x, origin.y, origin.z, atan2(sin(yaw), cos(yaw)))
        detail = "采集全景 · 连续八次左转 45°" if index == 1 else f"采集全景 · 第 {index}/8 次左转 45°"
        yield Action("turn", detail, target, approval_required=index == 1)
        frames.append((yield Observe()))
    return [frames[-1], *frames[:-1]]


def observe_stop(task, frames, trajectory, candidates):
    stop_yaw = frames[0].pose.yaw
    views = {f"V{index}": frame for index, frame in enumerate(frames, start=1)}
    inputs = tuple(
        Ask(
            f"检测全景 {view_id}",
            'Describe the view and detect visible objects. '
            'If you see a mirror, label its physical surface and box. Describe reflected '
            'doors, corridors or floor as reflections in the caption. Distinguish mirrors '
            'from transparent glass and report uncertainty where the view is ambiguous. '
            'Return {"caption":"...","objects":[{"label":"...","box":[x0,y0,x1,y1]}]}. '
            'Boxes use a 0–1000 grid with the origin at top left. '
            'Reply in Chinese.',
            {"view": view_id}, (frame.image,), frame)
        for view_id, frame in views.items())
    results = yield BatchAsk("建立全景语义地图", inputs)
    semantic_map = {
        view_id: {"heading_deg": signed_degrees(frame.pose.yaw - stop_yaw),
                  "caption": result["caption"],
                  "objects": frame.semantic_map(result["objects"], stop_yaw)}
        for (view_id, frame), result in zip(views.items(), results)
    }

    context = {"task": task, "trajectory": trajectory, "semantic_map": semantic_map,
               "candidates": candidates, "queries": []}
    answered = set()
    while True:
        focus = yield Ask(
            "判断是否需要补看",
            'Request a crop for an unanswered detail that is visible from here and could change '
            'a waypoint score, including evidence that an opening is a reflection. '
            'Return {"kind":"crop","id":"Vn","box":[x0,y0,x1,y1],"question":"..."} using '
            'the selected view’s 0–1000 grid. Bearings are relative to the stop heading, left positive. '
            'Return {"kind":"enough"} to score the waypoints with the current evidence, '
            'including when finding the destination requires moving to a new viewpoint. '
            'Reply in Chinese.',
            context)
        if focus["kind"] == "enough":
            return context
        frame = views[focus["id"]]
        box = normalized_box(focus["box"])
        query = (focus["id"], box, " ".join(focus["question"].split()))
        if query in answered:
            return context
        answer = yield Ask(
            focus["question"],
            'Answer the specific question from this crop. Return {"evidence":"..."} in Chinese.',
            {"question": focus["question"]}, (frame.crop(box),))
        answered.add(query)
        context["queries"].append({"query": focus, "bearing_deg": frame.box_bearing(box, stop_yaw),
                                   "evidence": answer["evidence"]})


def run_mission(task):
    observation = yield Observe()
    tree = SearchTree(observation.pose)
    current = tree.root
    travelled = [(current.id, observation.pose)]
    rejected = {}
    while True:
        frames = yield from capture_panorama(observation)
        observation = frames[0]
        current.observed_pose = observation.pose
        proposals = yield Candidates(task, frames)
        blocked = rejected.get(current.id, [])
        targets = []
        for pose in proposals:
            if pose.distance(observation.pose) < tree.merge_radius:
                continue
            known = tree.match(pose)
            target = known.pose if known is not None else pose
            if known is not current and not any(
                    target.distance(old) < tree.merge_radius for old in (*blocked, *targets)):
                targets.append(target)
        exits = (yield Reachable(targets)) if targets else []
        if not any(node is None or not node.visits
                   for node in (tree.match(pose) for pose, _ in exits)):
            excluded = [node.pose for node in tree.nodes.values()] + blocked
            excluded.extend(node.observed_pose for node in tree.nodes.values()
                            if node.observed_pose is not None)
            exits.extend((yield Reachable(excluded, frontier=True)))
        new = tree.discover(current, exits)
        candidates = new + [tree.nodes[key] for key in tree.graph[current.id]
                            if key in tree.nodes and not tree.nodes[key].visits]
        yield View(observation, candidates)
        trajectory = []
        for key, pose in travelled:
            record = tree.nodes[key].context
            trajectory.append({
                "id": key, "world_xy_m": [round(pose.x, 2), round(pose.y, 2)],
                "captions": [view["caption"] for view in record.get("semantic_map", {}).values()],
                "observations": [query["evidence"] for query in record.get("queries", [])],
            })
        geometry = [observation.candidate_context(node) for node in candidates]
        context = yield from observe_stop(task, frames, trajectory, geometry)
        current.context = {key: context[key] for key in ("semantic_map", "candidates", "queries")}
        del frames
        if candidates:
            result = yield Ask(
                "按视觉证据评估出口",
                'Score each candidate once from 0 to 1 for progress on the task. '
                'Estimate how well each waypoint aligns with the instruction given the trajectory '
                'and observations collected here. Score a waypoint for its potential to reveal '
                'new evidence when the destination is unseen. Keep uncertainty explicit. '
                'Use the accumulated observations to assess each candidate at its bearing. '
                'Set mirror_route to true when the route heads into the physical mirror surface '
                'or follows an opening that exists only in the reflection. Use false for a real '
                'passage alongside the mirror. Explain the visual evidence. '
                'Bearings are relative to the stop heading, positive to the left. '
                'Return one score and mirror_route classification per candidate, with evidence in Chinese.',
                context,
                response_schema={
                    "type": "object",
                    "properties": {"scores": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"id": {"enum": [node.id for node in candidates]},
                                           "score": {"type": "number", "minimum": 0, "maximum": 1},
                                           "mirror_route": {"type": "boolean"},
                                           "evidence": {"type": "string"}},
                            "required": ["id", "score", "mirror_route", "evidence"],
                            "additionalProperties": False,
                        },
                    }},
                    "required": ["scores"],
                    "additionalProperties": False,
                })
            scores = {item["id"]: item for item in result["scores"]}
            if len(result["scores"]) != len(candidates) or scores.keys() != {node.id for node in candidates}:
                raise ValueError("出口评分没有覆盖全部编号")
            new_ids = {node.id for node in new}
            for node in candidates:
                score = scores[node.id]
                if score["mirror_route"]:
                    del tree.graph[current.id][node.id]
                    rejected.setdefault(current.id, []).append(node.pose)
                if node.id in new_ids:
                    node.quality = 0.0 if score["mirror_route"] else float(score["score"])
                node.evidence = score["evidence"]
        tree.expand(current, new)
        shortlist = tree.shortlist(current)
        memory = {}
        candidates = []
        for leaf, score, route in shortlist:
            path = tree.path(leaf)
            for node in path[:-1]:
                if node is not current:
                    memory[node.id] = node.context
            candidates.append({
                "id": leaf.id, "rank_score": round(score, 3), "semantic_score": leaf.quality,
                "evidence": leaf.evidence, "path": [node.id for node in path],
                "route": [node.id for node in route],
                "first_leg": observation.candidate_context(route[0]),
            })
        route_context = {"current": dict(context, id=current.id),
                         "shortlist": candidates, "memory": memory}
        choices = ["arrived", *[leaf.id for leaf, _, _ in shortlist]] if shortlist else ["arrived", "exhausted"]
        decision = yield Ask(
            "选择路线或确认终点",
            'Choose the shortlisted waypoint that advances the task or reveals a new area. '
            'Choose real passages and treat reflections as observations of the mirror surface. '
            'Use arrived when the current stop shows the full task is complete, '
            'including being on the far side of a door when asked to go through it. '
            'Use exhausted when the task is incomplete and the shortlist is empty. '
            'Memory headings are relative to their respective stops. '
            'Explain your choice in Chinese.',
            route_context,
            response_schema={
                "type": "object",
                "properties": {"id": {"enum": choices}, "evidence": {"type": "string"}},
                "required": ["id", "evidence"],
                "additionalProperties": False,
            })
        chosen, evidence = decision["id"], decision["evidence"]
        if chosen == "arrived":
            yield Action("confirm", f"确认终点 · {evidence}")
            return "TARGET_FOUND", evidence
        if chosen == "exhausted" and not shortlist:
            return "EXPLORATION_EXHAUSTED", evidence
        route = next((route for node, _, route in shortlist if node.id == chosen), None)
        if route is None:
            raise ValueError(f"决策未选中候选编号 {chosen}")
        for leg in route:
            kind = "backtrack" if leg.visits else "move"
            detail = (f"前往 {leg.id} 继续观察" if kind == "move"
                      else f"经由已访问路点 {leg.id} · 目标 {chosen}")
            yield View(observation, [leg])
            pose = yield Action(kind, detail, leg.pose)
            if pose is None:
                del tree.graph[current.id][leg.id]
                rejected.setdefault(current.id, []).append(leg.pose)
                observation = yield Observe()
                break
            previous = current
            current = leg
            travelled.append((leg.id, pose))
            observation = yield Observe()
            current.observed_pose = observation.pose
            if previous.id not in tree.graph[current.id]:
                reverse = yield Reachable([previous.pose])
                if reverse:
                    tree.connect(current, previous, reverse[0][1])
            if not leg.visits:
                break
