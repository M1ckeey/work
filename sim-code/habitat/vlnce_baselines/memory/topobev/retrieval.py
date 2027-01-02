"""Screen-space levels of detail and task-conditioned evidence selection."""
from math import hypot


def select(graph, events, trail, owner, visuals):
    nodes = [dict(graph[i]) for i in range(len(graph))]
    current = len(nodes)-1
    here = nodes[-1]["pose"]
    branches = {}
    for event in events[:-1]:
        src = nodes[event["node"]]["place"]
        dst = nodes[event["end"]]["place"]
        if src != dst:
            branches.setdefault(src, set()).add(dst)
    forks = {p for p, dest in branches.items() if len(dest) > 1}
    active = [e["node"] for e in events[:-1] if e["task"] == owner]
    start = active[0] if active else current
    for i, node in enumerate(nodes):
        x, y, _ = node["pose"]
        node["active"] = events[i]["task"] == owner or i == current
        node["junction"] = node["place"] in forks or bool(node.get("aliases"))
        detailed = node["active"] or hypot(x-here[0], y-here[1]) <= 2.0
        anchor = node["junction"] or i == 0 or events[i]["task"] != events[i-1]["task"]
        node["lod"] = 0 if detailed else 1 if anchor else 2

    cards = []
    seen = set()

    def add(i, role):
        if i is None:
            return
        view = visuals[i]
        key = "direction" if view.get("direction") is not None else "arrival"
        if view.get(key) is None or nodes[i]["place"] in seen:
            return
        seen.add(nodes[i]["place"])
        cards.append(dict(node=i, key=key, role=role, file=f"v{i}_{nodes[i]['step']}_{key}.png"))

    previous = next((i for i in reversed(range(current))
                     if visuals[i].get("direction") is not None), None)
    add(previous, "LAST MOVE")
    if start != current:
        add(start, "TASK START")
    add(next((i for i in reversed(range(current)) if nodes[i]["junction"]
              and nodes[i]["place"] not in seen), None), "JUNCTION")
    return dict(nodes=nodes, edges=[dict(e) for e in events[:-1]], trail=list(trail),
                owner=owner, start=start, cards=cards)
