"""V2: read the active task's traversals, sharing endpoints across tasks."""
import logging
from collections import defaultdict

from .topo_v1 import DirectionMemory, task

log = logging.getLogger(__name__)


class TaskMemory(DirectionMemory):
    budget = 6

    def reset(self):
        super().reset()
        self.items = []
        self.last_task = None
        self.index = defaultdict(list)
        self.places = []
        self.serial = 0

    def active(self, agent):
        todo = agent.todo_list if agent.use_todo_list else None
        if isinstance(todo, str):
            return task(todo) or self.last_task
        if not todo:
            return self.last_task
        # LA mutates items in place. Keep references so insertion, rewriting
        # and duplicate descriptions cannot renumber an existing task.
        item = next((t for t in todo if t.get("status") != "completed"), None)
        if item is None:
            return self.last_task
        for i, known in enumerate(self.items):
            if known is item:
                return i
        self.items.append(item)
        return len(self.items) - 1

    def stamp(self, agent, visit):
        # Called AFTER the decision updates TODO. The incoming traversal
        # retains its old owner, while the outgoing one uses the new task.
        self.last_task = self.active(agent)
        visit["_task"] = self.last_task
        visit["_serial"] = self.serial
        self.serial += 1

    def arrive(self, visits):
        # Rebuild from the controller's short, mutable waypoint list. A pop
        # invalidates the tail; never connect across a removed departure.
        self.nodes.clear()
        self.edges.clear()
        self.index.clear()
        self.places.clear()
        for i, v in enumerate(visits):
            ref = v.get("original_waypoint_id")
            revisit = v.get("is_revisit")
            p = self.places[ref] if revisit and isinstance(ref, int) and 0 <= ref < i else i
            self.places.append(p)
            self.nodes.setdefault(p, []).append(i)
            if not i:
                continue
            prev = visits[i-1]
            if "_task" not in prev:
                continue
            owner = prev["_task"]
            self.index[owner].append(i-1)
            serial = v.get("_serial", self.serial)
            # A backtrack-only record is a target, not a new departure.
            if (not revisit and serial == prev["_serial"] + 1
                    and not (prev.get("is_revisit") and not prev.get("direction_decision"))):
                self.edges[i-1] = (self.places[i-1], p)

    def _select(self, ids, visits, focus):
        # Follow recorded arrivals back through the current place. A rewind
        # restores its original approach without adding a fictitious edge.
        incoming = {}
        departures = defaultdict(list)
        for i in ids:
            if i in self.edges:
                src, dst = self.edges[i]
                departures[src].append(i)
                if i < focus:
                    incoming[dst] = i
        path = []
        p = self.places[focus]
        while p in incoming and len(path) < 3:
            i = incoming[p]
            path.append(i)
            p = self.edges[i][0]

        forks = {p for p, rows in departures.items()
                 if len({self.edges[i][1] for i in rows}) > 1}
        # A returned-to place can be a decision point even before the
        # next branch is taken. Prefer a previously tried direction there.
        anchors = [rows[0] for p, rows in departures.items()
                   if p in forks or p == self.places[focus]]
        recent = [i for i in reversed(ids) if i in self.edges]
        order = [ids[0]] + path + anchors[::-1] + recent
        show = {}
        for i in order:
            if len(show) >= self.budget:
                break
            v = visits[i]
            key = "dir_image" if i in self.edges and v.get("dir_image") is not None else "init_image"
            if v.get(key) is not None:
                show[i] = key
        return show

    def prompt_context(self, agent, visits):
        """Show current list indices to LA, never private task identity IDs."""
        todo = agent.todo_list if agent.use_todo_list else None
        focus = "No structured TODO. Follow the original instruction."
        if isinstance(todo, list) and todo:
            focus = next((f"TODO [{i}] {t.get('content', '')}"
                          for i, t in enumerate(todo) if t.get("status") != "completed"),
                         "All tasks marked complete. Last task history retained. Verify the endpoint.")
        owner = self.active(agent)
        rows = []
        for i, v in enumerate(visits[:-1]):
            if v.get("_task") == owner:
                continue
            src = f"W{i}(P{self.places[i]})"
            dst = f"W{i+1}(P{self.places[i+1]})"
            if visits[i+1].get("is_revisit"):
                rows.append(f"{src} backtrack target {dst}")
            elif i in self.edges:
                goal = str(v.get("description", ""))[:64]
                rows.append(f"{src}->{dst} {v.get('direction_decision', '')} {goal}")
            else:
                rows.append(f"{src} ... {dst} (unconfirmed)")
        return dict(focus=focus, other_visits="\n".join(rows) or "(none)")

    def history(self, agent, visits):
        owner = self.active(agent)
        ids = self.index.get(owner, [])
        if not ids:
            log.info("TopoV2 task=%s departures=[] views=[]", owner)
            return []
        show = self._select(ids, visits, len(visits) - 1)
        out = []
        active_ids = set(ids)
        for i in ids:
            v, nxt = visits[i:i+2]
            src = f"Waypoint {i} (P{self.places[i]})"
            dst = f"waypoint {i+1} (P{self.places[i+1]})"
            if i-1 not in active_ids:
                out.append({"type": "text", "text": f"Task boundary: {src}."})
            if i in show:
                key = show[i]
                url = "data:image/png;base64," + agent.img_to_base64(v[key])
                out.append({"type": "image_url", "image_url": {"url": url}})
                view = "Departure" if key == "dir_image" else "Arrival"
                out.append({"type": "text", "text": f"{src}: {view} view"})
            if nxt.get("is_revisit"):
                label = f"{src}: backtrack to {dst} (not a direct edge)."
            elif i in self.edges:
                plan = str(v.get("description", ""))[:96]
                label = f"{src} -> {dst}. Planned: {v.get('direction_decision', '')} {plan}"
            elif v.get("is_revisit") and not v.get("direction_decision"):
                label = f"{src}: return target; next observation {dst}."
            else:
                label = f"{src} ... {dst} (missing traversal)."
            out.append({"type": "text", "text": label})
        log.info("TopoV2 task=%s departures=%s views=%s", owner, ids, sorted(show))
        return out
