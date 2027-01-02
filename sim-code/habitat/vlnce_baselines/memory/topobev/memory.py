"""Per-episode observations. Snapshot data are independent of Habitat."""
import json
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

from ..topo_v2 import TaskMemory
from .renderer import render
from .retrieval import select


def pose_of(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    xyz = np.asarray(value).reshape(-1)[:3]
    if len(xyz) != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite map x, y (metres), heading (degrees)")
    return tuple(map(float, xyz))


class TopoBEV(TaskMemory):
    """Reuse V2 task identities. Only actual observations become spatial nodes."""

    def __init__(self, recent_frames=0):
        if recent_frames < 0:
            raise ValueError("recent_frames must be nonnegative")
        self.recent_frames = recent_frames
        super().__init__()

    def record(self, step, rgb):
        # Runtime already applies the Continuous sampling interval.
        if not self.recent_frames:
            return
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8:
            rgb = (rgb * 255).astype(np.uint8)
        self.recent.append((step, Image.fromarray(rgb.copy())))

    def reset(self):
        super().reset()
        # Allow one extra sample for the current pre-panorama observation.
        self.recent = deque(maxlen=self.recent_frames + 1)
        self.graph = {}
        self.visuals = {}
        self.events = []
        self.trail = []
        self.snapshot = None
        self.folder = None

    def observe_pose(self, pose):
        xy = pose_of(pose)[:2]
        if not self.trail or self.trail[-1] != xy:
            self.trail.append(xy)

    def arrive(self, visits):
        # Runtime mutates full_pose in place and can remove the last waypoint.
        v = visits[-1]
        pose = pose_of(v["full_pose"])
        self.observe_pose(pose)
        # Timeout and deduplication remove trailing visits. Keep raw odometry
        # for diagnostics, but drop revoked decisions before reusing their IDs.
        retained = [item for item in visits[:-1] if not item.get("is_revisit")]
        while len(self.graph) > len(retained):
            i = len(self.graph) - 1
            del self.graph[i], self.visuals[i]
            self.events.pop()
        if retained:
            prev = retained[-1]
            self.visuals[prev["_bev"]]["direction"] = prev.get("dir_image")
            self.events[-1].update(direction=prev.get("direction_decision", ""),
                                   goal=str(prev.get("description", ""))[:48])
        v["_bev"] = len(self.graph)
        n = v["_bev"]
        # Match measured returns only within a tight radius on the same floor.
        near = [(np.hypot(pose[0]-v["pose"][0], pose[1]-v["pose"][1]), i)
                for i, v in self.graph.items() if v["place"] == i]
        dist, ref = min(near, default=(float("inf"), n))
        self.graph[n] = dict(place=ref if dist <= 0.25 else n, pose=pose, step=int(v["step"]), start=len(self.trail)-1)
        self.visuals[n] = {"arrival": v.get("init_image"),
                           "views": v.get("panorama_frames", [])}
        if n:
            self.events[-1]["end"] = n
        self.events.append(dict(node=n, task=self.last_task, end=None))
        self._sync(visits)

    def stamp(self, agent, visit):
        super().stamp(agent, visit)
        event = self.events[-1]
        event["task"] = self.last_task
        if visit.get("is_revisit"):
            event["return_waypoint"] = visit["original_waypoint_id"]

    def _sync(self, visits):
        # Direction and VA descriptions become available *after* stamp().
        for node in self.graph.values():
            node.pop("waypoint", None)
            node.pop("aliases", None)
        for i, v in enumerate(visits):
            if v.get("is_revisit"):
                continue
            n = v["_bev"]
            self.graph[n]["waypoint"] = i
        # Virtual revisit records are references, not measured arrivals.
        for i, v in enumerate(visits):
            if not v.get("is_revisit"):
                continue
            ref = v.get("original_waypoint_id")
            while isinstance(ref, int) and 0 <= ref < i:
                target = visits[ref]
                if "_bev" in target:
                    self.graph[target["_bev"]].setdefault("aliases", []).append(i)
                    break
                parent = target.get("original_waypoint_id")
                if not isinstance(parent, int) or parent >= ref:
                    break
                ref = parent

    def history(self, agent, visits):
        if not self.graph:
            return []
        owner = self.active(agent)
        self.snapshot = select(self.graph, self.events, self.trail, owner, self.visuals)
        self.snapshot["tasks"] = [str(t.get("content", "")) for t in self.items]
        frames = []
        if self.recent_frames:
            visit = visits[-1]
            cutoff = visit.get("observation_step", visit["step"])
            if len(self.graph) > 1:
                frames = [(s, im) for s, im in self.recent if s < cutoff][-self.recent_frames:]
            self.snapshot["recent_steps"] = [int(s) for s, _ in frames]
        image = render(self.snapshot, self.visuals)
        if self.folder:
            self.export(self.folder, image)
        if len(self.graph) == 1:
            return []
        url = "data:image/png;base64," + agent.img_to_base64(image)
        content = [{"type": "text", "text": (
            "TopoBEV: blue arrow = robot, facing up. Orange = active subtask, ring = its start, gray = earlier history. "
            "W numbers are waypoint IDs. Straight edges show past connections, not guaranteed clear paths. "
            "Right thumbnails show past views. Captions describe intended targets, not verified locations. "
            "Backtrack only to IDs in the action list.")},
                {"type": "image_url", "image_url": {"url": url}}]

        if frames:
            content.append({"type": "text", "text":
                            "Recent first-person history, oldest to newest. These are past views."})
            for _, frame in frames:
                url = "data:image/png;base64," + agent.img_to_base64(frame)
                content.append({"type": "image_url", "image_url": {"url": url}})
        return content

    def export(self, folder, image=None):
        folder = Path(folder)
        folder.mkdir(exist_ok=True, parents=True)
        step = self.graph[len(self.graph)-1]["step"]
        stem = folder / f"step_{step:04d}"
        stem.with_suffix(".json").write_text(json.dumps(self.snapshot), encoding="utf8")
        if image is not None:
            image.save(stem.with_suffix(".png"))
        for item in self.snapshot["cards"]:
            path = folder / item["file"]
            if not path.exists():
                self.visuals[item["node"]][item["key"]].save(path)
