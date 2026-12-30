"""Topo V1: full visit skeleton, sparse CLIP evidence for normal LA decisions."""
import logging
import os
from pathlib import Path

import numpy as np

from PIL import Image

log = logging.getLogger(__name__)


class ClipEncoder:
    def __init__(self):
        import torch
        import clip
        self.torch, self.clip = torch, clip
        self.device = os.getenv("TOPO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        path = Path(os.getenv("TOPO_CLIP_PATH", "~/.cache/clip/ViT-B-32.pt")).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        self.model, self.transform = clip.load(str(path), device=self.device, jit=False)
        self.model.eval()
        self.last_text = None

    @staticmethod
    def normalize(x):
        x = x.float()
        return (x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)).cpu().numpy()

    def images(self, images):
        batches = []
        with self.torch.no_grad():
            for j in range(0, len(images), 16):
                batch = self.torch.stack([self.transform(im) for im in images[j:j+16]])
                batches.append(self.normalize(self.model.encode_image(batch.to(self.device))))
        return np.concatenate(batches)

    def text(self, text):
        if text != self.last_text:
            with self.torch.no_grad():
                tokens = self.clip.tokenize([text], truncate=True).to(self.device)
                self.query = self.normalize(self.model.encode_text(tokens))[0]
                self.last_text = text
        return self.query


def task(todo):
    if isinstance(todo, str):
        return next((s for s in todo.splitlines() if s.strip()
                     and "[x]" not in s.lower() and "completed" not in s.lower()), "")
    items = [t for t in todo or [] if t.get("status") != "completed"]
    items.sort(key=lambda t: t.get("status", "pending") == "pending")
    return items[0].get("content", "") if items else ""


def novel(samples, vectors, anchors, threshold=0.04):
    # Cosine distance to the closest endpoint or retained frame.
    if not samples:
        return []
    distances = 1 - (vectors @ np.stack(anchors).T).max(axis=1)
    keep = []
    for _ in range(2):
        j = int(distances.argmax())
        if distances[j] < threshold:
            break
        keep.append((*samples[j], vectors[j].copy()))
        distances = np.minimum(distances, 1 - vectors @ vectors[j])
    return keep


class TopoMemory:
    def __init__(self, encoder=None):
        self.encoder = encoder
        self.reset()

    def reset(self):
        self.samples = []
        self.edges = {}
        self.nodes = {}

    def record(self, step, rgb):
        if rgb.dtype != np.uint8:
            rgb = (rgb * 255).astype(np.uint8)
        self.samples.append((step, Image.fromarray(rgb.copy())))

    def arrive(self, visits):
        if self.encoder is None:
            self.encoder = ClipEncoder()
        b = visits[-1]
        if len(visits) == 1:
            self.nodes[b["step"]] = self.encoder.images([b["init_image"]])[0]
        else:
            a = visits[-2]
            key = a["step"], b["step"]
            samples = [(s, im) for s, im in self.samples if key[0] < s < key[1]]
            images = [a["init_image"], a.get("dir_image", a["init_image"]), b["init_image"]]
            z = self.encoder.images(images + [im for _, im in samples])
            self.nodes[key[0]], self.nodes[key[1]] = z[0].copy(), z[2].copy()
            self.edges[key] = novel(samples, z[3:], [z[1], z[2]])
        self.samples.clear()

    def history(self, agent, visits):
        n = len(visits)-1
        if n < 1:
            return []
        places, frames = [], {}
        for i, v in enumerate(visits):
            ref = v.get("original_waypoint_id")
            places.append(places[ref] if isinstance(ref, int) and 0 <= ref < i else i)
            if i and not v.get("is_revisit"):
                frames[i-1] = self.edges.get((visits[i-1]["step"], v["step"]), [])

        # Two views of last departure, two recent edge frames, two remote images.
        show = {(n-1, "init_image"), (n-1, "dir_image")}
        picked = [(i, s, im) for i in (n-1, n-2)
                  for s, im, z in frames.get(i, [])][:2]
        text = task(agent.todo_list) if agent.use_todo_list else ""
        remote = None
        if text and n > 1:
            q = self.encoder.text(text)
            candidates = []
            for i in range(n-1):
                z = self.nodes.get(visits[i]["step"])
                if z is not None:
                    candidates.append((float(z @ q), i, None, None))
                if i < n-2:
                    candidates.extend((float(z @ q), i, s, im) for s, im, z in frames.get(i, []))
            if candidates:
                _, remote, s, im = max(candidates, key=lambda x: (x[0], x[1]))
                if s is None:
                    show.add((remote, "init_image"))
                else:
                    picked.append((remote, s, im))
                # Adjacent evidence must be on a traversed edge, never across a rewind.
                adjacent = [j for j in (remote+1, remote-1) if 0 <= j < n-1
                            and min(j, remote) in frames]
                if adjacent:
                    show.add((adjacent[0], "init_image"))
                elif s is not None:
                    show.add((remote, "init_image"))
        # Unused remote slots can cover the previous waypoint.
        show = {(i, k) for i, k in show if k in visits[i]}
        for k in ("init_image", "dir_image"):
            if n >= 2 and k in visits[n-2] and len(show)+len(picked) < 6:
                show.add((n-2, k))

        return self.render(agent, visits, places, show, picked, remote)

    def render(self, agent, visits, places, show, picked, remote):
        n = len(visits)-1
        out = []
        def label(t):
            out.append({"type": "text", "text": t})

        def photo(im, caption):
            url = "data:image/png;base64," + agent.img_to_base64(im)
            out.append({"type": "image_url", "image_url": {"url": url}})
            label(caption)

        for i, v in enumerate(visits[:-1]):
            for k, caption in (("init_image", "Arrival"), ("dir_image", "After turn")):
                if (i, k) in show:
                    photo(v[k], f"Waypoint {i}: {caption} view")
            pair = f"Waypoint {i} (P{places[i]})"
            dest = f"waypoint {i+1} (P{places[i+1]})"
            if visits[i+1].get("is_revisit"):
                label(f"{pair}: backtrack to {dest} (revisit, not a direct edge).")
            else:
                direction = v.get("direction_decision", "")
                goal = str(v.get("description", ""))[:96]
                label(f"{pair} -> {dest}. Planned: {direction} {goal}")
            for j, step, im in sorted(picked, key=lambda x: x[1]):
                if j == i:
                    photo(im, f"Between waypoints {i} and {i+1}, step {step}")
        log.info("TopoV1 visits=%d remote=%s views=%s steps=%s images=%d",
                 n+1, remote, sorted(show), [s for _, s, _ in picked], len(show)+len(picked))
        return out


class DirectionMemory(TopoMemory):
    """V1-B: keep V1 text, no intermediate sampling or CLIP encoding."""
    def record(self, step, rgb):
        pass

    def arrive(self, visits):
        pass

    def history(self, agent, visits):
        n = len(visits) - 1
        places, show = [], set()
        for i, v in enumerate(visits):
            ref = v.get("original_waypoint_id")
            places.append(places[ref] if isinstance(ref, int) and 0 <= ref < i else i)
            if n - 6 <= i < n:
                key = "dir_image" if v.get("dir_image") is not None else "init_image"
                if v.get(key) is not None:
                    show.add((i, key))
        return self.render(agent, visits, places, show, [], None)
