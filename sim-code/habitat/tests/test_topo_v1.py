import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vlnce_baselines"))
from memory import history
from memory.topo_v1 import TopoMemory, novel


class Colors:
    def images(self, imgs):
        return np.array([im.getpixel((0, 0)) for im in imgs]) / 255.

    def text(self, content):
        assert content == "red"
        return np.array([1., 0., 0.])


class TestConnected(unittest.TestCase):
    def test_novel(self):
        red, green, blue = np.eye(3)
        self.assertEqual(novel([(1,1),(2,2),(3,3)], np.stack([red,blue,blue]),
                               [red,green])[0][:2], (2,2))
        self.assertFalse(novel([(1,1)], np.stack([green]), [red,green]))

    def test_history(self):
        agent = SimpleNamespace(use_todo_list=True, todo_list=[
            dict(status="completed", content="blue"), dict(status="pending", content="red")],
            img_to_base64=lambda im: "test")
        g = TopoMemory(Colors())
        visits = []
        for i in range(14):
            im = Image.new("RGB", (8,8), "red" if i == 2 else "blue")
            v = dict(step=i*10, init_image=im, dir_image=im)
            if i == 7:
                v.update(is_revisit=True, original_waypoint_id=1)
            visits.append(v)
            g.record(i*10-1, np.full((8,8,3), [0,255,0], dtype=np.uint8))
            g.arrive(visits)
            out = history(agent, visits, g)
            self.assertLessEqual(sum(x["type"]=="image_url" for x in out), 6)
        text = str(out)
        for j in range(13):
            self.assertIn(f"Waypoint {j} (P", text)
        self.assertIn("Waypoint 2: Arrival", text)
        self.assertIn("Waypoint 3: Arrival", text)
        self.assertIn("backtrack to waypoint 7 (P1)", text)
        self.assertNotIn("P6) -> waypoint 7", text)
        self.assertIn("step 129", text)
        g.reset()
        self.assertFalse(g.nodes or g.edges or g.samples)


if __name__ == "__main__":
    unittest.main()
