import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vlnce_baselines"))
import memory
from memory.topo_v1 import DirectionMemory


class TestDirection(unittest.TestCase):
    def test_window(self):
        g = DirectionMemory()
        agent = SimpleNamespace(img_to_base64=str)
        visits = [dict(init_image=f"a{i}", dir_image=f"d{i}", step=i) for i in range(10)]
        del visits[5]["dir_image"]
        visits[7].update(is_revisit=True, original_waypoint_id=1)
        g.record(1, None)
        g.arrive(visits)
        out = memory.history(agent, visits, g)
        images = [r["image_url"]["url"].split(",")[-1] for r in out if r["type"]=="image_url"]
        self.assertEqual(images, ["d3","d4","a5","d6","d7","d8"])
        self.assertIn("Waypoint 0 (P0)", str(out))
        self.assertIn("backtrack to waypoint 7 (P1)", str(out))
        self.assertFalse(g.encoder or g.samples or g.edges)
        self.assertEqual(memory.history(agent, visits[:1], g), [])
