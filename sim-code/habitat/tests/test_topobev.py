import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vlnce_baselines"))
from memory import history
from memory.topobev import TopoBEV
from memory.topobev.renderer import ego, render, replay


class TestBEV(unittest.TestCase):
    def setUp(self):
        self.g = TopoBEV()
        self.a = SimpleNamespace(use_todo_list=True, todo_list=[
            dict(content="Exit"), dict(content="Enter")], img_to_base64=lambda im: "test")
        self.visits = []

    def add(self, x, y):
        v = dict(full_pose=[x, y, 0], step=len(self.visits)*12,
                 init_image=Image.new("RGB", (160, 120), "orange"))
        self.visits.append(v)
        self.g.arrive(self.visits)
        out = history(self.a, self.visits, self.g)
        self.g.stamp(self.a, v)
        v.update(direction_decision="left", dir_image=v["init_image"], description="door")
        return out

    def test_prompt_legend(self):
        self.add(0,0)
        prompt = self.add(1,0)[0]["text"]
        for key in ("blue arrow", "facing up", "Orange", "ring", "gray", "W numbers"):
            self.assertIn(key, prompt)
        im = render(self.g.snapshot, self.g.visuals)
        for box in [(0,0,690,45), (0,705,500,768)]:
            self.assertEqual(len(im.crop(box).getcolors()), 1)

    def test_recent_window(self):
        import numpy as np
        self.g = TopoBEV(recent_frames=3)
        self.a.img_to_base64 = lambda im: str(im.getpixel((0,0))[0])
        self.assertEqual(self.add(0,0), [])
        rgb = np.zeros((4,4,3), dtype=np.uint8)
        for step in range(0, 11, 2):
            rgb[:] = step
            self.g.record(step, rgb)
        rgb[:] = 200
        self.add(1,0)
        self.visits[-1]["observation_step"] = 10
        out = self.g.history(self.a, self.visits)
        self.assertEqual(self.g.snapshot["recent_steps"], [4,6,8])
        self.assertEqual(len(self.g.recent), 4)
        self.assertEqual([m["image_url"]["url"].split(",")[-1] for m in out[3:]], ["4","6","8"])
        self.visits[-1]["observation_step"] = 11
        self.g.history(self.a, self.visits)
        self.assertEqual(self.g.snapshot["recent_steps"], [6,8,10])
        self.g.reset()
        self.assertFalse(self.g.recent)

    def test_distant_and_repeated_labels(self):
        from unittest.mock import patch
        from PIL import ImageDraw
        for x in [0,1,2,3,7,7,7,7]:
            self.add(x,0)
        snap = self.g.snapshot
        snap["nodes"][1]["lod"] = 2  # legacy snapshot
        with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as draw:
            render(snap, self.g.visuals)
        labels = [call.args[2] for call in draw.call_args_list if call.args[1][0] < 690]
        self.assertIn("W1", labels)
        self.assertIn("W4/W5/W6/W7", labels)

    def test_axes(self):
        for yaw, forward, left in [(0,(1,0),(0,1)),(90,(0,1),(-1,0)),
                                   (180,(-1,0),(0,-1)),(-90,(0,-1),(1,0))]:
            pose = (0,0,yaw)
            self.assertAlmostEqual(ego(forward,pose)[1], -1)
            self.assertAlmostEqual(ego(left,pose)[0], -1)

    def test_single_image_and_soft_activation(self):
        self.assertEqual(self.add(0,0), [])
        self.add(1,0)
        self.a.todo_list[0]["status"] = "completed"
        self.add(2,0)
        out = self.add(3,0)
        self.assertEqual([r["type"] for r in out], ["text","image_url"])
        snap = self.g.snapshot
        self.assertEqual(snap["start"], 2)
        self.assertEqual(len(snap["edges"]), 3)
        self.assertFalse(snap["nodes"][0]["active"])
        self.assertTrue(snap["nodes"][2]["active"])
        self.assertEqual(snap["cards"][0]["node"], 2)
        self.g.reset()
        self.assertFalse(self.g.graph or self.g.visuals or self.g.trail)

    def test_measured_return_and_branch(self):
        self.add(0,0)
        self.add(2,0)
        self.add(2,3)
        target = dict(is_revisit=True, original_waypoint_id=1)
        self.visits.append(target)
        self.g.stamp(self.a, target)
        self.g.observe_pose((2,1,90))
        self.add(2,0)
        self.add(4,0)
        self.assertEqual(self.g.graph[3]["place"], 1)
        self.assertEqual(len(self.g.graph), 5)
        self.assertTrue(self.g.snapshot["nodes"][1]["junction"])
        self.assertIn((2,1), self.g.trail)
        self.assertLessEqual(len(self.g.snapshot["cards"]), 3)

    def test_mutation_and_replay(self):
        with TemporaryDirectory() as d:
            self.g.folder = d
            self.add(0,0)
            self.visits[0]["full_pose"][0] = 42
            self.add(2,0)
            self.assertEqual(self.g.graph[0]["pose"][0], 0)
            im = replay(Path(d)/"step_0012.json")
            self.assertEqual(im.size, (1024,768))
            self.assertEqual(im.tobytes(), render(self.g.snapshot,self.g.visuals).tobytes())

    def test_removed_waypoint(self):
        self.add(0,0)
        self.add(1,0)
        self.add(2,0)
        self.visits.pop()
        self.a.todo_list[0]["status"] = "completed"
        self.add(3,0)
        self.add(6,0)
        self.assertEqual([n["waypoint"] for n in self.g.snapshot["nodes"]], [0,1,2,3])
        self.assertEqual(self.g.graph[2]["pose"], (3,0,0))
        self.assertEqual([(e["node"], e["end"]) for e in self.g.snapshot["edges"]],
                         [(0,1),(1,2),(2,3)])
        self.assertNotIn("lod", self.g.snapshot["nodes"][1])
        self.assertEqual(len(self.g.visuals), 4)

    def test_straight_edges_ignore_odometry(self):
        self.add(0,0)
        self.g.observe_pose((20,30,90))
        self.add(2,0)
        snap = self.g.snapshot
        self.assertIn((20,30), snap["trail"])
        im = render(snap, self.g.visuals)
        self.assertEqual(im.getpixel((345,475)), (206,83,12))
        self.assertEqual(im.tobytes(), render(dict(snap, trail=[]), self.g.visuals).tobytes())
