import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vlnce_baselines"))
import memory
from memory.topo_v2 import TaskMemory


def pictures(content):
    return [row["image_url"]["url"].split(",")[-1]
            for row in content if row["type"] == "image_url"]


class TaskGraphTest(unittest.TestCase):
    def setUp(self):
        self.g = TaskMemory()
        self.tasks = [dict(content="door"), dict(content="door")]
        self.a = SimpleNamespace(todo_list=self.tasks, use_todo_list=True, img_to_base64=str)
        self.v = []

    def add(self, **kwargs):
        i = len(self.v)
        visit = dict(init_image=f"a{i}", dir_image=f"d{i}", direction_decision="left",
                     description=f"goal-{i}")
        visit.update(kwargs)
        self.v.append(visit)
        self.g.stamp(self.a, visit)

    def read(self):
        visits = self.v + [dict(init_image="current")]
        self.g.arrive(visits)
        return memory.history(self.a, visits, self.g)

    def test_boundary_is_shared_without_previous_task_images(self):
        self.assertEqual(self.read(), [])
        self.add()
        self.assertIn("waypoint 1 (P1)", str(self.read()))
        self.tasks[0]["status"] = "completed"
        self.add()
        out = self.read()
        self.assertEqual(pictures(out), ["d1"])
        self.assertIn("Task boundary: Waypoint 1 (P1)", str(out))
        self.assertNotIn("goal-0", str(out))
        self.assertEqual(self.g.edges, {0: (0, 1), 1: (1, 2)})

    def test_insert_rewrite_reopen(self):
        self.add()
        self.tasks.insert(0, dict(content="door"))
        self.add()
        self.assertEqual(pictures(self.read()), ["d1"])
        self.tasks.pop(0)
        self.tasks[0]["content"] = "second door"
        self.add()
        self.assertEqual(pictures(self.read()), ["d0", "d2"])

    def test_fork_survives_budget_and_rewind_is_not_edge(self):
        for _ in range(5):
            self.add()
        self.add(is_revisit=True, original_waypoint_id=1)
        for _ in range(9):
            self.add()
        out = self.read()
        self.assertNotIn(4, self.g.edges)
        self.assertEqual(self.g.edges[5], (1, 6))
        self.assertIn("backtrack to waypoint 5 (P1)", str(out))
        self.assertEqual(len(pictures(out)), 6)
        self.assertTrue({"d0", "d1", "d14"} <= set(pictures(out)))
        self.assertNotIn("current", pictures(out))

    def test_waypoint_replan_keeps_previous_tasks_and_failed_path(self):
        for _ in range(4):
            self.add()
        self.tasks[0]["status"] = "completed"
        self.add()
        self.assertEqual(pictures(self.read()), ["d4"])
        before, failed = memory.replan(self.a, self.v[:4], self.v[4:], None)
        self.assertEqual(len(pictures(before)), 8)
        self.assertIn("goal-0", str(before))
        self.assertEqual(pictures(failed), ["a4", "d4"])

    def test_timeout_does_not_invent_link(self):
        self.add()
        self.add()
        self.v.pop()
        self.assertIn("missing traversal", str(self.read()))
        self.assertFalse(self.g.edges)

    def test_completed_fallback_and_reset(self):
        self.add(dir_image=None)
        for item in self.tasks:
            item["status"] = "completed"
        self.assertEqual(pictures(self.read()), ["a0"])
        self.g.reset()
        self.v.clear()
        self.a.use_todo_list = False
        self.assertEqual(self.read(), [])
        self.add()
        self.assertEqual(pictures(self.read()), ["d0"])
        self.assertFalse(self.g.items)

    def test_backtrack_only(self):
        self.add()
        self.add()
        self.add(is_revisit=True, original_waypoint_id=0, direction_decision=None)
        out = self.read()
        self.assertEqual(self.g.edges, {0: (0, 1)})
        self.assertIn("return target", str(out))
