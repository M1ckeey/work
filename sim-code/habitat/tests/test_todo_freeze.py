"""Offline LA integration tests. No API, simulator, or agent credentials required."""
import importlib
import json
import logging
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

# Keep the private package available for memory.history's lazy imports.
pkg = ModuleType("_test_vln")
pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "vlnce_baselines")]
sys.modules[pkg.__name__] = pkg
_missing = object()
_habitat = sys.modules.get("habitat", _missing)
try:
    sys.modules["habitat"] = SimpleNamespace(logger=logging.getLogger())
    LanguageActions = importlib.import_module("_test_vln.la").LanguageActions
    TaskMemory = importlib.import_module("_test_vln.memory.topo_v2").TaskMemory
    prompts = importlib.import_module("_test_vln.prompts.prompts_vln")
finally:
    if _habitat is _missing:
        del sys.modules["habitat"]
    else:
        sys.modules["habitat"] = _habitat


def tearDownModule():
    for key in list(sys.modules):
        if key == "_test_vln" or key.startswith("_test_vln."):
            del sys.modules[key]


class TestFrozenTodo(unittest.TestCase):
    def setUp(self):
        self.a = a = LanguageActions()
        a.use_todo_list = a.freeze_todo = True
        a.todo_list = [dict(content="Exit", status="pending", result=""),
                       dict(content="Turn right", status="pending", result="")]
        a.P = prompts
        self.responses = []
        self.calls = []

        def generate(**kwargs):
            self.calls.append(kwargs["messages"][0]["content"])
            return json.dumps(self.responses.pop(0))

        a.last_object = "door"
        a.use_guideline = a.use_negative_constraints = False
        a.allow_move_behind = a.debug_logging = False
        a.img_to_base64 = str
        a.model = SimpleNamespace(generate=generate)
        a._check_blocked_directions = lambda frames: []
        self.g = TaskMemory()
        self.visits = []

    def step(self, **response):
        self.responses.append(response)
        i = len(self.visits)
        v = dict(init_image=f"a{i}", panorama_frames=[dict(rgb="now")]*4, world_coords=(i, 0))
        self.visits.append(v)
        self.g.arrive(self.visits)
        decision = self.a.navigate_or_backtrack("Exit and turn right", self.visits, history_images=self.g)
        self.g.stamp(self.a, v)
        v.update(description="door", direction_decision=decision.get("direction"), dir_image=f"d{i}")
        return self.calls[-1][-1]["text"]

    def test_freeze_structure_and_allow_status(self):
        a = self.a
        a._apply_todo_updates([dict(op=op, index=1, content="left")
                               for op in ("rewrite", "insert", "remove", "add")] +
                              [dict(index=0, status="completed", result="outside", content="other")])
        self.assertEqual([t["content"] for t in a.todo_list], ["Exit", "Turn right"])
        self.assertEqual(a.todo_list[0]["status"], "completed")
        a._apply_todo_updates([dict(index=0, status="completed", result=" ")])
        self.assertEqual(a.todo_list[0]["result"], "outside")
        a._apply_todo_updates([dict(index=0, status="pending")])
        self.assertEqual(a.todo_list[0], dict(content="Exit", status="pending", result=""))

    def test_original_prompt_with_freeze(self):
        for _ in range(2):
            prompt = self.step(updated_todo_list={"bad": True})
            self.assertNotIn("Memory scope", prompt)
            self.assertNotIn("rewrite", prompt)
            self.assertIn("ordered TODO text is fixed", prompt)
            self.assertIsInstance(self.a.todo_list, list)

    def test_unfrozen(self):
        self.a.freeze_todo = False
        for use_prompt in (False, True):
            self.a.use_task_prompt = use_prompt
            prompt = self.step(todo_updates=[dict(op="rewrite", index=1, content="new")])
            self.assertIn("rewrite", prompt)
            self.assertEqual(self.a.todo_list[1]["content"], "new")
            self.assertEqual("Memory scope" in prompt, use_prompt)

    def test_current_stage_only_images_global_text_and_backtrack(self):
        self.a.use_task_prompt = True
        self.assertIn("TODO [0] Exit", self.step())
        self.step(todo_updates=[dict(index=0, status="completed", result="left room")])
        prompt = self.step(action="backtrack to 0")
        self.assertIn("TODO [1] Turn right", prompt)
        self.assertIn("W0(P0)->W1(P1)", prompt)
        self.assertIn("Available IDs: 0, 1", prompt)
        self.assertNotIn("op=rewrite", prompt)
        self.assertEqual([r["image_url"]["url"].split(",")[-1] for r in self.calls[-1]
                          if "image_url" in r], ["d1"] + ["now"]*4)
