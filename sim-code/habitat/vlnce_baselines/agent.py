"""LA/VA reasoning agent (VLMReasoningAgent).

Split out of ZS_Evaluator_mp.py: this module holds the language/vision reasoning
agent (prompt construction, navigate/backtrack, TODO-list memory, STOP double-check,
replanning). The evaluator in ZS_Evaluator_mp.py instantiates it per episode.
"""
import base64
import io
import json
import os
import re
from typing import List, Dict

import numpy as np
from PIL import Image

from habitat import logger

from .prompts import *  # prompt constants used throughout the agent
from .prompts import get_prompts
from .utils.api import LaViRA_API
from .utils.visualization import LaViRAVisualizer

from .la import LanguageActions
from .va import VisionActions


class VLMReasoningAgent(LanguageActions, VisionActions):
    def __init__(
        self,
        visualizer: LaViRAVisualizer,
        task_type: str = "VLN",
        use_guideline=True,
        allow_move_behind=True,
        debug_logging=False,
        log_dir="logs/debug_logs",
        use_todo_list=True,
        backtrack_second_chance=True,
        use_backtrack=True,
        freeze_todo=False,
        use_task_prompt=False,
    ):
        # LA / VA endpoint config is read from environment (see .env.example).
        # Six env vars match the prior LaViRA release naming convention:
        #   LA_API_KEY, LA_BASE_URL, LA_MODEL_NAME, VA_API_KEY, VA_BASE_URL, VA_MODEL_NAME.
        va_api_key    = os.environ.get('VA_API_KEY', '')
        va_base_url   = os.environ.get('VA_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
        va_model_name = os.environ.get('VA_MODEL_NAME', 'qwen3.5-27b')

        la_api_key    = os.environ.get('LA_API_KEY', '')
        la_base_url   = os.environ.get('LA_BASE_URL', 'https://yunwu.ai/v1')
        la_model_name = os.environ.get('LA_MODEL_NAME', 'gemini-3.5-flash')
        if not la_api_key or not va_api_key:
            raise RuntimeError(
                "LA_API_KEY and VA_API_KEY must be set as environment variables "
                "(see .env.example). LA = language agent, VA = vision agent."
            )
        logger.info(f"todolist:{use_todo_list}, backtrack_second_chance:{backtrack_second_chance}")
        logger.info(f"LA model={la_model_name} base={la_base_url}")
        logger.info(f"VA model={va_model_name} base={va_base_url}")

        self.model = LaViRA_API(
            la_api_key=la_api_key,
            la_base_url=la_base_url,
            la_model_name=la_model_name,
            va_model_name=va_model_name,
            va_api_key=va_api_key,
            va_base_url=va_base_url,
        )
        self.model.eval()
        self.visualizer = visualizer
        self.stair = False
        self.use_guideline = False
        self.use_negative_constraints = True  # Switch to control negative constraints
        self.allow_move_behind = allow_move_behind
        self.use_todo_list = use_todo_list
        self.freeze_todo = use_todo_list and freeze_todo
        self.use_task_prompt = use_task_prompt and task_type == "VLN"
        self.backtrack_second_chance = backtrack_second_chance
        self.task_type = task_type
        self.P = get_prompts(task_type)
        self.guideline = ""
        self.todo_list = None
        self.todo_verification_feedback = ""
        self.debug_logging = debug_logging
        self.log_dir = log_dir
        self.last_object = ''
        self.last_va_log_dir = None  # cached path of most recent VA save dir

    def img_to_base64(self, img: Image.Image) -> str:
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        return img_base64

    def reset(self):
        # self.model.reset_stats()
        self.stair = False
        self.todo_list = None
        self.last_object = ''
