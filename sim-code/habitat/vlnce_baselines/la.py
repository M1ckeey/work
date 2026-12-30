"""Language actions, task progress, stop checks and replanning."""
import json
import re
import os
from typing import List, Dict

import numpy as np
from PIL import Image
from habitat import logger

from . import memory
from .prompts import STOP_CHECK_PROMPT, prompts_topo_v2 as nav


class LanguageActions:
    freeze_todo = False
    use_task_prompt = False

    def _ensure_last_object(self, instruction: str, initial_views: List[Dict] = None,
                             episode_id=None, step=None):
        if self.last_object:
            return
        # Extracting a "last object" from a free-text instruction is VLN-specific;
        # for ObjectNav and EQA the target/question is already structured, so skip.
        if self.task_type != "VLN":
            self.last_object = ''
            return

        prompt_text = self.P.LA_PROMPT_LAST_OBJECT_GENERATOR.format(instruction=instruction)
        logger.info("Generating Last Object...")
        logger.info(prompt_text)

        content = [{"type": "text", "text": prompt_text}]
        if initial_views:
            content.extend(initial_views)

        messages = [{"role": "user", "content": content}]

        log_path = None
        if self.debug_logging and episode_id is not None:
            import time
            log_path = os.path.join(self.log_dir, str(episode_id),
                                    f"step_{step if step is not None else 0}",
                                    f"la_last_object_{time.time()}")

        output_text = self.model.generate(
            messages=messages,
            max_new_tokens=4096,
            temperature=0.7,
            use_la=True,
            log_path=log_path,
        )

        logger.info('Last Object:')
        logger.info("%s", output_text)
        self.last_object = output_text.strip()

    def _build_nav_prompt(self, use_backtrack_prompt, negative_constraints, action_list_items, action_desc, feedback, memory_context=None):
        prompt_kwargs = {
            "negative_constraints": negative_constraints,
            "action_list": "\n".join(action_list_items),
            "action_desc": action_desc,
            "feedback": feedback,
        }

        if self.use_todo_list:
            prompt_kwargs["todo_list"] = self._format_todo_for_prompt()
        else:
            prompt_kwargs["todo_list"] = "(none)"
        template = self.P.LA_PROMPT_BACKTRACK if use_backtrack_prompt else self.P.LA_PROMPT_NO_BACKTRACK

        if memory_context is not None:
            scope = nav.TASK_MEMORY.format(**memory_context)
            policy = nav.FROZEN if self.freeze_todo else nav.EDITABLE
            if not self.use_todo_list:
                policy = "TODO tracking is disabled. Return an empty todo_updates array."
            return nav.LA_PROMPT.format(memory_scope=scope, update_policy=policy, **prompt_kwargs)
        if self.freeze_todo and hasattr(self.P, "LA_PROMPT_FROZEN"):
            template = self.P.LA_PROMPT_FROZEN[use_backtrack_prompt]
        return template.format(**prompt_kwargs)

    def _get_initial_views(self, visited_targets):
        """Helper to extract initial views from visited_targets."""
        initial_views = []
        if visited_targets and len(visited_targets) > 0:
            panorama_images = visited_targets[0]['panorama_frames']
            view_definitions = [
                {'angle': 0, 'name': 'forward', 'label': 'Initial FORWARD view'},
                {'angle': 90, 'name': 'left', 'label': 'Initial LEFT view'},
                {'angle': 180, 'name': 'behind', 'label': 'Initial BEHIND view'},
                {'angle': 270, 'name': 'right', 'label': 'Initial RIGHT view'}
            ]
            for view in view_definitions:
                angle = view['angle']
                frame_idx = angle // 90
                if frame_idx < len(panorama_images):
                    rgb_image = panorama_images[frame_idx]['rgb']
                    if isinstance(rgb_image, np.ndarray):
                        if rgb_image.dtype != np.uint8:
                            rgb_image = (rgb_image * 255).astype(np.uint8)
                        img = Image.fromarray(rgb_image)
                    else:
                        img = rgb_image
                    initial_views.append(
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{self.img_to_base64(img)}"}})
                    initial_views.append({"type": "text", "text": view['label']})
        return initial_views

    def _check_blocked_directions(self, panorama_images):
        """
        Helper to check blocked directions based on depth.
        Returns a set of blocked direction names.
        """
        blocked_directions = set()
        num_frames = len(panorama_images)
        
        view_definitions = [
            {'angle': 0, 'name': 'forward'},
            {'angle': 90, 'name': 'left'},
            {'angle': 180, 'name': 'behind'},
            {'angle': 270, 'name': 'right'}
        ]
        
        for view in view_definitions:
            angle = view['angle']
            if num_frames > 0:
                frame_idx = int((angle / 360.0) * num_frames) % num_frames
            else:
                frame_idx = 0

            if frame_idx < len(panorama_images):
                # Check depth for blockage
                if 'depth' in panorama_images[frame_idx]:
                    depth_image = panorama_images[frame_idx]['depth']
                    # Handle potential (H, W, 1) shape
                    if len(depth_image.shape) == 3:
                        d_img = depth_image[:, :, 0]
                    else:
                        d_img = depth_image
                    
                    # Check center region (middle 1/3)
                    h, w = d_img.shape
                    center_d = d_img[h//3:2*h//3, w//3:2*w//3]
                    
                    # Assuming depth is normalized [0, 1] where small value means close obstacle
                    # Filter out 0.0 if it represents invalid/far, but keep small positive values
                    valid_mask = center_d > 0.01
                    if np.any(valid_mask):
                        mean_d = np.mean(center_d[valid_mask])
                        # Threshold 0.15 corresponds to roughly 0.8m - 1.5m depending on max_depth
                        if mean_d < 0.15: 
                            blocked_directions.add(view['name'])
                            
        return blocked_directions

    def navigate_or_backtrack(self, instruction, visited_targets, feedback="", episode_id=None, step=None, history_images=None):
        """Decide the next language-level action from instruction + history + 4-dir images.

        Returns one of: `navigate to {left,right,forward,behind}` or
        `backtrack to <waypoint_id>`.
        """

        panorama_images = visited_targets[-1]['panorama_frames'] if visited_targets else []

        history_content = memory.history(self, visited_targets, history_images)

        current_views = []
        view_definitions = [
            {'angle': 0, 'name': 'forward', 'label': 'Current FORWARD view:'},
            {'angle': 90, 'name': 'left', 'label': 'Current LEFT view:'},
            {'angle': 180, 'name': 'behind', 'label': 'Current BEHIND view:'},
            {'angle': 270, 'name': 'right', 'label': 'Current RIGHT view:'}
        ]

        blocked_directions = self._check_blocked_directions(panorama_images)
        num_frames = len(panorama_images)
        
        for view in view_definitions:
            angle = view['angle']
            # Calculate frame index based on total frames (assuming uniform distribution)
            # For 12 frames: 0->0, 90->3, 180->6, 270->9
            if num_frames > 0:
                frame_idx = int((angle / 360.0) * num_frames) % num_frames
            else:
                frame_idx = 0

            if frame_idx < len(panorama_images):
                rgb_image = panorama_images[frame_idx]['rgb']
                if isinstance(rgb_image, np.ndarray):
                    if rgb_image.dtype != np.uint8:
                        rgb_image = (rgb_image * 255).astype(np.uint8)
                    img = Image.fromarray(rgb_image)
                else:
                    img = rgb_image
                current_views.append({"type": "text", "text": view['label']})
                current_views.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{self.img_to_base64(img)}"}})

        # Always offer the backtrack action when there are prior waypoints;
        # filtering by distance happens below in the available_ids block.
        num_waypoints = len([t for t in visited_targets[:-1] if 'description' in t])
        should_consider_backtrack = 1

        content = [{"type": "text", "text": f"Navigation Task: \"{instruction}\"\n\nNavigation History:"}]
        content.extend(history_content)
        if self.use_guideline and hasattr(self, 'guideline') and self.guideline:
            pass
            # content.append({"type": "text", "text": "\nTask-specific guidelines:"})
            # content.append({"type": "text", "text": self.guideline})
        # content.append()


        content.append({"type": "text", "text": "\nCurrent 4-directional views:"})
        content.extend(current_views)

        # Ensure reasoning state is available for the current episode.
        if self.use_todo_list and self.todo_list is None:
            initial_views = self._get_initial_views(visited_targets)
            self.generate_todo_list(instruction, initial_views, episode_id=episode_id, step=step)
        elif not self.last_object:
            initial_views = self._get_initial_views(visited_targets)
            self._ensure_last_object(instruction, initial_views, episode_id=episode_id, step=step)

        # Generate negative constraints based on target object
        target_objects = ["chair", "bed", "plant", "toilet", "tv_monitor", "sofa"]
        target = None
        instruction_lower = instruction.lower()
        for obj in target_objects:
            obj_name = obj.replace('_', ' ')
            if obj_name in instruction_lower or obj in instruction_lower:
                target = obj
                break
        
        negative_constraints = ""
        if self.use_negative_constraints:
            if target:
                other_objects = [obj.replace('_', ' ') for obj in target_objects if obj != target]
                negative_constraints = f"- When looking for {target.replace('_', ' ')}, do not confuse it with other objects: {', '.join(other_objects)}."

        memory_context = None
        if self.use_task_prompt:
            memory_context = history_images.prompt_context(self, visited_targets)

        # Generate action list dynamically
        action_list_items = []
        action_desc_parts = []
        
        # Directions we want to consider
        candidate_directions = ['forward', 'left', 'right']
        
        # Check if we are at the initial position (only current waypoint exists)
        is_initial_position = len(visited_targets) <= 1
        if self.allow_move_behind or is_initial_position:
            candidate_directions.append('behind')

        # Build action list based on valid directions (using blocked_directions calculated earlier)
        valid_directions = [d for d in candidate_directions if d not in blocked_directions]
        
        # Fallback: if all valid directions are blocked, allow behind or forward to avoid getting stuck
        if not valid_directions:
            if 'behind' in candidate_directions:
                valid_directions.append('behind')
            elif 'forward' in candidate_directions:
                valid_directions.append('forward')

        for direction in valid_directions:
            if direction == 'forward':
                action_list_items.append("   - navigate to forward - continue straight ahead")
            elif direction == 'left':
                action_list_items.append("   - navigate to left - turn left and go forward")
            elif direction == 'right':
                action_list_items.append("   - navigate to right - turn right and go forward")
            elif direction == 'behind':
                action_list_items.append("   - navigate to behind - turn around and go forward")
            
            action_desc_parts.append("navigate to " + direction)

        # Add STOP action - REMOVED (now handled via "stop": True key)
        # action_list_items.append("   - stop - task completed")
        # action_desc_parts.append("stop")

        if not action_desc_parts:
             # Should be covered by fallback, but just in case
             action_desc = "navigate to behind" 
             action_list_items.append("   - navigate to behind - turn around and go forward (Emergency)")
        else:
             action_desc = "|".join(action_desc_parts)



        if should_consider_backtrack and num_waypoints > 0:
            # Collect available waypoint IDs (excluding current one which is just created)
            # visited_targets includes current one at end.
            # Available indices are 0 to len(visited_targets) - 2
            
            # Filter waypoints by distance
            MAX_BACKTRACK_DISTANCE = 6.0 # meters
            current_target = visited_targets[-1]
            current_pos = current_target.get('world_coords')
            
            available_ids = []
            if current_pos:
                for i in range(len(visited_targets) - 1):
                    target = visited_targets[i]
                    target_pos = target.get('world_coords')
                    if target_pos:
                        dist_pixels = np.sqrt((current_pos[0] - target_pos[0])**2 + (current_pos[1] - target_pos[1])**2)
                        dist_meters = dist_pixels * 0.05 
                        
                        if dist_meters <= MAX_BACKTRACK_DISTANCE:
                            available_ids.append(str(i))
            else:
                # Fallback if no coords
                available_ids = [str(i) for i in range(len(visited_targets) - 1)]

            if available_ids:
                id_list_str = ", ".join(available_ids)
                action_list_items.append(f"   - backtrack to <waypoint_id> - return to a previous waypoint (Available IDs: {id_list_str})")
                action_desc += ' or "backtrack to <waypoint_id>"'
                prompt = self._build_nav_prompt(
                    use_backtrack_prompt=True,
                    negative_constraints=negative_constraints,
                    action_list_items=action_list_items,
                    action_desc=action_desc,
                    feedback=feedback, memory_context=memory_context,
                )
            else:
                prompt = self._build_nav_prompt(
                    use_backtrack_prompt=False,
                    negative_constraints=negative_constraints,
                    action_list_items=action_list_items,
                    action_desc=action_desc,
                    feedback=feedback, memory_context=memory_context,
                )
        else:
            prompt = self._build_nav_prompt(
                use_backtrack_prompt=False,
                negative_constraints=negative_constraints,
                action_list_items=action_list_items,
                action_desc=action_desc,
                feedback=feedback, memory_context=memory_context,
            )

        logger.info(prompt)

        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]

        log_path = None
        if self.debug_logging and episode_id is not None and step is not None:
             import time
             log_path = os.path.join(self.log_dir, str(episode_id), f"step_{step}", f"la_nav_decision_{time.time()}")
             # mirror most recent VA into this step folder if VA wasn't called here
             self._ensure_va_in_step(episode_id, step)

        output_text = self.model.generate(
            messages=messages,
            max_new_tokens=8192,
            temperature=0.7,
            use_la=True,
            log_path=log_path,
        )

        logger.info('LA-response:')
        logger.info(f"{output_text}")
        json_match = re.search(r'\{.*\}', output_text, re.DOTALL)

        retry_count = 0
        max_json_retries = 5
        while not json_match and retry_count < max_json_retries:
            output_text = self.model.generate(
                messages=messages,
                max_new_tokens=8192,
                temperature=0.7,
                use_la=True,
                log_path=log_path,
            )
            logger.info('Retried.')
            json_match = re.search(r'\{.*\}', output_text, re.DOTALL)
            retry_count += 1

        if retry_count >= max_json_retries and not json_match:
             logger.error("Failed to get valid JSON response after max retries")
             return {
                'action': 'NAVIGATE',
                'direction': 'forward',
                'progress_analysis': 'Failed to parse JSON',
                'reasoning': 'Max retries reached'
             }

        if json_match:
            try:
                response_data = json.loads(json_match.group())
            except:
                response_data = {}
            
            if self.use_todo_list:
                # New diff-based mechanism: apply todo_updates if present
                if 'todo_updates' in response_data and response_data['todo_updates']:
                    self._apply_todo_updates(response_data['todo_updates'])
                    logger.info(f"Applied TODO updates. Current list: {self.todo_list}")
                # Legacy fallback: support old 'updated_todo_list' field (full markdown rewrite)
                elif not self.freeze_todo and 'updated_todo_list' in response_data:
                    legacy = response_data['updated_todo_list']
                    if isinstance(legacy, list):
                        legacy = "\n".join(legacy)
                    if isinstance(self.todo_list, list) and isinstance(legacy, str):
                        # Old format received but we have new structured - ignore
                        logger.info("Ignoring legacy updated_todo_list field (using structured format)")
                    else:
                        self.todo_list = legacy
                        logger.info(f"Updated TODO List (legacy): {legacy}")

            action = response_data.get('action', 'navigate to forward')
            progress_analysis = response_data.get('progress_analysis', '')
            # Two-stage reasoning fields: reasoning_todo (for todo updates) and
            # reasoning_action (for the chosen action). Fall back to legacy 'reasoning'
            # if either is missing.
            legacy_reasoning = response_data.get('reasoning', '')
            self.reasoning_todo = response_data.get('reasoning_todo', legacy_reasoning)
            reasoning = response_data.get('reasoning_action', legacy_reasoning)
            self.stair = response_data.get('stair', False)

            if self.stair:
                logger.info(f"DEBUG: LA Model detected stairs: {self.stair}")
            stop_signal = response_data.get('stop', False)
            action = action.lower()

            if action == 'stop' or 'stop' in action.split():
                 stop_signal = True
                 if action == 'stop':
                     action = 'navigate to forward'

            # The LA's stop=true is trusted unconditionally; the only remaining
            # gate is the double-check STOP LLM pass below (visual verification
            # that the target is actually reached).

            if action.startswith('backtrack to'):
                waypoint_id = action.split('backtrack to ')[-1].strip()
                if waypoint_id.startswith('waypoint'):
                    waypoint_id = waypoint_id.split('waypoint')[-1].strip()
                try:
                    waypoint_id = int(waypoint_id)
                    return {
                        'action': 'BACKTRACK',
                        'waypoint': waypoint_id,
                        'progress_analysis': progress_analysis,
                        'reasoning': reasoning
                    }
                except:
                    pass  # parse failure falls through to direction parsing below

            if 'forward' in action:
                direction = 'forward'
            elif 'left' in action:
                direction = 'left'
            elif 'right' in action:
                direction = 'right'
            elif 'behind' in action:
                direction = 'behind'
            else:
                direction = 'forward'

            return {
                'action': 'NAVIGATE',
                'direction': direction,
                'progress_analysis': progress_analysis,
                'reasoning': reasoning,
                'stop_signal': stop_signal
            }

        return {
            'action': 'NAVIGATE',
            'direction': 'forward',
            'progress_analysis': 'Unable to analyze due to parsing error',
            'reasoning': 'Fallback to forward navigation'
        }

    def generate_todo_list(self, instruction: str, initial_views: List[Dict] = None,
                           episode_id=None, step=None):
        """
        Generate initial TODO list as a structured list of dicts.
        Each item: {"content": str, "status": "pending"|"in_progress"|"completed", "result": str}
        """
        if not self.use_todo_list:
            self.todo_list = None
            self._ensure_last_object(instruction, initial_views, episode_id=episode_id, step=step)
            return

        # For VLN, merge TODO generation and last-object extraction into one LA call.
        # For other task types, last_object is not used (see _ensure_last_object).
        if self.task_type == "VLN" and hasattr(self.P, "LA_PROMPT_TODO_AND_LAST_OBJECT"):
            prompt_text = self.P.LA_PROMPT_TODO_AND_LAST_OBJECT.format(instruction=instruction)
            logger.info("Generating initial TODO list + last object (merged)...")
            log_purpose = "la_todo_and_last_object"
        else:
            prompt_text = self.P.LA_PROMPT_TODO_GENERATOR.format(instruction=instruction)
            logger.info("Generating initial TODO list...")
            log_purpose = "la_todo_generator"
        logger.info(prompt_text)

        content = [{"type": "text", "text": prompt_text}]
        if initial_views:
            content.extend(initial_views)

        messages = [{"role": "user", "content": content}]

        log_path = None
        if self.debug_logging and episode_id is not None:
            import time
            log_path = os.path.join(self.log_dir, str(episode_id),
                                    f"step_{step if step is not None else 0}",
                                    f"{log_purpose}_{time.time()}")

        output_text = self.model.generate(
            messages=messages,
            max_new_tokens=4096,
            temperature=0.7,
            use_la=True,
            log_path=log_path,
        )

        logger.info('TODO+LastObject Output:' if self.task_type == "VLN" else 'TODO List Output:')
        logger.info("%s", output_text)

        # Parse JSON TODO list (also picks up last_object if present)
        self.todo_list = self._parse_todo_json(output_text, instruction)
        logger.info(f"Parsed TODO list ({len(self.todo_list)} items): {self.todo_list}")

        if self.task_type == "VLN":
            import re as _re, json as _json
            m = _re.search(r'\{[\s\S]*\}', output_text)
            if m:
                try:
                    data = _json.loads(m.group())
                    lo = data.get("last_object", "")
                    if isinstance(lo, str) and lo.strip():
                        self.last_object = lo.strip()
                        logger.info(f"Last Object (merged): {self.last_object}")
                except Exception as e:
                    logger.warning(f"Failed to parse last_object from merged output: {e}")

        # Fallback: if last_object still empty (parse failed or non-VLN), call separate API
        self._ensure_last_object(instruction, initial_views, episode_id=episode_id, step=step)

    def _parse_todo_json(self, text: str, instruction: str) -> List[Dict]:
        """Parse JSON TODO list from LA output. Fallback to single-item list if parse fails."""
        import json as _json
        import re as _re
        m = _re.search(r'\{[\s\S]*\}', text)
        if not m:
            logger.warning(f"Failed to parse TODO JSON, using fallback. Raw: {text[:200]}")
            return [{"content": f"Find {instruction}", "status": "pending", "result": ""}]
        try:
            data = _json.loads(m.group())
            todos = data.get("todos", [])
            if not isinstance(todos, list) or not todos:
                return [{"content": f"Find {instruction}", "status": "pending", "result": ""}]
            parsed = []
            for t in todos:
                if isinstance(t, dict) and "content" in t:
                    parsed.append({
                        "content": str(t["content"]),
                        "status": t.get("status", "pending") if t.get("status") in ("pending", "completed") else "pending",
                        "result": str(t.get("result", "")),
                    })
            if not parsed:
                return [{"content": f"Find {instruction}", "status": "pending", "result": ""}]
            return parsed
        except Exception as e:
            logger.warning(f"TODO JSON parse error: {e}. Raw: {text[:200]}")
            return [{"content": f"Find {instruction}", "status": "pending", "result": ""}]

    def _format_todo_for_prompt(self) -> str:
        """Render structured TODO as a compact text block for prompts."""
        if not self.todo_list:
            return "(empty)"
        if isinstance(self.todo_list, str):
            # Legacy format: already a string
            return self.todo_list
        lines = []
        for i, t in enumerate(self.todo_list):
            status = t.get("status", "pending")
            content = t.get("content", "")
            result = t.get("result", "")
            if status == "completed" and result:
                lines.append(f"[{i}] ({status})  {content}  => {result}")
            else:
                lines.append(f"[{i}] ({status})  {content}")
        return "\n".join(lines)

    def _apply_todo_updates(self, updates) -> None:
        """Apply incremental updates (diff) to self.todo_list. Silently skip invalid ops."""
        if not updates or not isinstance(updates, list):
            return
        if not isinstance(self.todo_list, list):
            # Legacy string TODO, skip updates
            return
        # Only two statuses — "pending" and "completed". No in_progress.
        VALID_STATUS = ("pending", "completed")
        for u in updates:
            if not isinstance(u, dict):
                continue
            op = u.get("op", "update")
            if self.freeze_todo and op != "update":
                logger.info(f"Frozen TODO: ignored {op} at index {u.get('index')}")
                continue
            try:
                if op == "update":
                    idx = u.get("index")
                    if not isinstance(idx, int) or idx < 0 or idx >= len(self.todo_list):
                        continue
                    if self.freeze_todo and type(idx) is not int:
                        continue
                    new_status = u.get("status")
                    new_result = u.get("result")
                    if self.freeze_todo:
                        if new_status not in (None, "pending", "completed"):
                            continue
                        if new_result is not None and not isinstance(new_result, str):
                            continue
                        if new_status == "pending" and new_result is None:
                            new_result = ""
                        if (new_status or self.todo_list[idx].get("status")) == "completed":
                            if not (new_result or "").strip():
                                continue
                    if new_status in VALID_STATUS:
                        # Discipline: marking "completed" without a result is rolled
                        # back to "pending" — force LA to back up the claim with an
                        # observation, or it won't count as done.
                        if new_status == "completed" and (new_result is None or not str(new_result).strip()):
                            logger.info(f"TODO idx={idx} completion lacks result; rolled back to pending")
                            new_status = "pending"
                        self.todo_list[idx]["status"] = new_status
                    if new_result is not None:
                        self.todo_list[idx]["result"] = str(new_result)
                elif op == "rewrite":
                    # Allow LA to refine a pending item's content. Blocked on completed.
                    idx = u.get("index")
                    if not isinstance(idx, int) or idx < 0 or idx >= len(self.todo_list):
                        continue
                    if self.todo_list[idx].get("status") == "completed":
                        logger.info(f"TODO idx={idx} rewrite skipped (already completed)")
                        continue
                    if "content" in u and str(u["content"]).strip():
                        self.todo_list[idx]["content"] = str(u["content"])
                    if "status" in u and u["status"] == "pending":
                        self.todo_list[idx]["status"] = "pending"  # no-op but explicit
                    if "result" in u:
                        self.todo_list[idx]["result"] = str(u["result"])
                elif op in ("add", "insert"):
                    # Unified: append by default, or insert at `index` if provided.
                    if "content" not in u:
                        continue
                    new_item = {
                        "content": str(u["content"]),
                        "status": u.get("status") if u.get("status") in VALID_STATUS else "pending",
                        "result": str(u.get("result", "")),
                    }
                    idx = u.get("index")
                    if isinstance(idx, int):
                        idx = max(0, min(idx, len(self.todo_list)))
                        self.todo_list.insert(idx, new_item)
                    else:
                        self.todo_list.append(new_item)
                elif op == "remove":
                    idx = u.get("index")
                    if isinstance(idx, int) and 0 <= idx < len(self.todo_list):
                        self.todo_list.pop(idx)
            except Exception as e:
                logger.warning(f"apply_todo_update skipped item {u}: {e}")


    def double_check_stop(self, instruction, panorama_frames, visited_targets, episode_id=None, step=None, history_images=None):
        """
        Double check if the agent should really stop based on 4-directional views.
        Returns: True if should stop, False otherwise.
        """
        # return True, {}
        # Construct current views
        current_views = []
        view_definitions = [
            {'angle': 0, 'name': 'forward', 'label': 'Current FORWARD view'},
            {'angle': 90, 'name': 'left', 'label': 'View after turning LEFT'},
            {'angle': 180, 'name': 'behind', 'label': 'View after turning BEHIND'},
            {'angle': 270, 'name': 'right', 'label': 'View after turning RIGHT'}
        ]

        for view in view_definitions:
            angle = view['angle']
            frame_idx = angle // 90
            if frame_idx < len(panorama_frames):
                rgb_image = panorama_frames[frame_idx]['rgb']
                if isinstance(rgb_image, np.ndarray):
                    if rgb_image.dtype != np.uint8:
                        rgb_image = (rgb_image * 255).astype(np.uint8)
                    img = Image.fromarray(rgb_image)
                else:
                    img = rgb_image
                current_views.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{self.img_to_base64(img)}"}})
                current_views.append({"type": "text", "text": view['label']})

        history_content = memory.history(self, visited_targets, history_images)

        # Construct prompt
        parts = STOP_CHECK_PROMPT.split("{current_views}")
        part1 = parts[0].format(instruction=instruction, target=self.last_object)
        rest = parts[1]
        
        content = [{"type": "text", "text": part1}]
        content.extend(current_views)
        content.append({"type": "text", "text": rest})

        messages = [{"role": "user", "content": content}]
        
        logger.info("Double-checking stop decision...")
        
        log_path = None
        if self.debug_logging and episode_id is not None and step is not None:
            import time
            log_path = os.path.join(self.log_dir, str(episode_id), f"step_{step}", f"la_double_check_{time.time()}")

        # Call LLM
        output_text = self.model.generate(
            messages=messages,
            max_new_tokens=8192,
            temperature=0.7, # Low temperature for decision
            use_la=True,  # Use gemini-2.5-pro
            log_path=log_path
        )
        
        logger.info('Double-check response:')
        logger.info(f"{output_text}")
        
        # Parse response
        import json
        import re
        json_match = re.search(r'\{.*\}', output_text, re.DOTALL)
        
        if json_match:
            try:
                response_data = json.loads(json_match.group())
                decision = response_data.get('decision', 'CONTINUE').upper()
                return decision == 'STOP', response_data
            except:
                logger.warning("Failed to parse double-check response JSON")
                return False, {}
        
        return False, {}

    def replan_at_backtrack(self, instruction, visited_targets_up_to_backtrack, failed_path, episode_id=None, step=None, history_images=None):
        """
        Re-plan navigation from a backtrack point.
        """
        # 1. Construct History (up to backtrack point)
        history_content, failed_path_content = memory.replan(
            self, visited_targets_up_to_backtrack, failed_path, history_images)

        # 3. Construct Backtrack Point Views (Current Views) and Action List
        backtrack_point = visited_targets_up_to_backtrack[-1]
        panorama_frames = backtrack_point['panorama_frames']
        
        current_views = []
        view_definitions = [
            {'angle': 0, 'name': 'forward', 'label': 'Current FORWARD view:'},
            {'angle': 90, 'name': 'left', 'label': 'View after turning LEFT:'},
            {'angle': 180, 'name': 'behind', 'label': 'View after turning BEHIND:'},
            {'angle': 270, 'name': 'right', 'label': 'View after turning RIGHT:'}
        ]
        
        # Calculate blocked directions for backtrack point
        blocked_directions = self._check_blocked_directions(panorama_frames)
        
        # Generate Action List
        candidate_directions = ['forward', 'left', 'right', 'behind']
        valid_directions = [d for d in candidate_directions if d not in blocked_directions]
        
        # Fallback if all blocked
        if not valid_directions:
            if 'behind' in candidate_directions: valid_directions.append('behind')
            elif 'forward' in candidate_directions: valid_directions.append('forward')

        action_list_items = []
        action_desc_parts = []
        
        for direction in valid_directions:
            if direction == 'forward':
                action_list_items.append("   - navigate to forward - continue straight ahead")
            elif direction == 'left':
                action_list_items.append("   - navigate to left - turn left and go forward")
            elif direction == 'right':
                action_list_items.append("   - navigate to right - turn right and go forward")
            elif direction == 'behind':
                action_list_items.append("   - navigate to behind - turn around and go forward")
            
            action_desc_parts.append("navigate to " + direction)
            
        action_list_str = "\n".join(action_list_items)
        action_desc_str = "|".join(action_desc_parts)

        # Build current views for prompt
        num_frames = len(panorama_frames)
        for view in view_definitions:
            angle = view['angle']
            if num_frames > 0:
                frame_idx = int((angle / 360.0) * num_frames) % num_frames
            else:
                frame_idx = 0

            if frame_idx < len(panorama_frames):
                rgb_image = panorama_frames[frame_idx]['rgb']
                if isinstance(rgb_image, np.ndarray):
                    if rgb_image.dtype != np.uint8:
                        rgb_image = (rgb_image * 255).astype(np.uint8)
                    img = Image.fromarray(rgb_image)
                else:
                    img = rgb_image
                current_views.append({"type": "text", "text": view['label']})
                current_views.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{self.img_to_base64(img)}"}})

        # 4. Construct Prompt
        backtrack_point = visited_targets_up_to_backtrack[-1]
        previous_action = backtrack_point.get('direction_decision', 'unknown')

        # Generate negative constraints based on target object
        target_objects = ["chair", "bed", "plant", "toilet", "tv_monitor", "sofa"]
        target = None
        instruction_lower = instruction.lower()
        for obj in target_objects:
            obj_name = obj.replace('_', ' ')
            if obj_name in instruction_lower or obj in instruction_lower:
                target = obj
                break
        
        negative_constraints = ""
        if self.use_negative_constraints:
            if target:
                other_objects = [obj.replace('_', ' ') for obj in target_objects if obj != target]
                negative_constraints = f"- When looking for {target.replace('_', ' ')}, do not confuse it with other objects: {', '.join(other_objects)}."

        prompt = self.P.LA_PROMPT_BACKTRACK_REPLAN.format(
            instruction=instruction,
            action_list=action_list_str,
            action_desc=action_desc_str,
            previous_action=previous_action,
            negative_constraints=negative_constraints
        )

        content = [{"type": "text", "text": "Navigation History:"}]
        content.extend(history_content)
        content.append({"type": "text", "text": "\nPrevious Trajectory (Path taken from here):"})
        content.extend(failed_path_content)
        content.append({"type": "text", "text": "\nCurrent 4-directional views at Backtrack Waypoint:"})
        content.extend(current_views)
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]

        logger.info("Replanning at backtrack point...")
        
        log_path = None
        if self.debug_logging and episode_id is not None and step is not None:
             import time
             log_path = os.path.join(self.log_dir, str(episode_id), f"step_{step}", f"la_replan_{time.time()}")

        output_text = self.model.generate(
            messages=messages,
            max_new_tokens=2048,
            temperature=0.7,
            use_la=True,
            log_path=log_path,
        )
        
        logger.info(f"Replan Output: {output_text}")
        
        # Parse JSON
        import json
        import re
        json_match = re.search(r'\{.*\}', output_text, re.DOTALL)
        if json_match:
            try:
                response = json.loads(json_match.group())
                self.stair = response.get('stair', False) # Update stair status
                
                # Handle stop signal
                stop_signal = response.get('stop', False)
                action = response.get('action', 'navigate to forward').lower()
                
                if action == 'stop' or 'stop' in action.split():
                    stop_signal = True
                    if action == 'stop':
                        action = 'navigate to forward'
                
                response['stop_signal'] = stop_signal
                response['action'] = action
                
                if 'left' in action: return 'left', response
                if 'right' in action: return 'right', response
                if 'behind' in action: return 'behind', response
                return 'forward', response
            except:
                pass
        
        return 'forward', {}

    def query_llm_oracle(self, panorama_frames, instruction):
        """EQA Oracle: answer the EQA question from 4 panorama views at the destination.

        Only invoked when task_type == 'EQA'.
        """
        content = [{
            'type': 'text',
            'text': self.P.ORACLE_SYSTEM_PROMPT.format(instruction=instruction),
        }]

        try:
            content.append({"type": "text", "text": "--- DESTINATION PANORAMA (Current Surroundings) ---"})
            view_definitions = [
                {'angle': 0, 'label': 'View 1: Forward'}, {'angle': 90, 'label': 'View 2: Left'},
                {'angle': 180, 'label': 'View 3: Behind'}, {'angle': 270, 'label': 'View 4: Right'}
            ]
            num_frames = len(panorama_frames)
            for view in view_definitions:
                frame_idx = int((view['angle'] / 360.0) * num_frames) % num_frames if num_frames > 0 else 0
                if frame_idx < len(panorama_frames):
                    raw = panorama_frames[frame_idx]['rgb']
                    img = Image.fromarray(raw) if isinstance(raw, np.ndarray) else raw
                    content.append({"type": "image_url", 'image_url': {'url': f"data:image/png;base64,{self.img_to_base64(img)}"}})
                    content.append({"type": "text", "text": view['label']})

            prompt = self.P.EQA_QA_PROMPT.format(instruction=instruction)
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]

            output_text = self.model.generate(
                messages=messages,
                max_new_tokens=1024,
                temperature=0.7,
                use_la=True,
            )
            logger.info(f"Oracle QA Output: {output_text}")

            json_match = re.search(r'\{.*\}', output_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group()).get('answer', 'null')

        except Exception as e:
            logger.error(f"Error in oracle QA: {e}")

        return "null"
