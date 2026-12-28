"""Visual grounding and target selection."""
import os
from typing import List, Dict

import numpy as np
from PIL import Image
from habitat import logger


class VisionActions:
    def _ensure_va_in_step(self, episode_id, step):
        """Ensure step_<step>/ has a VA save. If VA wasn't called this step, copy
        the last VA save dir as `va_query_cached_<ts>/`."""
        if not self.debug_logging or episode_id is None or step is None:
            return
        if not self.last_va_log_dir or not os.path.isdir(self.last_va_log_dir):
            return
        try:
            import glob, shutil, time
            step_dir = os.path.join(self.log_dir, str(episode_id), f"step_{step}")
            existing = glob.glob(os.path.join(step_dir, 'va_query_*'))
            if existing:
                return
            os.makedirs(step_dir, exist_ok=True)
            dst = os.path.join(step_dir, f"va_query_cached_{time.time()}")
            shutil.copytree(self.last_va_log_dir, dst)
        except Exception as e:
            logger.warning(f'failed to mirror VA into step_{step}: {e}')

    def query_llm(self,
                  instruction: str,
                  visited_targets: List[Dict[str, str]],
                  rgb_image: np.ndarray,
                  depth_image: np.ndarray,
                  width: int,
                  height: int,
                  current_step: int,
                  progress_analysis: str = None,
                  planned_action: str = 'NAVIGATE',
                  episode_id=None):
        try:
            if isinstance(rgb_image, np.ndarray):
                if rgb_image.dtype != np.uint8:
                    rgb_image = (rgb_image * 255).astype(np.uint8)
                img = Image.fromarray(rgb_image)
            else:
                img = rgb_image

            if isinstance(depth_image, np.ndarray):
                if depth_image.dtype != np.uint8:
                    depth_image = (depth_image * 255).astype(np.uint8)
                if depth_image.ndim == 3 and depth_image.shape[2] == 1:
                    depth_image = np.squeeze(depth_image, axis=2)
                depth_img = Image.fromarray(depth_image)
            else:
                depth_img = depth_image

            content = [{
                'type': 'text',
                'text': self.P.ROBOT_NAVIGATION_SYSTEM_PROMPT,
            }]

            img_base64 = self.img_to_base64(img)
            depth_base64 = self.img_to_base64(depth_img)

            content.append({"type": "image_url", 'image_url': {'url': f"data:image/png;base64,{img_base64}"}})
            content.append({"type": "image_url", 'image_url': {'url': f"data:image/png;base64,{depth_base64}"}})

            progress_info = ""
            if progress_analysis:
                progress_info = f"\nProgress Analysis from Navigation Decision: {progress_analysis}\n"
            
            # Re-generate negative constraints logic as it is local variable in navigate_or_backtrack
            # We need to extract it again or pass it. 
            # Since this method is called independently, we re-extract target.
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

            if self.use_todo_list:
                if self.todo_list is None:
                    todo_text = "No TODO list available."
                else:
                    todo_text = self._format_todo_for_prompt()
            else:
                todo_text = "(none)"
            prompt = self.P.VA_PROMPT.format(
                instruction=instruction,
                current_step=current_step,
                width=width,
                height=height,
                todo_list=todo_text,
                progress_info=progress_info,
                planned_action=planned_action,
            )
            logger.info(prompt)
            content.append({
                "type": "text",
                "text": prompt
            })

            messages = [
                {
                    "role": "user",
                    "content": content
                }
            ]

            log_path = None
            if self.debug_logging and episode_id is not None:
                import time, glob, shutil
                step_dir = os.path.join(self.log_dir, str(episode_id), f"step_{current_step}")
                # remove any prior cached VA mirror in this step — a real VA call now happens
                for _stale in glob.glob(os.path.join(step_dir, 'va_query_cached_*')):
                    try:
                        shutil.rmtree(_stale)
                    except Exception:
                        pass
                log_path = os.path.join(step_dir, f"va_query_{time.time()}")
                self.last_va_log_dir = log_path

            # Use the API client to generate response
            output_text = self.model.generate(
                messages=messages,
                max_new_tokens=10240,
                temperature=0,
                log_path=log_path,
                extra_body={"enable_thinking": False}
            )
            logger.info('LLM Output:')
            logger.info("%s", output_text)

            # Try to parse JSON response
            import json
            import re
            json_match = re.search(r'\{.*\}', output_text, re.DOTALL)
            retry_count = 0
            max_json_retries = 5
            while not json_match and retry_count < max_json_retries:
                output_text = self.model.generate(
                    messages=messages,
                    max_new_tokens=4096,
                    temperature=0.0,
                    log_path=log_path,
                    extra_body={"enable_thinking": False}
                )
                logger.info('Retried LLM Output:')
                logger.info("%s", output_text)
                json_match = re.search(r'\{.*\}', output_text, re.DOTALL)
                retry_count += 1

            if retry_count >= max_json_retries and not json_match:
                 logger.error("Failed to get valid JSON response in query_llm after max retries")
                 # Fallback will be handled by exception or check below
                 json_match = None

            if json_match:
                try:
                    response_data = json.loads(json_match.group())
                except:
                    response_data = {}

                # Extract action decision
                action_decision = response_data.get('action', planned_action).upper()

                # Extract bbox_2d in [x1, y1, x2, y2] format
                bbox_2d = response_data.get('bbox_2d', [width // 4, height // 4, 3 * width // 4,
                                                        3 * height // 4])

                # Ensure we have 4 coordinates
                if len(bbox_2d) >= 4:
                    x1, y1, x2, y2 = bbox_2d[:4]
                    x1, y1, x2, y2 = x1 / 1000 * width, y1 / 1000 * height, x2 / 1000 * width, y2 / 1000 * height
                else:
                    # Fallback if bbox_2d is malformed
                    x1, y1, x2, y2 = width // 4, height // 4, 3 * width // 4, 3 * height // 4

                # Convert to x, y, width, height format for internal use
                x = int(x1)
                y = int(y1)
                img_w, img_h = width, height
                width = int(x2 - x1)
                height = int(y2 - y1)

                bbox = {
                    'x': x,
                    'y': y,
                    'width': width,
                    'height': height,
                    'x1': int(x1),
                    'y1': int(y1),
                    'x2': int(x2),
                    'y2': int(y2),
                    'target': response_data.get('target', 'unknown target'),
                    'action': action_decision,
                    'reasoning': response_data.get('reasoning', 'No reasoning provided'),
                    'progress': response_data.get('progress', 'Unknown progress')
                }

                # Ensure bbox is within image bounds
                bbox['x1'] = max(0, min(bbox['x1'], img_w - 1))
                bbox['y1'] = max(0, min(bbox['y1'], img_h - 1))
                bbox['x2'] = max(bbox['x1'] + 1, min(bbox['x2'], img_w))
                bbox['y2'] = max(bbox['y1'] + 1, min(bbox['y2'], img_h))

                # Update x, y, width, height based on bounded coordinates
                bbox['x'] = bbox['x1']
                bbox['y'] = bbox['y1']
                bbox['width'] = bbox['x2'] - bbox['x1']
                bbox['height'] = bbox['y2'] - bbox['y1']

                # Record this target if it's a new navigation target
                if action_decision == 'NAVIGATE' and bbox['target'] != 'unknown target':
                    target_record = {
                        'step': current_step,
                        'description': bbox['target'],
                        'bbox': {
                            'x': bbox['x'],
                            'y': bbox['y'],
                            'width': bbox['width'],
                            'height': bbox['height'],
                            'x1': bbox['x1'],
                            'y1': bbox['y1'],
                            'x2': bbox['x2'],
                            'y2': bbox['y2']
                        },
                        'reasoning': bbox['reasoning']
                        # world_coords is set at waypoint creation, not here.
                    }

                    if visited_targets is not None:
                        visited_targets[-1].update(target_record)

                # Calculate target coordinates for visualization
                if not self.stair:
                    # coords = (int((bbox.get('x1', 0) + bbox.get('x2', 0)) / 2.0), int((bbox.get('y1', 0) + 3 * bbox.get('y2', 0)) / 4.0))
                    coords = (int((bbox.get('x1', 0) + bbox.get('x2', 0)) / 2.0), min(int(bbox.get('y2', 0)), self.visualizer.height - 1))
                else:
                    # Stair navigation
                    # If 'up' (or True for legacy), target top (y1). If 'down', target bottom (y2).
                    if self.stair == 'down':
                        coords = (int((bbox.get('x1', 0) + bbox.get('x2', 0)) / 2.0), int(bbox.get('y2', 0)))
                    else:
                        # Default to 'up' behavior (y1)
                        coords = (int((bbox.get('x1', 0) + bbox.get('x2', 0)) / 2.0), int(bbox.get('y1', 0)))

                # Save RGB image with bounding box annotation
                self.visualizer._save_rgb_with_bbox(rgb_image, bbox, target_coords=coords)

                return bbox
            else:
                logger.info("Failed to parse JSON response, using default")

        except Exception as e:
            logger.info(f"Error in query_llm: {e}")

        # Fallback bbox (center of image)
        x1_fallback = width // 4
        y1_fallback = height // 4
        x2_fallback = 3 * width // 4
        y2_fallback = 3 * height // 4

        fallback_bbox = {
            'x': x1_fallback,
            'y': y1_fallback,
            'width': x2_fallback - x1_fallback,
            'height': y2_fallback - y1_fallback,
            'x1': x1_fallback,
            'y1': y1_fallback,
            'x2': x2_fallback,
            'y2': y2_fallback,
            'target': 'fallback target',
            'action': 'NAVIGATE',
            'reasoning': 'Fallback due to parsing error',
            'progress': 'Unknown due to error'
        }

        # Calculate fallback coords
        if not self.stair:
            coords_fallback = (int((fallback_bbox.get('x1', 0) + fallback_bbox.get('x2', 0)) / 2.0), min(int(fallback_bbox.get('y2', 0)), self.visualizer.height - 1))
        else:
            if self.stair == 'down':
                coords_fallback = (int((fallback_bbox.get('x1', 0) + fallback_bbox.get('x2', 0)) / 2.0), int(fallback_bbox.get('y2', 0)))
            else:
                coords_fallback = (int((fallback_bbox.get('x1', 0) + fallback_bbox.get('x2', 0)) / 2.0), int(fallback_bbox.get('y1', 0)))

        # Save RGB image with fallback bounding box
        self.visualizer._save_rgb_with_bbox(rgb_image, fallback_bbox, target_coords=coords_fallback)

        return fallback_bbox
