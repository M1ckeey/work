"""Episode control loop. Keep the original action queue and loop control together."""
import os
import cv2
import numpy as np
import torch
from PIL import Image
from habitat import logger
from habitat.sims.habitat_simulator.actions import HabitatSimActions

from .memory import continuous
from .ra import RobotActions
from .utils.depth_utils import get_world_xz_from_pixel
from .utils.map_utils import calculate_displacement, collision_check_fmm


class NavigationRuntime(RobotActions):
    def rollout(self):
        """
        Execute a whole episode using bounding box target navigation
        """
        if self.use_navdp:
            self.navdp_agent.reset_env(0)

        obs, full_pose = self._maps_initialization()

        # Check allowed episodes
        if getattr(self, 'allowed_episodes', None) is not None:
             current_ep = self.envs.current_episodes()[0]
             
             # Robust matching for (id, scene_id) to handle path differences
             is_allowed = False
             for allowed_id, allowed_scene_id in self.allowed_episodes:
                 if str(current_ep.episode_id) == allowed_id:
                     # Check Scene match (basename or suffix)
                     # allowed_scene_id is usually relative, current_ep.scene_id is absolute
                     if current_ep.scene_id.endswith(allowed_scene_id) or \
                        os.path.basename(current_ep.scene_id) == os.path.basename(allowed_scene_id):
                         is_allowed = True
                         break
             
             if not is_allowed:
                 ep_info = f"{current_ep.episode_id} ({os.path.basename(current_ep.scene_id)})"
                 logger.info(f"Skipping episode {ep_info} (Not in assignment)")
                 return



        dones = [False] * self.config.NUM_ENVIRONMENTS
        infos = [{}] * self.config.NUM_ENVIRONMENTS


        # --- Initialization ---
        self._action = None
        action_list = []
        going_to_stop = False
        panorama_got = False
        navigate_or_not = False
        collided = 0
        search_destination = False
        current_pose = full_pose[0] if full_pose is not None else None

        self.latest_la_output = {}

        target_map_x, target_map_y = None, None
        is_backtracking = False  # Flag to indicate if current target is a backtrack target
        backtracking_only = False  # True when we first return to an old waypoint before re-deciding.
        current_la_action = 'NAVIGATE'  # Track LA model's decision ('NAVIGATE' or 'STOP')
        waypoint = None

        # New: Track consecutive stop failures
        self.stop_feedback = ""
        self.consecutive_stop_failures = 0

        # Target step tracking: re-navigate if the agent has been pursuing the same
        # target for more than max_steps_to_target steps (timeout escape hatch).
        max_steps_to_target = 15
        target_set_step = None

        full_map = self.mapping_module.get_full_map()
        step = 0
        action_step = 0
        last_step = action_step
        self.stop_trace = None
        if os.getenv("STOP_DIAG") == "1":
            from .stop_trace import StopTrace
            self.stop_trace = StopTrace(self.config.EVAL_CKPT_PATH_DIR, self.current_episode_id)
        while step < self.max_step:
            pos = self.envs.call_at(0,'_env')._sim.get_agent_state().position
            self.pos_list.append(pos)
            if self._action != 1:
                last_step = action_step
            # =================================================================
            # 1. ANALYZE STATE for step N
            #    (consume the result of the previous step's action)
            # =================================================================
            if dones[0]:
                self._calculate_metric(infos, submitted_answer=getattr(self, 'last_submitted_answer', None))
                return
            self.visualizer.instruction = self.instruction
            self.visualizer.destination = self.destination
            self.visualizer._action = self._action

            logger.info(f"\nepisode:{self.current_episode_id}, step:{step}")

            gray_depth = self.visualizer._save_depth(obs[0]['depth'], step, use_colormap=False)

            # Update pose / position.
            last_pose = current_pose
            current_pose = full_pose[0]
            if hasattr(self.topo, "observe_pose"):
                self.topo.observe_pose(current_pose)
            self.current_step = step
            self.visualizer.sync(step, self.current_episode_id)

            position = current_pose[:2] * 100 / self.resolution
            agent_map_x, agent_map_y = int(position[0]), int(position[1])

            # Prepare iplanner trajectory for visualization, if available.
            navdp_traj_list = None
            if getattr(self, 'navdp_traj_global', None) is not None:
                navdp_traj_list = [(pt[0], pt[1]) for pt in self.navdp_traj_global]

            self.visualizer._save_rgb_frame(obs[0], step, self.visited_targets, self.current_episode_id, (target_map_x, target_map_y), todo_list=self.agent._format_todo_for_prompt() if self.agent.use_todo_list else None, la_output=self.latest_la_output, navdp_traj=navdp_traj_list)

            # Save continuous history images
            continuous.record(self, step, obs)
            if self.topo is not None and step % self.history_interval == 0:
                self.topo.record(step, obs[0]["rgb"])

            # =================================================================
            # 2. PLAN/DECIDE for step N (4-step navigation cycle):
            #    Step 1: no target  -> spin to collect panorama
            #    Step 2: panorama done -> query LLM for the next target
            #    Step 3: have target -> navigate toward it
            #    Step 4: target reached or timed out -> reset and go back to Step 1
            # =================================================================

            # High-level decisions only happen when action_list is empty.
            if not action_list:
                # Target timeout check.
                if target_map_x is not None and target_map_y is not None and target_set_step is not None:
                    steps_since_target_set = step - target_set_step
                    if steps_since_target_set >= max_steps_to_target:
                        if backtracking_only:
                            logger.info("Backtrack-only return timed out, resetting navigation state.")

                        if len(self.visited_targets) > 0:
                            self.visited_targets.pop()

                        # Step 4: reset state, prepare to restart.
                        panorama_got = False
                        navigate_or_not = False
                        target_map_x, target_map_y = None, None
                        target_set_step = None
                        backtracking_only = False

                # Distance-to-target check.
                if target_map_x is not None and target_map_y is not None:
                    distance_to_target = np.sqrt((target_map_x - agent_map_x) ** 2 + (target_map_y - agent_map_y) ** 2)

                    # Determine threshold based on navigation type
                    # For backtracking, use same threshold as normal nav (or specific if needed)
                    # User requested: Normal 0.75m, Backtrack 0.75m. So just use self.target_reached_threshold (which is 0.75m)
                    current_threshold = self.target_reached_threshold

                    if distance_to_target < current_threshold:
                        if backtracking_only:
                            logger.info("Reached backtrack waypoint. Returning to normal decision flow.")

                        # Deduplicate waypoints that ended up too close to the just-reached one.
                        if len(self.visited_targets) > 0:
                            dist_calc = lambda target: np.sqrt(
                                (target['world_coords'][0] - self.visited_targets[-1]['world_coords'][0]) ** 2 + (
                                            target['world_coords'][1] - self.visited_targets[-1]['world_coords'][
                                        1]) ** 2) if 'world_coords' in target else float('inf')
                            for target in self.visited_targets[:-1]:
                                if dist_calc(target) < self.target_reached_threshold:
                                    self.visited_targets.pop()
                                    break

                        # Step 4: reset state, prepare for next target.
                        panorama_got = False
                        navigate_or_not = False
                        target_map_x, target_map_y = None, None
                        target_set_step = None
                        is_backtracking = False
                        backtracking_only = False
                        current_la_action = 'NAVIGATE'

                # Step 1: no target and not spinning yet -> spin to collect panorama and decide direction.
                if target_map_x is None and not panorama_got and going_to_stop:
                    # Double-check stop: acquire a fresh panorama and verify with the LA model.
                    panorama_frames = self.get_panorama(obs[0], step)
                    step += 12 # get_panorama takes 12 steps
                    
                    if 'episode_finished' in panorama_frames:
                        break
                        
                    should_stop, stop_response = self.agent.double_check_stop(self.instruction, panorama_frames, self.visited_targets, episode_id=self.current_episode_id, step=step, history_images=self.history_images)
                    self.latest_la_output = stop_response
                    if self.stop_trace:
                        self.stop_trace.event("verify", step, accepted=bool(should_stop),
                                              parsed=bool(stop_response and "decision" in stop_response),
                                              waypoint=len(self.visited_targets)-1)
                    
                    if should_stop:
                        action_list.append(0)  # STOP action
                        self.consecutive_stop_failures = 0 # Success
                        if self.task_type == "EQA":
                            # EQA: STOP doesn't terminate the episode in habitat
                            # (ANSWER is a separate action). Oracle-QA once, mark
                            # done, let the post-step block exit the rollout.
                            try:
                                self.last_submitted_answer = self.agent.query_llm_oracle(panorama_frames, self.instruction)
                            except Exception as e:
                                logger.error(f"EQA oracle failed: {e}")
                                self.last_submitted_answer = None
                            self._eqa_done_requested = True
                    else:
                        going_to_stop = False
                        navigate_or_not = False
                        panorama_got = False # Ensure we re-enter Step 1 logic properly
                        current_la_action = 'NAVIGATE' # Ensure we default back to navigate
                        
                        # Handle rejection feedback
                        self.consecutive_stop_failures += 1
                        self.stop_feedback = f"System: Your previous decision to STOP was rejected by the double-check mechanism because the target was not clearly visible or not close enough (Failure count: {self.consecutive_stop_failures}). Please navigate closer to the target or verify your position."
                        
                        if self.consecutive_stop_failures >= 3:
                            logger.info(f"Forcing STOP after {self.consecutive_stop_failures} consecutive double-check rejections.")
                            if self.stop_trace:
                                self.stop_trace.event("forced", step)
                            action_list.append(0) # STOP action
                            # Reset flags to prevent loop
                            self.stop_feedback = ""
                            self.consecutive_stop_failures = 0
                            if self.task_type == "EQA":
                                try:
                                    self.last_submitted_answer = self.agent.query_llm_oracle(panorama_frames, self.instruction)
                                except Exception as e:
                                    logger.error(f"EQA oracle failed: {e}")
                                    self.last_submitted_answer = None
                                self._eqa_done_requested = True
                        
                elif target_map_x is None and not navigate_or_not:
                    # Step 1: collect panorama and decide direction.
                    observation_step = step
                    current_rgb = obs[0]['rgb'].copy()

                    panorama_frames = self.get_panorama(obs[0], step)
                    step += 12 # get_panorama takes 12 steps

                    if 'episode_finished' in panorama_frames:
                        break

                    # Create a new waypoint anchored at the current map position.
                    waypoint_id = len(self.visited_targets)
                    self.visited_targets.append({
                        'step': step,
                        'init_image': Image.fromarray(current_rgb) if isinstance(current_rgb,
                                                                                 np.ndarray) else current_rgb,
                        'panorama_frames': panorama_frames,
                        'world_coords': (agent_map_x, agent_map_y),
                        'full_pose': current_pose  # full (x, y, heading)
                    })
                    self.total_waypoints += 1

                    self.visualizer._save_waypoint_panorama_rgb(panorama_frames, waypoint_id, step)

                    # Combine stop feedback and todo verification feedback
                    combined_feedback = self.stop_feedback
                    todo_feedback = getattr(self.agent, 'todo_verification_feedback', "")
                    if todo_feedback:
                        combined_feedback = (combined_feedback + "\n" + todo_feedback).strip()
                        # Consume the feedback (don't repeat it forever)
                        self.agent.todo_verification_feedback = ""

                    if self.topo is not None:
                        if hasattr(self.topo, "folder"):
                            root = os.getenv("TOPOBEV_EXPORT")
                            if root:
                                self.topo.folder = os.path.join(root, str(self.current_episode_id))
                        if getattr(self.topo, "recent_frames", 0):
                            self.visited_targets[-1]["observation_step"] = observation_step
                        self.topo.arrive(self.visited_targets)
                    decision = self.agent.navigate_or_backtrack(
                        instruction=self.instruction,
                        visited_targets=self.visited_targets,
                        feedback=combined_feedback,
                        episode_id=self.current_episode_id,
                        step=step,
                        history_images=self.history_images if self.use_continuous_history else self.topo
                    )
                    self.latest_la_output = decision
                    if hasattr(self.topo, "stamp"):
                        self.topo.stamp(self.agent, self.visited_targets[-1])
                    if self.stop_trace:
                        self.stop_trace.event("decision", step, action=decision.get("action"),
                                              stop_signal=bool(decision.get("stop_signal", False)),
                                              waypoint=len(self.visited_targets)-1)

                    # If LA decides to NAVIGATE (and not STOP), clear the feedback
                    if decision.get('action') == 'NAVIGATE' or decision.get('action') == 'BACKTRACK':
                        self.stop_feedback = ""
                        # If we had stop failures but now LA decided to move, we can reset the counter
                        # self.consecutive_stop_failures = 0 # Optional: reset or keep counting? Reset seems fair.
                        if decision.get('action') == 'NAVIGATE':
                             # Only reset if it's a new navigation decision, backtrack might still be "stuck" logic
                             pass

                    if decision.get('action') == 'STOP':
                        current_la_action = 'STOP'

                    if decision.get('action', 'NAVIGATE') == 'BACKTRACK':
                        self.total_backtracks += 1
                        target_waypoint_id = decision.get('waypoint', 0)
                        if isinstance(target_waypoint_id, int) and target_waypoint_id < len(self.visited_targets) - 1:
                            visited_targets_up_to_backtrack = self.visited_targets[:target_waypoint_id + 1]
                            failed_path = self.visited_targets[target_waypoint_id + 1:]
                            backtrack_point = visited_targets_up_to_backtrack[-1]

                            if self.agent.backtrack_second_chance:
                                logger.info(f"Initiating Backtrack Re-planning to Waypoint {target_waypoint_id}")

                                # 2. Replan
                                new_direction, replan_response = self.agent.replan_at_backtrack(
                                    self.instruction,
                                    visited_targets_up_to_backtrack,
                                    failed_path,
                                    episode_id=self.current_episode_id,
                                    step=step,
                                    history_images=self.history_images if self.use_continuous_history else None
                                )
                                self.latest_la_output = replan_response
                                logger.info(f"Re-planned direction: {new_direction}")

                                # 3. Get corresponding image from backtrack point
                                panorama_frames = backtrack_point['panorama_frames']
                                direction_map = {'forward': 0, 'left': 90, 'behind': 180, 'right': 270}
                                target_angle = direction_map.get(new_direction, 0)
                                frame_idx = target_angle // 90

                                if frame_idx < len(panorama_frames):
                                    # 4. Get BBox from VA model
                                    dir_rgb = panorama_frames[frame_idx]['rgb']
                                    dir_depth = panorama_frames[frame_idx]['depth']

                                    bbox = self.agent.query_llm(
                                        instruction=self.instruction,
                                        visited_targets=visited_targets_up_to_backtrack,
                                        rgb_image=dir_rgb,
                                        depth_image=dir_depth,
                                        width=self.width,
                                        height=self.height,
                                        current_step=self.current_step,
                                        progress_analysis="Backtracking and Replanning",
                                        episode_id=self.current_episode_id
                                    )

                                    bbox_save_path = os.path.join(self.save_dir, str(self.current_episode_id), f'bbox_step{step}.png')
                                    os.makedirs(os.path.dirname(bbox_save_path), exist_ok=True)

                                    d_img = dir_depth
                                    if len(d_img.shape) == 3:
                                        d_img = d_img[:, :, 0]

                                    dummy_depth = np.expand_dims(d_img, axis=2) # (H,W,1)
                                    processed_depth = self._preprocess_depth(dummy_depth, 0.1, 5.0) / 100.0

                                    if not self.agent.stair:
                                        coords = (int((bbox.get('x1', 0) + bbox.get('x2', 0)) / 2.0), min(int(bbox.get('y2', 0)), self.height - 1))
                                    else:
                                        coords = (int((bbox.get('x1', 0) + bbox.get('x2', 0)) / 2.0), int(bbox.get('y1', 0)))

                                    base_pose = backtrack_point.get('full_pose')
                                    if base_pose is None:
                                        target_map_x, target_map_y = backtrack_point['world_coords']
                                    else:
                                        frame_angle = panorama_frames[frame_idx]['angle']

                                        if isinstance(base_pose, torch.Tensor):
                                            view_pose = base_pose.clone().cpu().numpy()
                                        else:
                                            view_pose = base_pose.copy()

                                        if view_pose.ndim == 2:
                                            view_pose = view_pose[0]

                                        view_pose[2] += frame_angle
                                        view_pose[2] = view_pose[2] % 360

                                        target = get_world_xz_from_pixel(
                                            pixel_coords=coords,
                                            depth_image=processed_depth,
                                            full_pose=view_pose,
                                            camera_intrinsics=self._get_camera_intrinsics(),
                                        )

                                        new_target_x = int(target[0] * 100.0 / self.resolution)
                                        new_target_y = int(target[1] * 100.0 / self.resolution)
                                        new_target_x = max(0, min(new_target_x, self.map_shape[0] - 1))
                                        new_target_y = max(0, min(new_target_y, self.map_shape[1] - 1))

                                        target_map_x, target_map_y = new_target_x, new_target_y

                                revisit_waypoint = {
                                    'step': step,
                                    'init_image': backtrack_point['init_image'],
                                    'panorama_frames': backtrack_point['panorama_frames'],
                                    'world_coords': backtrack_point['world_coords'],
                                    'full_pose': backtrack_point['full_pose'],
                                    'is_revisit': True,
                                    'original_waypoint_id': target_waypoint_id,
                                    'backtrack_from_waypoint_id': len(self.visited_targets) - 1
                                }

                                self.visited_targets.append(revisit_waypoint)
                                self.total_waypoints += 1

                                self.visited_targets[-1]['direction_decision'] = new_direction
                                self.visited_targets[-1]['dir_image'] = Image.fromarray(dir_rgb) if isinstance(dir_rgb, np.ndarray) else dir_rgb
                                self.visited_targets[-1]['bbox'] = bbox
                                self.visited_targets[-1]['progress_analysis'] = "Backtracking Re-plan"

                                is_backtracking = False # Treat as new target
                                backtracking_only = False
                            else:
                                logger.info(f"Initiating Backtrack-only return to Waypoint {target_waypoint_id}")
                                if backtrack_point.get('world_coords') is not None:
                                    target_map_x, target_map_y = backtrack_point['world_coords']
                                else:
                                    decision['action'] = 'NAVIGATE'
                                    panorama_got = True
                                    continue

                                revisit_waypoint = {
                                    'step': step,
                                    'init_image': backtrack_point['init_image'],
                                    'panorama_frames': backtrack_point['panorama_frames'],
                                    'world_coords': backtrack_point['world_coords'],
                                    'full_pose': backtrack_point['full_pose'],
                                    'is_revisit': True,
                                    'original_waypoint_id': target_waypoint_id,
                                    'backtrack_from_waypoint_id': len(self.visited_targets) - 1,
                                    'progress_analysis': "Backtracking Only"
                                }

                                self.visited_targets.append(revisit_waypoint)
                                self.total_waypoints += 1
                                is_backtracking = True
                                backtracking_only = True

                            if hasattr(self.topo, "stamp"):
                                self.topo.stamp(self.agent, revisit_waypoint)
                            target_set_step = step

                        else:
                            # logger.info("Invalid waypoint ID for backtrack, continuing with navigation")
                            decision['action'] = 'NAVIGATE'
                        panorama_got = True
                    if decision.get('action', 'NAVIGATE') == 'NAVIGATE':
                        navigate_or_not = True
                        direction = decision.get('direction', 'forward')

                        if decision.get('stop_signal', False):
                            current_la_action = 'STOP'
                        else:
                            current_la_action = 'NAVIGATE'

                        progress_analysis = decision.get('progress_analysis', '')
                        reasoning = decision.get('reasoning', '')

                        self.visited_targets[-1].update({
                            'progress_analysis': progress_analysis,
                            'reasoning': reasoning,
                            'direction_decision': direction
                        })

                        # Pull the panorama frame matching the chosen direction for visualization.
                        direction_map = {'forward': 0, 'left': 90, 'behind': 180, 'right': 270}
                        target_angle = direction_map.get(direction, 0)
                        frame_idx = target_angle // 90

                        if frame_idx < len(panorama_frames):
                            dir_rgb = panorama_frames[frame_idx]['rgb']
                            self.visited_targets[-1]['dir_image'] = Image.fromarray(dir_rgb) if isinstance(dir_rgb,
                                             np.ndarray) else dir_rgb
                            self.visited_targets[-1]['turn_action'] = f"turn {direction}"

                        # Each TURN_* action is 30 deg; chain them to reach the target heading.
                        if direction == 'left':
                            action_list.extend([2] * 3)  # TURN_LEFT 90 deg (3 * 30 deg)
                        elif direction == 'right':
                            action_list.extend([3] * 3)  # TURN_RIGHT 90 deg
                        elif direction == 'behind':
                            action_list.extend([2] * 6)  # TURN_LEFT 180 deg (6 * 30 deg)
                        # forward needs no turn

                        panorama_got = True

                # Step 2: panorama done, no queued actions -> ask the VA for a target bbox.
                elif target_map_x is None and panorama_got and not action_list:
                    progress_analysis = self.visited_targets[-1].get('progress_analysis', '')

                    bbox = self.agent.query_llm(
                        instruction=self.instruction,
                        visited_targets=self.visited_targets,
                        rgb_image=obs[0]['rgb'],
                        depth_image=obs[0]['depth'],
                        width=self.width,
                        height=self.height,
                        current_step=self.current_step,
                        progress_analysis=progress_analysis,
                        planned_action=current_la_action,
                        episode_id=self.current_episode_id
                    )

                    self.visited_targets[-1].update({
                        'description': bbox.get('target', 'unknown target'),
                        'bbox': bbox,
                        'llm_reasoning': bbox.get('reasoning', ''),
                        'llm_progress': bbox.get('progress', '')
                    })

                    # If the current action is STOP, we are approaching the target.
                    # Once we reach this target (in Step 4), we should then trigger the double check.
                    if current_la_action == 'STOP':
                        going_to_stop = True

                    # Convert the VA bbox into a world coordinate target.
                    depth_image = self._preprocess_depth(obs[0]['depth'], 0.1, 5.0) / 100.0
                    if not self.agent.stair:
                        coords = (int((bbox.get('x1', 0) + bbox.get('x2', 0)) / 2.0), min(int(bbox.get('y2', 0)), self.height - 1))
                    else:
                        coords = (int((bbox.get('x1', 0) + bbox.get('x2', 0)) / 2.0), int(bbox.get('y1', 0)))

                    # Pixel coords -> world coords (with retry loop, see body below).
                    while True:
                        target = get_world_xz_from_pixel(
                            pixel_coords=coords,
                            depth_image=depth_image,
                            full_pose=current_pose,
                            camera_intrinsics=self._get_camera_intrinsics(),
                        )
                        new_target_x = int(target[0] * 100.0 / self.resolution)
                        new_target_y = int(target[1] * 100.0 / self.resolution)
                        new_target_x = max(0, min(new_target_x, self.map_shape[0] - 1))
                        new_target_y = max(0, min(new_target_y, self.map_shape[1] - 1))

                        if self.traversable[new_target_y, new_target_x] == 1 or depth_image.max() < 0.1:
                            target_map_x, target_map_y = new_target_x, new_target_y
                            target_set_step = step
                            # logger.info(f"Target set at map coordinates: ({target_map_x}, {target_map_y}) at step {step}")

                            waypoint = np.array([target_map_y, target_map_x])

                            # Controller Selection Logic (Step 2)
                            use_special_controller = False
                            selected_controller = None # 'iplanner', 'navdp'

                            # Determine if we should use a special controller (NavDP/iPlanner)
                            # Logic:
                            # 1. if use_fmm is False -> MUST use special controller (NavDP or iPlanner, whichever is True)
                            # 2. if use_fmm is True -> use special controller ONLY IF (stair is True AND one of them is True)
                            
                            has_special_controller = self.use_navdp or self.use_iplanner
                            
                            if not self.use_fmm:
                                # FMM disabled, must use special controller
                                if self.use_iplanner: selected_controller = 'iplanner'
                                elif self.use_navdp: selected_controller = 'navdp'
                                use_special_controller = True
                            else:
                                # FMM enabled
                                if has_special_controller and self.agent.stair:
                                     # Hybrid mode: Use special controller for stairs
                                     if self.use_iplanner: selected_controller = 'iplanner'
                                     elif self.use_navdp: selected_controller = 'navdp'
                                     use_special_controller = True
                                else:
                                     # Use FMM (Normal case or stairs but no special controller enabled)
                                     use_special_controller = False

                            if use_special_controller:
                                traj_np = None  # Initialize to avoid undefined variable error
                                if selected_controller == 'iplanner':
                                    logger.info(f"DEBUG: Step 2 - Using iPlanner (stair={self.agent.stair})")
                                    # Calculate local goal from target_map_x, target_map_y
                                    # Convert map indices to world meters
                                    tx = target_map_x * self.resolution / 100.0
                                    ty = target_map_y * self.resolution / 100.0
                                
                                    ax = current_pose[0] # x in meters
                                    ay = current_pose[1] # y in meters (z in world)
                                    ah = np.deg2rad(current_pose[2]) # heading in radians (converted from degrees)
                                
                                    # Relative vector in world frame
                                    dx = tx - ax
                                    dy = ty - ay
                                    
                                    # Rotate to robot frame (X-forward, Y-left, Z-up)
                                    x_body = dx * np.cos(ah) + dy * np.sin(ah)   # Forward distance
                                    y_body = -dx * np.sin(ah) + dy * np.cos(ah)  # Left distance
                                    z_body = 0.0                                 # Up distance
                                    
                                    local_goal = torch.tensor([[x_body, y_body, z_body]]).to(self.device)
                                    
                                    # Call iplanner (Force update)
                                    min_d = self.config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.MIN_DEPTH
                                    max_d = self.config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.MAX_DEPTH
                                    depth_meters = min_d + obs[0]['depth'] * (max_d - min_d)
                                    
                                    dep_tensor = torch.from_numpy(depth_meters).to(self.device).unsqueeze(0) # (1, H, W, 1)
                                    keypoints, traj, fear = self.iplanner_agent.step_pointgoal(dep_tensor, local_goal)
                                    traj_np = None  # Fix: initialize to avoid undefined variable
                                    
                                    # Store Global Trajectory
                                    traj_np = traj[0].cpu().numpy()
                                    global_traj = []
                                    for pt in traj_np:
                                        xb, yb, zb = pt
                                        w_dx = xb * np.cos(ah) - yb * np.sin(ah)
                                        w_dy = xb * np.sin(ah) + yb * np.cos(ah)
                                        wx = ax + w_dx
                                        wy = ay + w_dy
                                        global_traj.append([wx, wy, zb])
                                    self.navdp_traj_global = np.array(global_traj)
                                    self.last_iplanner_step = step

                                    if traj_np is not None:  # Check if traj_np is defined
                                        # Visualization (Project traj_np to depth)
                                        if self.visualize:
                                            try:
                                                # Use traj_np (Local Frame)
                                                viz_depth = self.visualizer._save_depth(obs[0]['depth'], step, use_colormap=False)
                                                if viz_depth is not None:
                                                    if len(viz_depth.shape) == 2:
                                                        viz_depth = cv2.cvtColor(viz_depth, cv2.COLOR_GRAY2BGR)
                                                    elif len(viz_depth.shape) == 3 and viz_depth.shape[2] == 1:
                                                        viz_depth = cv2.cvtColor(viz_depth, cv2.COLOR_GRAY2BGR)
                                                    
                                                    intrinsics = self._get_camera_intrinsics()
                                                    fx, fy = intrinsics[0,0], intrinsics[1,1]
                                                    cx, cy = intrinsics[0,2], intrinsics[1,2]
                                                    h, w = viz_depth.shape[:2]
                                                    
                                                    valid_points = []
                                                    for pt in traj_np:
                                                        x, y, z = pt # x=forward, y=left, z=up
                                                        
                                                        xc = -y
                                                        yc = -z 
                                                        zc = x
                                                        
                                                        if x > 0.1:
                                                            u = fx * (-y) / x + cx
                                                            u = int(u)
                                                            v = int(fy * (self.config.MAP.AGENT_HEIGHT - z) / x + cy)
                                                            
                                                            if 0 <= u < w and 0 <= v < h:
                                                                valid_points.append((u, v))

                                                    # Draw lines
                                                    for i in range(len(valid_points)-1):
                                                        cv2.line(viz_depth, valid_points[i], valid_points[i+1], (0, 0, 255), 2) # Red
                                                    for pt in valid_points:
                                                        cv2.circle(viz_depth, pt, 3, (0, 255, 0), -1) # Green
                                                        
                                                    # Save
                                                    episode_dir = os.path.join(self.save_dir, str(self.current_episode_id))
                                                    os.makedirs(episode_dir, exist_ok=True)
                                                    cv2.imwrite(os.path.join(episode_dir, f"navdp_traj_step{step}.png"), viz_depth)
                                            except Exception as e:
                                                logger.info(f"Error visualizing iplanner: {e}")

                                        # Direct Control Action
                                        # Find target point
                                        lookahead_dist = 1.0
                                        target_pt = None
                                        for pt in traj_np:
                                            dist = np.linalg.norm(pt[:2]) # x, y
                                            if dist > lookahead_dist:
                                                target_pt = pt
                                                break
                                        if target_pt is None and len(traj_np) > 0:
                                            target_pt = traj_np[-1]
                                        
                                        action_id = HabitatSimActions.MOVE_FORWARD
                                        if target_pt is not None:
                                            x, y = target_pt[:2]
                                            angle = np.arctan2(y, x) # y is left, x is forward. +angle = left.
                                            # Threshold 15 deg = 0.26 rad
                                            if angle > 0.26:
                                                action_id = HabitatSimActions.TURN_LEFT
                                            elif angle < -0.26:
                                                action_id = HabitatSimActions.TURN_RIGHT
                                            else:
                                                action_id = HabitatSimActions.MOVE_FORWARD
                                        
                                        action_list.append(action_id)
                                        break # Skip FMM
                                elif selected_controller == 'navdp':
                                    # logger.info(f"DEBUG: Step 2 - Using NavDP (stair={self.agent.stair})")
                                    tx = target_map_x * self.resolution / 100.0
                                    ty = target_map_y * self.resolution / 100.0
                                    ax = current_pose[0]
                                    ay = current_pose[1]
                                    ah = np.deg2rad(current_pose[2])
                                    
                                    dx = tx - ax
                                    dy = ty - ay
                                    
                                    x_body = dx * np.cos(ah) + dy * np.sin(ah)
                                    y_body = -dx * np.sin(ah) + dy * np.cos(ah)
                                    z_body = 0.0
                                    
                                    goals = np.array([[x_body, y_body, z_body]])
                                    rgb_img = obs[0]['rgb']
                                    min_d = self.config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.MIN_DEPTH
                                    max_d = self.config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.MAX_DEPTH
                                    depth_meters = min_d + obs[0]['depth'] * (max_d - min_d)
                                    depth_img = depth_meters
                                    
                                    if depth_img.ndim == 2:
                                        depth_img = depth_img[:, :, np.newaxis]
                                    images = rgb_img[np.newaxis, ...]
                                    depths = depth_img[np.newaxis, ...]
                                    
                                    next_point, traj, val, mask = self.navdp_agent.step_pointgoal(goals, images, depths)
                                    
                                    # Visualization
                                    local_traj = next_point[0]
                                    global_traj = []
                                    for pt in local_traj:
                                        lb_x, lb_y = pt[:2]
                                        wx = ax + lb_x * np.cos(ah) - lb_y * np.sin(ah)
                                        wy = ay + lb_x * np.sin(ah) + lb_y * np.cos(ah)
                                        global_traj.append([wx, wy])
                                    self.navdp_traj_global = np.array(global_traj)

                                    x, y = local_traj[0][:2]
                                    angle = np.arctan2(y, x)
                                    if angle > 0.26:
                                        action_id = HabitatSimActions.TURN_LEFT
                                    elif angle < -0.26:
                                        action_id = HabitatSimActions.TURN_RIGHT
                                    else:
                                        action_id = HabitatSimActions.MOVE_FORWARD
                                    
                                    action_list.append(action_id)
                                    break


                            # Emit the first navigation action immediately so the agent doesn't idle.
                            if not use_special_controller and self.use_fmm:
                                # Add Visualization for FMM
                                if self.visualize:
                                    try:
                                        viz_depth = self.visualizer._save_depth(obs[0]['depth'], step, use_colormap=False)
                                        if viz_depth is not None:
                                            if len(viz_depth.shape) == 2:
                                                viz_depth = cv2.cvtColor(viz_depth, cv2.COLOR_GRAY2BGR)
                                            elif len(viz_depth.shape) == 3 and viz_depth.shape[2] == 1:
                                                viz_depth = cv2.cvtColor(viz_depth, cv2.COLOR_GRAY2BGR)
                                            
                                            intrinsics = self._get_camera_intrinsics()
                                            fx, fy = intrinsics[0,0], intrinsics[1,1]
                                            cx, cy = intrinsics[0,2], intrinsics[1,2]
                                            h, w = viz_depth.shape[:2]

                                            # Draw Goal
                                            ax = current_pose[0]
                                            ay = current_pose[1]
                                            ah = np.deg2rad(current_pose[2])
                                            
                                            tx_viz = target_map_x * self.resolution / 100.0
                                            ty_viz = target_map_y * self.resolution / 100.0
                                            dx_viz = tx_viz - ax
                                            dy_viz = ty_viz - ay
                                            gx = dx_viz * np.cos(ah) + dy_viz * np.sin(ah)
                                            gy = -dx_viz * np.sin(ah) + dy_viz * np.cos(ah)
                                            gz = 0.0
                                            
                                            if gx > 0.1:
                                                gu = fx * (-gy) / gx + cx
                                                gv = fy * (self.config.MAP.AGENT_HEIGHT - gz) / gx + cy
                                                gu, gv = int(gu), int(gv)
                                                if 0 <= gu < w and 0 <= gv < h:
                                                    # Draw Yellow Star for Goal
                                                    cv2.drawMarker(viz_depth, (gu, gv), (0, 255, 255), markerType=cv2.MARKER_STAR, markerSize=15, thickness=2)
                                                    cv2.putText(viz_depth, "Goal", (gu + 10, gv), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                                            episode_dir = os.path.join(self.save_dir, str(self.current_episode_id))
                                            os.makedirs(episode_dir, exist_ok=True)
                                            cv2.imwrite(os.path.join(episode_dir, f"navdp_traj_step{step}.png"), viz_depth)
                                    except Exception as e:
                                        logger.info(f"Error in FMM viz: {e}")

                                navigation_action = self.policy._get_action(
                                    current_pose, waypoint, full_map[0], self.traversable,
                                    self.collision_map, step, self.current_episode_id,
                                    self.detected_classes, search_destination
                                )
                                action_list.append(navigation_action)
                            elif not use_special_controller and not self.use_fmm:
                                logger.warning("Step 2 - FMM is disabled and no other planner took over! This should not happen due to init validation.")
                            break
                        depth_image = depth_image - 0.1

                    panorama_got = False  # reset so the next Step 1 re-spins

                # Step 3: have a target and no queued actions -> keep planning toward it.
                elif target_map_x is not None and target_map_y is not None and not action_list:
                    waypoint = np.array([target_map_y, target_map_x])
                    
                    # Controller Selection Logic (Step 3)
                    use_special_controller = False
                    selected_controller = None 
                    
                    has_special_controller = self.use_navdp or self.use_iplanner
                    
                    if not self.use_fmm:
                        if self.use_iplanner: selected_controller = 'iplanner'
                        elif self.use_navdp: selected_controller = 'navdp'
                        use_special_controller = True
                    else:
                        if has_special_controller and self.agent.stair:
                             if self.use_iplanner: selected_controller = 'iplanner'
                             elif self.use_navdp: selected_controller = 'navdp'
                             use_special_controller = True
                        else:
                             use_special_controller = False

                    if selected_controller == 'iplanner':
                        traj_local_np = None
                        
                        ax = current_pose[0]
                        ay = current_pose[1]
                        ah = np.deg2rad(current_pose[2])
                        
                        if step - self.last_iplanner_step >= self.iplanner_update_freq or self.navdp_traj_global is None:
                            # Replan
                            tx = target_map_x * self.resolution / 100.0
                            ty = target_map_y * self.resolution / 100.0
                            
                            dx = tx - ax
                            dy = ty - ay
                            
                            x_body = dx * np.cos(ah) + dy * np.sin(ah)
                            y_body = -dx * np.sin(ah) + dy * np.cos(ah)
                            z_body = 0.0
                            
                            local_goal = torch.tensor([[x_body, y_body, z_body]]).to(self.device)
                            
                            min_d = self.config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.MIN_DEPTH
                            max_d = self.config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.MAX_DEPTH
                            depth_meters = min_d + obs[0]['depth'] * (max_d - min_d)
                            dep_tensor = torch.from_numpy(depth_meters).to(self.device).unsqueeze(0)
                            
                            keypoints, traj, fear = self.iplanner_agent.step_pointgoal(dep_tensor, local_goal)
                            
                            # Update Global
                            traj_local_np = traj[0].cpu().numpy()
                            global_traj = []
                            for pt in traj_local_np:
                                xb, yb, zb = pt
                                w_dx = xb * np.cos(ah) - yb * np.sin(ah)
                                w_dy = xb * np.sin(ah) + yb * np.cos(ah)
                                wx = ax + w_dx
                                wy = ay + w_dy
                                global_traj.append([wx, wy, zb])
                            self.navdp_traj_global = np.array(global_traj)
                            self.last_iplanner_step = step
                            logger.info(f"DEBUG: iPlanner generated trajectory with {len(global_traj)} points in Step 3")
                        else:
                            # Use stored global traj -> local
                            if self.navdp_traj_global is not None and len(self.navdp_traj_global) > 0:
                                local_traj = []
                                for gpt in self.navdp_traj_global:
                                    gx, gy, gz = gpt
                                    dx = gx - ax
                                    dy = gy - ay
                                    # Inverse rotate
                                    xb = dx * np.cos(ah) + dy * np.sin(ah)
                                    yb = -dx * np.sin(ah) + dy * np.cos(ah)
                                    local_traj.append([xb, yb, gz])
                                traj_local_np = np.array(local_traj)
                            else:
                                traj_local_np = np.array([])

                        # Unified Visualization on VLM Map (Update current frame)
                        if self.visualize and self.navdp_traj_global is not None:
                            try:
                                traj_world_list = [(pt[0], pt[1]) for pt in self.navdp_traj_global]
                                self.visualizer._save_rgb_frame(
                                    obs[0], 
                                    step, 
                                    self.visited_targets, 
                                    self.current_episode_id, 
                                    (target_map_x, target_map_y), 
                                    todo_list=self.agent._format_todo_for_prompt() if self.agent.use_todo_list else None,
                                    navdp_traj=traj_world_list
                                )
                            except Exception as e:
                                logger.info(f"Error updating VLM map viz in Step 3: {e}")

                        # Visualization (Project traj_local_np to depth)
                        if self.visualize:
                            try:
                                viz_depth = self.visualizer._save_depth(obs[0]['depth'], step, use_colormap=False)
                                if viz_depth is not None:
                                    if len(viz_depth.shape) == 2:
                                        viz_depth = cv2.cvtColor(viz_depth, cv2.COLOR_GRAY2BGR)
                                    elif len(viz_depth.shape) == 3 and viz_depth.shape[2] == 1:
                                        viz_depth = cv2.cvtColor(viz_depth, cv2.COLOR_GRAY2BGR)
                                    
                                    intrinsics = self._get_camera_intrinsics()
                                    fx, fy = intrinsics[0,0], intrinsics[1,1]
                                    cx, cy = intrinsics[0,2], intrinsics[1,2]
                                    h, w = viz_depth.shape[:2]
                                    
                                    valid_points = []
                                    if traj_local_np is not None:
                                        for pt in traj_local_np:
                                            x, y, z = pt
                                            if x > 0.1:
                                                u = fx * (-y) / x + cx
                                                v = fy * (self.config.MAP.AGENT_HEIGHT - z) / x + cy
                                                u = int(u)
                                                v = int(v)
                                                if 0 <= u < w and 0 <= v < h:
                                                    valid_points.append((u, v))
                                    
                                    for i in range(len(valid_points)-1):
                                        cv2.line(viz_depth, valid_points[i], valid_points[i+1], (0, 0, 255), 2)
                                    for pt in valid_points:
                                        cv2.circle(viz_depth, pt, 3, (0, 255, 0), -1)
                                        
                                    # Draw Goal
                                    # Recalculate local goal for visualization
                                    tx_viz = target_map_x * self.resolution / 100.0
                                    ty_viz = target_map_y * self.resolution / 100.0
                                    dx_viz = tx_viz - ax
                                    dy_viz = ty_viz - ay
                                    gx = dx_viz * np.cos(ah) + dy_viz * np.sin(ah)
                                    gy = -dx_viz * np.sin(ah) + dy_viz * np.cos(ah)
                                    gz = 0.0
                                    
                                    if gx > 0.1:
                                        gu = fx * (-gy) / gx + cx
                                        gv = fy * (self.config.MAP.AGENT_HEIGHT - gz) / gx + cy
                                        gu, gv = int(gu), int(gv)
                                        if 0 <= gu < w and 0 <= gv < h:
                                            # Draw Yellow Star for Goal
                                            cv2.drawMarker(viz_depth, (gu, gv), (0, 255, 255), markerType=cv2.MARKER_STAR, markerSize=15, thickness=2)
                                            cv2.putText(viz_depth, "Goal", (gu + 10, gv), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                                    episode_dir = os.path.join(self.save_dir, str(self.current_episode_id))
                                    os.makedirs(episode_dir, exist_ok=True)
                                    cv2.imwrite(os.path.join(episode_dir, f"navdp_traj_step{step}.png"), viz_depth)
                            except Exception as e:
                                logger.info(f"Error in iplanner viz: {e}")

                        # Action
                        lookahead_dist = 0.1
                        target_pt = None
                        if traj_local_np is not None:
                            for pt in traj_local_np:
                                dist = np.linalg.norm(pt[:2])
                                if dist > lookahead_dist:
                                    target_pt = pt
                                    break
                            if target_pt is None and len(traj_local_np) > 0:
                                target_pt = traj_local_np[-1]
                        
                        action_id = HabitatSimActions.MOVE_FORWARD
                        if target_pt is not None:
                            x, y = target_pt[:2]
                            angle = np.arctan2(y, x)
                            if angle > 0.26:
                                action_id = HabitatSimActions.TURN_LEFT
                            elif angle < -0.26:
                                action_id = HabitatSimActions.TURN_RIGHT
                            else:
                                action_id = HabitatSimActions.MOVE_FORWARD
                        
                        action_list.append(action_id)
                    elif selected_controller == 'navdp':
                        tx = target_map_x * self.resolution / 100.0
                        ty = target_map_y * self.resolution / 100.0
                        ax = current_pose[0]
                        ay = current_pose[1]
                        ah = np.deg2rad(current_pose[2])
                        
                        dx = tx - ax
                        dy = ty - ay
                        x_body = dx * np.cos(ah) + dy * np.sin(ah)
                        y_body = -dx * np.sin(ah) + dy * np.cos(ah)
                        z_body = 0.0
                        
                        goals = np.array([[x_body, y_body, z_body]])
                        rgb_img = obs[0]['rgb']
                        min_d = self.config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.MIN_DEPTH
                        max_d = self.config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.MAX_DEPTH
                        depth_meters = min_d + obs[0]['depth'] * (max_d - min_d)
                        depth_img = depth_meters
                        # NavDP Frequency Control
                        # Initialize variables if not present
                        if not hasattr(self, 'last_navdp_step'):
                            self.last_navdp_step = -999
                        if not hasattr(self, 'navdp_local_traj'):
                            self.navdp_local_traj = None

                        # Execute NavDP planning every 5 steps or if no trajectory exists
                        if step - self.last_navdp_step >= 5 or self.navdp_local_traj is None or len(self.navdp_local_traj) == 0:
                            # logger.info(f"DEBUG: Executing NavDP planning at step {step}")
                            
                            if depth_img.ndim == 2:
                                depth_img = depth_img[:, :, np.newaxis]
                            images = rgb_img[np.newaxis, ...]
                            depths = depth_img[np.newaxis, ...]
                            
                            next_point, traj, val, mask = self.navdp_agent.step_pointgoal(goals, images, depths)
                            
                            # Store the new trajectory and update timestamp
                            self.navdp_local_traj = next_point[0] # (N, 3)
                            self.last_navdp_step = step
                            
                            # Update Global Visualization (Optional, but good for debugging)
                            local_traj = self.navdp_local_traj
                            global_traj = []
                            for pt in local_traj:
                                lb_x, lb_y = pt[:2]
                                wx = ax + lb_x * np.cos(ah) - lb_y * np.sin(ah)
                                wy = ay + lb_x * np.sin(ah) + lb_y * np.cos(ah)
                                global_traj.append([wx, wy])
                            self.navdp_traj_global = np.array(global_traj)
                        
                        # Let's use the GLOBAL trajectory method for stability across steps.
                        if self.navdp_traj_global is not None and len(self.navdp_traj_global) > 0:
                            # Find a lookahead point on the global trajectory relative to CURRENT pose
                            target_pt = None
                            lookahead_dist = 0.5
                            
                            # Convert global trajectory back to CURRENT local frame
                            current_local_traj = []
                            for gpt in self.navdp_traj_global:
                                gx, gy = gpt
                                dx = gx - ax
                                dy = gy - ay
                                # Inverse rotate to get local x, y
                                lx = dx * np.cos(ah) + dy * np.sin(ah)
                                ly = -dx * np.sin(ah) + dy * np.cos(ah)
                                current_local_traj.append([lx, ly])
                            
                            # Now find the target point in current local frame
                            for pt in current_local_traj:
                                dist = np.linalg.norm(pt[:2])
                                if dist > lookahead_dist:
                                    target_pt = pt
                                    break
                            
                            if target_pt is None and len(current_local_traj) > 0:
                                target_pt = current_local_traj[-1]
                        else:
                            # Fallback
                            target_pt = None

                        if target_pt is not None:
                            x, y = target_pt[:2]
                            angle = np.arctan2(y, x)
                            if angle > 0.26:
                                action_id = HabitatSimActions.TURN_LEFT
                            elif angle < -0.26:
                                action_id = HabitatSimActions.TURN_RIGHT
                            else:
                                action_id = HabitatSimActions.MOVE_FORWARD
                        else:
                            action_id = HabitatSimActions.MOVE_FORWARD
                        
                        action_list.append(action_id)
                    elif not use_special_controller and self.use_fmm:
                        logger.info(f"DEBUG: Step 3 - Using FMM. use_iplanner={self.use_iplanner}, use_navdp={self.use_navdp}, stair={self.agent.stair}")
                        # Clear special controller trajectories to avoid stale visualization
                        self.navdp_traj_global = None
                        self.navdp_local_traj = None
                        
                        # Add Visualization for FMM
                        if self.visualize:
                            try:
                                viz_depth = self.visualizer._save_depth(obs[0]['depth'], step, use_colormap=False)
                                if viz_depth is not None:
                                    if len(viz_depth.shape) == 2:
                                        viz_depth = cv2.cvtColor(viz_depth, cv2.COLOR_GRAY2BGR)
                                    elif len(viz_depth.shape) == 3 and viz_depth.shape[2] == 1:
                                        viz_depth = cv2.cvtColor(viz_depth, cv2.COLOR_GRAY2BGR)
                                    
                                    intrinsics = self._get_camera_intrinsics()
                                    fx, fy = intrinsics[0,0], intrinsics[1,1]
                                    cx, cy = intrinsics[0,2], intrinsics[1,2]
                                    h, w = viz_depth.shape[:2]

                                    # Draw Goal
                                    ax = current_pose[0]
                                    ay = current_pose[1]
                                    ah = np.deg2rad(current_pose[2])
                                    
                                    tx_viz = target_map_x * self.resolution / 100.0
                                    ty_viz = target_map_y * self.resolution / 100.0
                                    dx_viz = tx_viz - ax
                                    dy_viz = ty_viz - ay
                                    gx = dx_viz * np.cos(ah) + dy_viz * np.sin(ah)
                                    gy = -dx_viz * np.sin(ah) + dy_viz * np.cos(ah)
                                    gz = 0.0
                                    
                                    if gx > 0.1:
                                        gu = fx * (-gy) / gx + cx
                                        gv = fy * (self.config.MAP.AGENT_HEIGHT - gz) / gx + cy
                                        gu, gv = int(gu), int(gv)
                                        if 0 <= gu < w and 0 <= gv < h:
                                            # Draw Yellow Star for Goal
                                            cv2.drawMarker(viz_depth, (gu, gv), (0, 255, 255), markerType=cv2.MARKER_STAR, markerSize=15, thickness=2)
                                            cv2.putText(viz_depth, "Goal", (gu + 10, gv), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                                    episode_dir = os.path.join(self.save_dir, str(self.current_episode_id))
                                    os.makedirs(episode_dir, exist_ok=True)
                                    cv2.imwrite(os.path.join(episode_dir, f"navdp_traj_step{step}.png"), viz_depth)
                            except Exception as e:
                                logger.info(f"Error in FMM viz: {e}")

                        navigation_action = self.policy._get_action(
                            current_pose, waypoint, full_map[0], self.traversable,
                            self.collision_map, step, self.current_episode_id,
                            self.detected_classes, search_destination
                        )
                        action_list.append(navigation_action)
                    else:
                        logger.warning("Step 3 - FMM is disabled and no other planner took over!")
                    # logger.info(f"Added navigation action: {navigation_action}")


            # Execute only when there is a queued action.
            if action_list:
                # =================================================================
                # 3. ACT for step N: execute the chosen action.
                # =================================================================
                self._action = action_list[0]
                action_list.pop(0)
                actions = [{"action": self._action}]

                outputs = self.envs.step(actions)
                step += 1

                # =================================================================
                # 4. UPDATE for step N+1: refresh map and pose from the new obs.
                # =================================================================
                obs, _, dones, infos = [list(x) for x in zip(*outputs)]
                if self.stop_trace:
                    self.stop_trace.observe(infos[0], step, self._action)

                if not dones[0]:
                    batch_obs = self._batch_obs(obs)
                    poses = torch.from_numpy(np.array([item['sensor_pose'] for item in obs])).float().to(self.device)
                    self.mapping_module(batch_obs, poses, self.current_step)
                    full_map, full_pose, one_step_full_map = \
                        self.mapping_module.update_map(step, self.detected_classes, self.current_episode_id)
                    self.mapping_module.one_step_full_map.fill_(0.)
                    self.mapping_module.one_step_local_map.fill_(0.)

                    self.traversable, self.floor, self.frontiers = self._process_map(step, full_map[0])
                    self.one_step_floor = self._process_one_step_floor(one_step_full_map[0])

                    last_pose = current_pose
                    current_pose = full_pose[0]
                    if last_pose is not None and current_pose is not None:
                        displacement = calculate_displacement(last_pose, current_pose, self.resolution)
                        if displacement < 0.2 * 100 / self.resolution:
                            collided += 1
                        else:
                            collided = 0
                            replan = False
                        if collided >= 30:
                            fname = os.path.join(self.config.EVAL_CKPT_PATH_DIR,
                                                 f"r{self.local_rank}_w{self.world_size}_collision_stuck.txt")
                            with open(fname, "a") as f:
                                f.writelines(
                                    f"id: {str(self.current_episode_id)}; step: {str(step)}; collided: {str(collided)}\n")

                    current_action = self._action
                    if last_pose is not None and current_action is not None and current_action == 1:
                        collision_map = collision_check_fmm(last_pose, current_pose, self.resolution,
                                                            self.mapping_module.map_shape)
                        self.collision_map = np.logical_or(self.collision_map, collision_map)
                    self.traversable[self.collision_map == 1] = 0
                else:
                    self._calculate_metric(infos, submitted_answer=getattr(self, 'last_submitted_answer', None))
                    return
                # For EQA, STOP action does not set dones[0]=True; exit here
                # after the Oracle QA branch has set the done-requested flag.
                if getattr(self, '_eqa_done_requested', False):
                    self._calculate_metric(infos, submitted_answer=getattr(self, 'last_submitted_answer', None))
                    return
            else:
                # action_list is empty: skip ACT and let the next iteration plan again.
                pass
            action_step += 1
        self._calculate_metric(infos, submitted_answer=getattr(self, 'last_submitted_answer', None), is_timeout=True)
