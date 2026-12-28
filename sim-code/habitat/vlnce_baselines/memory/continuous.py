# 连续记忆按主循环步号采样，按路点分段。回溯点当步仍属保留历史。
import numpy as np
from PIL import Image


def record(self, step, obs):
    if self.use_continuous_history and step % self.history_interval == 0:
        rgb_to_save = obs[0]['rgb'].copy()
        if isinstance(rgb_to_save, np.ndarray):
            if rgb_to_save.dtype != np.uint8:
                rgb_to_save = (rgb_to_save * 255).astype(np.uint8)
            img_save = Image.fromarray(rgb_to_save)
        else:
            img_save = rgb_to_save

        self.history_images.append({'step': step, 'image': img_save})


def append_history(self, visited_targets, history_images, history_content):
    current_waypoint_idx = 0

    # Create a map of step -> waypoint_id
    step_to_waypoint = {}

    sorted_waypoints = sorted(visited_targets, key=lambda x: x['step'])

    for i, target in enumerate(sorted_waypoints):
        step_to_waypoint[target['step']] = i

    last_wp_idx = -1

    for item in history_images:
        img_step = item['step']

        # Find the most recent waypoint index <= img_step
        current_wp_segment_idx = -1
        for wp_step, wp_idx in step_to_waypoint.items():
            if wp_step <= img_step:
                if wp_idx > current_wp_segment_idx:
                    current_wp_segment_idx = wp_idx

        # If we moved to a new segment, insert header
        if current_wp_segment_idx > last_wp_idx:
            leg_idx = -1
            for i in range(len(sorted_waypoints) - 1):
                wp_curr = sorted_waypoints[i]
                wp_next = sorted_waypoints[i+1]
                if wp_curr['step'] <= img_step < wp_next['step']:
                    leg_idx = i
                    break

            # Handle last segment (after last completed waypoint, before current)
            if leg_idx == -1:
                if len(sorted_waypoints) > 0 and img_step >= sorted_waypoints[-1]['step']:
                    leg_idx = len(sorted_waypoints) - 1


    last_leg_idx = -2

    for item in history_images:
        img_step = item['step']
        img = item['image']

        leg_idx = -1

        # Find interval [WP_i, WP_i+1)
        for i in range(len(sorted_waypoints) - 1):
            if sorted_waypoints[i]['step'] <= img_step < sorted_waypoints[i+1]['step']:
                leg_idx = i
                break

        # If not found in intervals, check if it's after the last waypoint
        if leg_idx == -1 and len(sorted_waypoints) > 0:
            if img_step >= sorted_waypoints[-1]['step']:
                leg_idx = len(sorted_waypoints) - 1

        # If leg changed, insert header
        if leg_idx != last_leg_idx:
            if leg_idx >= 0:
                # Determine label

                start_wp = sorted_waypoints[leg_idx]
                start_id = leg_idx

                if leg_idx < len(sorted_waypoints) - 1:
                    end_id = leg_idx + 1
                    label = f"Waypoint {start_id} -> Waypoint {end_id}: "
                else:
                    # Last segment
                    label = f"Waypoint {start_id} -> Current Position: "

                history_content.append({"type": "text", "text": label})
            last_leg_idx = leg_idx

        history_content.append({"type": "image_url", "image_url": {
            "url": f"data:image/png;base64,{self.img_to_base64(img)}"}})


def append_replan(self, visited_targets_up_to_backtrack, history_images,
                  history_content, failed_path_content):
    # Logic for continuous history images
    # Determine backtrack step (step when the backtrack waypoint was created/visited)
    backtrack_target = visited_targets_up_to_backtrack[-1]
    backtrack_step = backtrack_target['step']

    # Group logic similar to navigate_or_backtrack
    sorted_waypoints = sorted(visited_targets_up_to_backtrack, key=lambda x: x['step'])
    last_leg_idx = -2

    for item in history_images:
        img_step = item['step']
        img = item['image']

        # Determine if this image is part of history or failed path
        if img_step <= backtrack_step:
            target_list = history_content

            # Add segment header for history
            leg_idx = -1
            for i in range(len(sorted_waypoints) - 1):
                if sorted_waypoints[i]['step'] <= img_step < sorted_waypoints[i+1]['step']:
                    leg_idx = i
                    break
            if leg_idx == -1 and len(sorted_waypoints) > 0:
                if img_step >= sorted_waypoints[-1]['step']:
                    leg_idx = len(sorted_waypoints) - 1

            if leg_idx != last_leg_idx:
                if leg_idx >= 0:
                    start_id = leg_idx
                    if leg_idx < len(sorted_waypoints) - 1:
                        end_id = leg_idx + 1
                        label = f"Waypoint {start_id} -> Waypoint {end_id}: "
                    else:
                        # For history up to backtrack, the last segment ends at the backtrack waypoint
                        label = f"Waypoint {start_id} -> Waypoint {start_id} (Backtrack Point): "
                    target_list.append({"type": "text", "text": label})
                last_leg_idx = leg_idx
        else:
            target_list = failed_path_content

            if not failed_path_content: # First item
                target_list.append({"type": "text", "text": "Trajectory after Backtrack Point (Failed Path):"})

        img_data = {"type": "image_url", "image_url": {
           "url": f"data:image/png;base64,{self.img_to_base64(img)}"
        }}
        target_list.append(img_data)
