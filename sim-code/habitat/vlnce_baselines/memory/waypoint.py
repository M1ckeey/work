# 未提供连续帧时使用路点观测。普通导航排除当前节点，重规划保留回溯点。
def append_history(self, visited_targets, history_content):
    # Add history waypoint images and action descriptions
    for i, target in enumerate(visited_targets[:-1]):  # exclude the in-progress waypoint
        if 'init_image' in target:
            history_content.append({"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{self.img_to_base64(target['init_image'])}"}})
            history_content.append({"type": "text", "text": f"Waypoint {i}: Arrival view"})

        if 'dir_image' in target:
            turn_direction = target.get('direction_decision', '')
            history_content.append({"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{self.img_to_base64(target['dir_image'])}"}})
            history_content.append({"type": "text", "text": f"Waypoint {i}: After turn {turn_direction} view"})

        if 'description' in target:
            history_content.append({"type": "text", "text": f"Navigate to: {target['description']}"})


def append_replan(self, visited_targets_up_to_backtrack, failed_path,
                  history_content, failed_path_content):
    for i, target in enumerate(visited_targets_up_to_backtrack):
         if 'init_image' in target:
            history_content.append({"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{self.img_to_base64(target['init_image'])}"}})
            history_content.append({"type": "text", "text": f"Waypoint {i}: Arrival view"})
         if 'dir_image' in target:
            turn_direction = target.get('direction_decision', '')
            history_content.append({"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{self.img_to_base64(target['dir_image'])}"}})
            history_content.append({"type": "text", "text": f"Waypoint {i}: After turn {turn_direction} view"})
         if 'description' in target:
            history_content.append({"type": "text", "text": f"Navigate to: {target['description']}"})

    # 2. Construct Failed Path Description (Images + Text)
    for i, target in enumerate(failed_path):
        idx = len(visited_targets_up_to_backtrack) + i
        if 'init_image' in target:
            failed_path_content.append({"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{self.img_to_base64(target['init_image'])}"}})
            failed_path_content.append({"type": "text", "text": f"Waypoint {idx}: Arrival view"})

        if 'dir_image' in target:
            turn_direction = target.get('direction_decision', '')
            failed_path_content.append({"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{self.img_to_base64(target['dir_image'])}"}})
            failed_path_content.append({"type": "text", "text": f"Waypoint {idx}: After turn {turn_direction} view"})
        if 'description' in target:
            failed_path_content.append({"type": "text", "text": f"Navigate to: {target['description']}"})
