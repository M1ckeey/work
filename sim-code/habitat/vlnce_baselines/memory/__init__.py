# 原版以 None 区分路点和连续帧，空列表仍走连续分支。
from . import continuous, waypoint


def history(self, visited_targets, history_images):
    from .topo_v1 import TopoMemory
    if isinstance(history_images, TopoMemory):
        return history_images.history(self, visited_targets)
    history_content = []
    if history_images is not None:
        continuous.append_history(self, visited_targets, history_images, history_content)
    else:
        waypoint.append_history(self, visited_targets, history_content)
    return history_content


def replan(self, visited_targets_up_to_backtrack, failed_path, history_images):
    history_content = []
    failed_path_content = []
    if history_images is not None:
        continuous.append_replan(self, visited_targets_up_to_backtrack, history_images,
                                 history_content, failed_path_content)
    else:
        waypoint.append_replan(self, visited_targets_up_to_backtrack, failed_path,
                               history_content, failed_path_content)
    if not failed_path_content and not history_images:
         failed_path_content.append({"type": "text", "text": "None (Immediate failure)"})
    return history_content, failed_path_content
