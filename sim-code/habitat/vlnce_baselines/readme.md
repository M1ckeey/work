# Habitat 导航代码

评测入口为 run_mp.py。评测完成后，eval_report.py 在本次实验的检查点目录中更新 result.md。

| 文件 | 职责 |
|---|---|
| ZS_Evaluator_mp.py | 注册评测器、初始化环境、管理评测队列、计算和保存指标 |
| runtime.py | NavigationRuntime.rollout 管理单条轨迹，包括观测、导航决策、停止复核、回溯、局部规划与动作队列 |
| ra.py | RobotActions 负责观测预处理、语义地图、相机参数与全景采集 |
| agent.py | 组装 VLMReasoningAgent，保留初始化、图像编码和重置接口 |
| la.py | LanguageActions 负责语言决策、任务清单、停止复核和重规划 |
| va.py | VisionActions 负责视觉目标定位 |
| memory/waypoint.py | 只组织路点到达图、所选方向图和已有描述，回溯时区分保留与失败路径 |
| memory/continuous.py | 按步号采集连续帧，生成路段历史，按回溯点划分失败轨迹 |

## 复现注意事项

R2R 启动脚本通过 HISTORY_MODE 选择记忆模式，默认 continuous，可用 HISTORY_MODE=waypoint NPROC=4 bash eval_scripts/vlnce_r2r.sh 切换到路点记忆，跳过中间帧采样。memory/__init__.py 负责组织普通导航和回溯重规划的历史。停止复核仍只发送当前视图。


单条轨迹的局部规划、回溯和动作执行共享循环内状态，因此一起保留在 runtime.py 的 rollout 方法中。
