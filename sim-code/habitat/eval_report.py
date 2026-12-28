"""Generate a Markdown report from merged Habitat metrics and worker logs."""
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

START = '<!-- eval-report:start -->'
END = '<!-- eval-report:end -->'


def breakdown(log_file, workers, usage):
    rows = []
    for rank in range(workers):
        path = Path('data/logs/running_log') / f'worker_{rank}_{log_file}'
        if not path.exists():
            return None
        with path.open(errors='replace') as stream:
            for line in stream:
                if 'API Call usage - CompletionUsage(' not in line:
                    continue
                fields = dict(re.findall(r'\b(\w+)=(\d+|None)\b', line))
                if not fields.get('image_tokens', '').isdigit():
                    return None
                image = int(fields['image_tokens'])
                reason = int(fields.get('reasoning_tokens', '0').replace('None', '0'))
                rows.append((image, int(fields['prompt_tokens']) - image,
                             reason, int(fields['completion_tokens']) - reason))
    if not rows or len(rows) != usage['total_calls']:
        return None
    parts = list(map(sum, zip(*rows)))
    if min(parts) < 0 or sum(parts) != usage['total_tokens']:
        return None
    if sum(parts[:2]) != sum(usage[k]['input_tokens'] for k in ('la', 'va')):
        return None
    return parts


def write_report(folder, split, log_file, workers, metrics, count, waypoints, backtracks):
    folder = Path(folder)
    dest = folder / 'result.md'
    old = dest.read_text() if dest.exists() else ''
    lines = [START, f'# {folder.name} 实验结果', '',
             f'数据划分 {split}，已评估 {count} 条轨迹，使用 {workers} 个进程。', '',
             '## 导航指标', '', '| 指标 | 平均值 |', '|---|---:|']
    labels = {'success': 'SR', 'oracle_success': 'Oracle SR', 'spl': 'SPL',
              'distance_to_goal': 'NE（米）', 'path_length': '路径长度（米）',
              'ndtw': 'nDTW', 'sdtw': 'sDTW', 'steps_taken': '动作步数'}
    for key, value in metrics.items():
        value = f'{value:.2%}' if key in ('success', 'oracle_success') else f'{value:.4f}'
        lines.append(f'| {labels.get(key, key)} | {value} |')
    lines += ['', f'路点总数 {waypoints:,}，回溯总次数 {backtracks:,}。', '', '## Token 消耗', '']
    source = folder / f'merged_model_usage_stats_{split}.json'
    if not source.exists():
        lines.append('缺少模型用量汇总，无法统计 Token。')
    else:
        u = json.loads(source.read_text())
        total = u['total_tokens']
        calls = u['total_calls']
        lines.append(f'共调用模型 {calls:,} 次，消耗 **{total:,} Token**。')
        if count:
            lines.append(f'每条轨迹平均调用 {calls/count:.2f} 次，消耗 {total/count:,.0f} Token。')
        if u.get('num_processes', workers) != workers:
            lines.append('注意，进程用量文件不齐，以下统计可能不完整。')
        parts = breakdown(log_file, workers, u)
        if parts:
            lines += ['', '### 按输入和输出划分', '', '| 来源 | Token | 占总量 | 每条轨迹平均 |',
                      '|---|---:|---:|---:|']
            for name, n in zip(('图像输入', '文本输入', 'Thinking 推理', '最终回答'), parts):
                lines.append(f'| {name} | {n:,} | {n/max(total,1):.2%} | {n/max(count,1):,.0f} |')
            lines += ['', '图像输入包含当前观测和历史图像。推理已计入输出，最终回答按输出扣除推理计算。API 未报告推理数时按 0 计。']
        else:
            lines += ['', '逐调用明细缺失或与汇总不符，省略图像、文本和推理拆分。']
        lines += ['', '### 按智能体划分', '',
                  '| 智能体 | 调用次数 | 输入 Token | 输出 Token | 总 Token | 占总量 | 每次调用平均 Token |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for name, data in [('LA（语言决策）', u['la']), ('VA（视觉定位）', u['va']),
                           ('合计', {k: u['la'][k] + u['va'][k] for k in ('calls','input_tokens','output_tokens','total_tokens')})]:
            n, c = data['total_tokens'], data['calls']
            lines.append(f"| {name} | {c:,} | {data['input_tokens']:,} | {data['output_tokens']:,} | {n:,} | {n/max(total,1):.2%} | {n/max(c,1):,.0f} |")
        lines += ['', f'统计范围为本次运行，依据 {source.name} 和各进程的 API 用量记录。两张表为同一批调用的不同划分，不重复相加。']
    block = '\n'.join(lines + ['', END])
    if START in old:
        before, _, tail = old.partition(START)
        if END not in tail:
            raise ValueError('Incomplete report markers')
        text = before + block + tail.partition(END)[2]
    else:
        text = old + ('\n\n' if old else '') + block + '\n'
    with NamedTemporaryFile('w', dir=folder, encoding='utf-8', delete=False) as out:
        out.write(text)
    Path(out.name).replace(dest)
