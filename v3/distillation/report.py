"""Report frozen development selection separately from held-out comparisons."""
import json
from pathlib import Path
from statistics import mean
from arm import FIRST, BASELINE_SHA, save_json


def read(name):
    return json.loads(Path(name).read_text())


def main():
    selected = read('selection.json')
    test = read('test_wer.json')['cells']
    paired = read('paired_latency.json')['cells']
    assert len(test) == 36 and len(paired) == 9
    plan = read('training_done.json')
    reason = {'dual_target': '准确率与延迟均达标', 'two_epoch_plateau': '连续两轮收益不足',
              'budget_limit': '达到预算上限'}[plan['stop']]
    before = mean(v['baseline_wer'] for v in test.values())
    now = mean(v['wer'] for v in test.values())
    lines = [
        "# 全档位教师蒸馏评测", "",
        f"从 e{FIRST} 训练至 e{plan['epoch']}，{reason}。开发集建议使用 **{selected['recommended']}**。",
        f"复测候选为 {selected['label']}。整词延迟以共同正确词计算。负差值表示改善。",
        f"基线权重 SHA-256 为 {BASELINE_SHA}。权重平均的成员轮次为 {read('average.json')['epochs']}。",
        "", "## 开发集", "",
        "| 模型 | 36 格 WER | 300 ms 零右看 WER | 整词 P50 差值 ms | P90 差值 ms | 延迟合格 |",
        "|---|---:|---:|---:|---:|---|"]
    for label, stats in selected['candidates'].items():
        lines.append(f"| {label} | {stats['wer']:.4f}% | {stats['short']:.4f}% | "
                     f"{stats['word_p50_delta']:+.2f} | {stats['word_p90_delta']:+.2f} | "
                     f"{'是' if stats['eligible'] else '否'} |")
    lines += ["", "## 测试集", "",
              f"5,559 句，36 格等权平均词错误率从 {before:.4f}% 变为 {now:.4f}%。",
              "", "| 测试配置 | 候选 WER | 基线 WER | 离线 WER | 差值（百分点） |",
              "|---|---:|---:|---:|---:|"]
    for key, cell in test.items():
        lines.append(f"| {key} | {cell['wer']:.4f}% | {cell['baseline_wer']:.4f}% | "
                     f"{cell['offline']:.3f}% | {cell['delta_baseline_pp']:+.4f} |")
    lines += ["", "按说话人抽样，每个子集 200 句，9 档单流配对实测。离线同口径延迟未测。",
              "", "| 配置 | 子集 | 指标 ms | 基线 P50 / P90 | 候选 P50 / P90 | 配对词数 |",
              "|---|---|---|---:|---:|---:|"]
    shifts = {'p50': [], 'p90': []}
    for key, data in paired.items():
        for sub in ('test-clean','test-other'):
            group = data[sub+'_200']
            for metric, title in [('last_piece_ms','末子词'),('complete_word_ms','整词')]:
                x, y = group['baseline'][metric], group['student'][metric]
                assert x['n'] == y['n'] and y['n'] > 0
                if metric == 'complete_word_ms':
                    for q in shifts:
                        shifts[q].append(y[q]-x[q])
                lines.append(f"| {key} | {sub} | {title} | {x['p50']:.1f} / {x['p90']:.1f} | "
                             f"{y['p50']:.1f} / {y['p90']:.1f} | {x['n']} |")
    save_json('comparison.json', dict(baseline_wer36=before, candidate_wer36=now,
              gain_pp=before-now, cells_improved=sum(v['delta_baseline_pp'] < 0 for v in test.values()),
              paired_word_delta_ms={q:mean(v) for q,v in shifts.items()}))
    Path('REPORT.tmp').write_text(chr(10).join(lines)+chr(10))
    Path('REPORT.tmp').replace('REPORT.md')


if __name__ == '__main__':
    main()
