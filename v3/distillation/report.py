"""写出可读的最终结果和实验验收状态。"""
import json
from pathlib import Path

from arm import E32_SHA, FIRST

def read(name):
    return json.loads(Path(name).read_text())

def main():
    selected = read("selection.json")
    test = read("test_wer.json")["cells"]
    paired = read("paired_latency.json")["cells"]
    assert len(test) == 36 and len(paired) == 9
    plan = read('training_done.json')
    reason = {'dual_target': '准确率与延迟均达标', 'two_epoch_plateau': '连续两轮收益不足',
              'budget_limit': '达到预算上限'}[plan['stop']]
    lines = [
        "# 参考转写蒸馏与自适应延迟约束", "",
        f"从 e{FIRST} 训练至 e{plan['epoch']}，{reason}。开发集建议使用 **e{plan['recommended']}**。",
        f"下表复测最优蒸馏候选 e{selected['epoch']} 与冻结的 e32。推荐使用的检查点路径见 final.json。",
        f"e32 源文件 SHA-256 为 {E32_SHA}。",
        "任一开发集 WER 均值相对 e32 退步时，下一轮将延迟权重减半。内容蒸馏权重固定为 0.1。",
        "", "| 轮次 | 18 格 WER | 300 ms 零右看 WER | 延迟权重 | 连续低收益轮数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for epoch, wer in selected["mean18"].items():
        short = plan['metrics'][epoch]['short']
        if int(epoch) == FIRST:
            lines.append(f"| {epoch} | {wer:.4f}% | {short:.4f}% | — | — |")
        else:
            beta = plan['schedule'][epoch]['beta']
            stale = read(f'decision_e{epoch}.json')['insufficient_epochs']
            lines.append(f"| {epoch} | {wer:.4f}% | {short:.4f}% | {beta:.6g} | {stale} |")
    lines += [
        "", "| 轮次 | 子集 | 末子词音频中位数 | 整词音频中位数 | 整词音频第 90 百分位 |",
        "|---|---|---:|---:|---:|"]
    for e in selected["mean18"]:
        for sub,v in read(f"dev_e{e}.json")["audio_c5_r0"].items():
            lines.append(f"| {e} | {sub} | {v['last']['p50']:.1f} | {v['word']['p50']:.1f} | {v['word']['p90']:.1f} |")
    lines += [
        "", "测试集词错误率共 5,559 句、36 格。末子词和整词延迟见结尾产物。",
        "", "| 测试配置 | 蒸馏候选 WER | e32 WER | 离线 WER | 差值（百分点） |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, cell in test.items():
        lines.append(f"| {key} | {cell['wer']:.3f}% | {cell['e32_wer']:.3f}% | {cell['offline']:.3f}% | {cell['delta_e32_pp']:+.3f} |")
    lines += [
        "", "同集音频时钟延迟见 [全量测试](test_wer_and_audio_latency.json)。",
        "按说话人轮流抽样，两子集各 200 句的单流端到端末子词与整词确认延迟见 [配对时延](paired_latency.json)，两模型按共同正确词配对。",
        "官方离线的同口径延迟未测。",
    ]
    lines += ["","| 配置 | 子集 | 指标（毫秒） | e32 中位数 / 第 90 百分位 | 蒸馏候选中位数 / 第 90 百分位 | 配对词数 |",
              "|---|---|---|---:|---:|---:|"]
    for key,data in paired.items():
        for sub in ('test-clean','test-other'):
            group=data[sub+'_200']
            for metric,title in [('last_piece_ms','末子词'),('complete_word_ms','整词')]:
                x,y=group['e32'][metric],group['student'][metric]
                assert x['n']==y['n'] and y['n']>0
                lines.append(f"| {key} | {sub} | {title} | {x['p50']:.1f} / {x['p90']:.1f} | {y['p50']:.1f} / {y['p90']:.1f} | {x['n']} |")
    path = Path("REPORT.md")
    temp = path.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(path)


if __name__ == "__main__":
    main()
