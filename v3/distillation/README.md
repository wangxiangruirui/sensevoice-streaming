# 离线教师蒸馏

本分支基于 [main 的流式学生](../streaming/)，从第 32 轮原始检查点开始。标准入口运行第 33 到 36 轮，共 8,788 次优化器更新。可选的后续步骤独立启动。

## 运行条件

- 按[流式训练说明](../streaming/README.md)准备模型、词表、LibriSpeech 和词时间戳。使用同一批 `data/manifest_{train,dev,test}.jsonl`，需要单机八卡、Python 3.11、torchrun、g++、flock 和 sha256sum。
- 将同一次流式训练的 `e32.pt`、`e32_full.json`、`training_recipe.json` 保存在 `runs/streaming/`。训练产生的 `e32.pt` 含有模型、步数和模型指纹。选模导出的 `best_streaming_ctc.pt` 不能替代它。
- 在仓库根目录启动。若已有独立记录的检查点 SHA-256，可先设置 `E32_SHA256` 进行比对。

```bash
bash v3/distillation/run.sh
```

脚本把本次蒸馏源码复制到 `runs/distillation/`，记录文件指纹，现场编译 [risk.cpp](risk.cpp)。八卡进程首先执行数值检查、损失校准和第 32 轮开发集复测，随后才开始更新。训练、评测、报告均在同一作业内完成。日志在 `runs/distillation/job.log`。启动脚本不会提交集群作业，也不会在结束后占用节点。

## 监督与评测

- [teacher.py](teacher.py) 冻结官方离线 SenseVoiceSmall，使用含四个任务前缀的完整语音产生教师分布。
- [reference_kd.py](reference_kd.py) 将教师正确识别且分词一致的词与参考转写对齐，比较教师峰值与学生对应子词的分布。整句连接时序分类（CTC）损失仍覆盖所有参考词。[delay.py](delay.py) 和 [risk.cpp](risk.cpp) 计算首次发射延迟代价及梯度。
- [train_tab.py](train_tab.py) 负责训练和每轮开发集评估。[score.py](score.py) 选模并复测 36 个测试集词错误率（WER）配置与 9 个配对延迟配置。[report.py](report.py) 生成 `REPORT.md`。保留 `e32_archive/` 以便比较基线。

## 可选续训

只有前四轮和评测通过后才可运行下列命令。请保持当前代码和数据不变，并使用同一输出目录。

```bash
bash v3/distillation/run.sh follow
```

[policy.py](policy.py) 只依据开发集上的 WER 和词延迟判断是否继续，每次最多增加一轮，最迟第 42 轮停止。[follow.py](follow.py) 把决策、后续模型和复测结果写入 `runs/distillation/overnight/`。最终建议可以保留第 32 轮基线。此仓库只提供源码和运行方法，未附训练权重或实验结论。
