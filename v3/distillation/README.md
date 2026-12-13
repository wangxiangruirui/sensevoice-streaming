# 离线教师蒸馏

本分支基于 [main 的流式学生](../streaming/)，从第 32 轮原始检查点开始。第 33 到 36 轮是首段计划，每轮 2,197 步。每轮都评估、调权并检查早停。满足续训条件时，八卡训练进程会继续下一轮，保留优化器状态。

## 运行条件

- 按[流式训练说明](../streaming/README.md)准备模型、词表、LibriSpeech 和词时间戳。使用同一批 `data/manifest_{train,dev,test}.jsonl`，需要单机八卡、Python 3.11、torchrun、g++、flock 和 sha256sum。
- 将同一次流式训练的 `e32.pt`、`e32_full.json`、`training_recipe.json` 保存在 `runs/streaming/`。训练产生的 `e32.pt` 含有模型、步数和模型指纹。选模导出的 `best_streaming_ctc.pt` 不能替代它。
- 在仓库根目录启动。若已有独立记录的检查点 SHA-256，可先设置 `E32_SHA256` 进行比对。

```bash
bash v3/distillation/run.sh
```

脚本把本次蒸馏源码复制到 `runs/distillation/`，记录文件指纹，编译 [risk.cpp](risk.cpp)（无编译器时可用同份源码预编译，并指定 `SV_RISK_LIBRARY` 和 `SV_RISK_SHA256`）。八卡进程首先执行数值检查、损失与梯度检查和第 32 轮开发集复测，随后才开始更新。训练、评测、报告均在同一作业内完成。日志在 `runs/distillation/job.log`。启动脚本不会提交集群作业，也不会在结束后占用节点。

## 监督与评测

- [teacher.py](teacher.py) 冻结官方离线 SenseVoiceSmall，使用含四个任务前缀的完整语音产生教师分布。
- [reference_kd.py](reference_kd.py) 将教师正确识别且分词一致的词与参考转写对齐，比较教师峰值与学生对应子词的分布。整句连接时序分类（CTC）损失仍覆盖所有参考词。[delay.py](delay.py) 和 [risk.cpp](risk.cpp) 计算首次发射延迟代价及梯度。
- [train_tab.py](train_tab.py) 负责训练和每轮开发集评估。[score.py](score.py) 选模并复测 36 个测试集词错误率（WER）配置与 9 个配对延迟配置。[report.py](report.py) 生成 `REPORT.md`。保留 `e32_archive/` 以便比较基线。

## 自动调权、早停与选模

- 从原始 e32 重新起步。整句连接时序分类损失权重为 1，内容蒸馏权重固定为 0.1，首次发射延迟权重从 0.025 开始。梯度探针仅作诊断。首段沿用 200 步预热和余弦退火，e36 后学习率为 1e-6。
- 只使用开发集决策。每轮计算 36 格 WER，主指标为两个开发子集上 C=5、11、16 和 R=0、1、2 的 18 格等权平均。短块指标为两个子集 C=5、R=0 的 WER 均值。任一均值高于同次重测的 e32，下一轮延迟权重减半，否则保持。两种蒸馏损失始终启用。
- 对比 e32，18 格 WER 至少下降 0.02 个百分点，短块 WER 不升，两个子集短块整词音频延迟的中位数和第 90 百分位均不退步，且跨子集平均分别至少降低 10 和 5 毫秒，即判定达标。开发集音频时序用于选模，测试集单流实测只用于最终报告。
- 从首个蒸馏候选建立参考分。按 [policy.py](policy.py) 的联合得分，超过上次有效高点至少 0.005 计一次有效改善，清零低收益计数。达标、连续两轮收益不足或达到 e42 上限即停。允许在首段提前停止。每轮的决策与实际权重写入 `decision_e*.json` 和 `schedule.json`。
- 达标优先，其次优先准确率和延迟均无退步的候选，再按联合得分排名。最终复测最优蒸馏候选及 e32。若候选有退步或联合收益不为正，仍推荐 e32。检查 `final.json` 的 `recommended_checkpoint` 后取用模型。
- 训练与评测只需要一次 `bash v3/distillation/run.sh`。脚本在完整性检查通过后写入 `control/VERIFIED_DONE` 并退出，无需额外进程、在线模型服务或二次提交。
