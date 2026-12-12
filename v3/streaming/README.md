# 流式训练与推理

这里保存原实验 v3.1 的训练配方。后续开发按功能分支管理，配方名、部分模块名和输出文件名继续沿用原标识，便于载入已有模型。

每个编码帧为 60 毫秒。名义块长 C 为 5 到 16 帧，右侧预览 R 为 0、1 或 2 帧。每层保留最近 `max(3*C, 30)` 个已提交的历史帧。预览帧只用于当前计算，不写入已提交历史。

## 训练

1. 按[根目录说明](../../README.md#环境与资源)安装依赖、准备官方模型和词表，设置 `LIBRISPEECH_ROOT`、`SV_TIMESTAMP_DIR`。本流程固定使用 `assets/SenseVoiceSmall`，使用 FunASR 前端，请勿安装可选的 `kaldi-native-fbank`。
2. 在仓库根目录执行下列命令。本流程从 `data/manifest_{train,dev,test}.jsonl` 读取清单。已在 `runs/manifests` 生成的同一批清单也可软链接到 `data`。
3. 训练需要已分配的单机八卡 Linux 环境、Python 3.11、Bash、flock、nvidia-smi 和 torchrun。沿用原实验对 A10 或 RTX 3090 型号的检查。脚本本身不申请资源。

```bash
python data/build_manifest.py --out-dir data
bash v3/streaming/run.sh
```

`run.sh` 在同一节点内先用第一张可见卡做一致性和显存检查，再启动八卡训练。第一阶段 24 轮，第二阶段从第一阶段选出的权重继续训练 8 轮。两阶段都只用连接时序分类（CTC）目标。完整配置见 [training_recipe.json](training_recipe.json)。

## 输出与评测

- `runs/streaming/stage1/` 保存第一阶段产物。`runs/streaming/` 保存第二阶段产物。脚本按 `.ok` 文件跳过成功步骤，重新训练请使用干净的输出目录。
- 以开发集上 18 个配置的平均词错误率（WER）选模。保留 `e32.pt`、`e32_full.json` 和 `training_recipe.json` 供后续蒸馏使用。第 32 轮权重和选模导出的权重可能不同。
- 测试集 WER 与音频时间轴延迟写入 `test_wer_and_audio_latency.json`。历史模型的配对实测需要自备 `runs/v2/dynamic_selected/best.pt`，最终三组对照还需 `runs/baselines/old_e32/best_streaming_ctc.pt`。缺少对应权重时跳过该对照。没有同口径的离线逐词延迟。
- 训练、验证和评测复用上级目录中的代码。`entry.py` 优先加载本目录的编码器与配置。仓库不包含模型、音频、标注或集群调度配置。

## 载入导出模型

在仓库根目录运行。保持 `recipe.json` 和 `best_streaming_ctc.pt` 在同一目录，载入时会校验文件指纹。

```python
import sys
sys.path.insert(0, "v3/streaming")
from product import load_product, online_mode

model = load_product("runs/streaming/best_streaming_ctc.pt", "assets/SenseVoiceSmall")
stream = online_mode(model, right_context=1)
```

每条语音单独维护流式状态，通过 `forward_online` 分块传入声学特征，并在末块设置 `is_final=True`。具体输入和缓存检查见 [window_gate.py](window_gate.py)。
