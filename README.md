# SenseVoiceSmall 流式编码器

## 当前工作

- `main` 的[流式训练和推理](v3/streaming/)包含动态分块、历史窗口下限和 24 + 8 轮训练流程。
- [教师蒸馏分支](https://github.com/wangxiangruirui/sensevoice-streaming/tree/teacher-distillation/v3/distillation)从第 32 轮的流式学生出发，使用冻结的离线教师。
- [原仓库的前缀搜索与蒸馏实验](https://github.com/wangxiangruirui/sensevoice-streaming/tree/attempts/prefix-lm-distill)保留在原分支。

后续实验用功能分支区分。保留原有目录和检查点标识，方便复现历史结果。下文记录早期模型及环境准备，当前训练入口和数据清单位置见[流式训练说明](v3/streaming/README.md)。

## 早期模型

本项目将 SenseVoiceSmall 改为可以边收音频、边输出声学帧和转写的编码器。训练覆盖 300–960 毫秒、间隔 60 毫秒的块长。单句训练使用一个块长，每轮重新抽样。计算连接时序分类（CTC）损失时，同一句的全部有效帧按顺序对应整句文本。

| 版本 | 块内注意力 | 每层可见历史 | 训练起点 |
|---|---|---|---|
| v1 | 每帧可见当前及之前的帧 | 2 倍名义块长 | 官方 SenseVoiceSmall |
| v2 最终模型 | 块内双向，整块到齐后输出 | 3 倍名义块长 | v1 → 固定 300 毫秒的 G3 → 动态块训练 |

两版均移除四个任务前缀、保留声学位置偏移 4，并对 70 层逐层执行原来的 11 点卷积。卷积可以读取已到达的块内右侧帧，超出块尾的位置填零。最终训练共有 281,241 条 LibriSpeech 录音，编码器及 CTC 输出层全部参与更新。

## 环境与资源

以仓库根目录为工作目录。原实验使用 Linux、Python 3.11、PyTorch 和 torchaudio 2.11.0、FunASR 1.4.29。请按设备安装匹配的 PyTorch 发行包，再安装其余依赖。原训练日志记录的滤波器组后端为 FunASR `WavFrontend`。训练代码在环境装有可选包 `kaldi-native-fbank` 时会优先使用它；复现原训练时使用不含该可选包的环境。

```bash
python -m pip install -r requirements.txt
python -m pip install huggingface_hub
hf download FunAudioLLM/SenseVoiceSmall --local-dir assets/SenseVoiceSmall
python prepare_tokens.py assets/SenseVoiceSmall
```

模型目录需要 `model.pt`、`config.yaml`、`am.mvn`、官方 SentencePiece 分词模型及其按编号排列的 `tokens.json`。最后一条命令从官方分词模型生成或核对该 JSON。实验记录的原始 `model.pt` SHA-256 为 `833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea`。[官方模型文件](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/tree/main)

训练时，将解压的 LibriSpeech 目录设为 `LIBRISPEECH_ROOT`，将项目使用的 `librispeech-word-timestamps-v1/json` 目录设为 `SV_TIMESTAMP_DIR`。该项目标注需要单独提供。每个子集一个 JSON 文件，顶层含 `utterances` 数组。每条记录含 `utterance_id`、相对于 LibriSpeech 根目录的 `audio`、`transcript`、`sample_rate`、`num_samples`、`duration_ms`，词标注为 `words[{word,start_ms,end_ms}]`。词时间戳供时序评测使用；训练监督来自整句文本。[LibriSpeech 原始音频](https://www.openslr.org/12/)

```bash
export LIBRISPEECH_ROOT=/path/to/LibriSpeech
export SV_TIMESTAMP_DIR=/path/to/librispeech-word-timestamps-v1/json
export SV_MODEL_DIR="$PWD/assets/SenseVoiceSmall"
python data/build_manifest.py --out-dir runs/manifests
```

## 训练与逐块推理

以下命令从实际运行快照加载参数。v1 用 4 张 GPU 训练 12 轮。v2 先让四种配置分别从相同 v1 权重续训一轮，对照块内因果与双向、历史 2/3/4 倍。根据开发集选择 G3，再用 8 张 GPU 训练 12 轮，恢复动态块长。每次更新的有效批量都是 128 条录音。单句推理仅需要原版模型资源和对应的微调检查点。

```bash
torchrun --standalone --nproc_per_node=4 v1/train/train_sv_stream.py --config v1/configs/full_v1.json
for group in g1_fixed_c5 g2_fixed_c5 g3_fixed_c5 g4_fixed_c5; do
  torchrun --standalone --nproc_per_node=4 v2/train/train_sv_stream.py --config "v2/configs/$group.json" || exit 1
done
torchrun --standalone --nproc_per_node=8 v2/train/train_sv_stream.py --config v2/configs/dynamic_selected.json
python infer.py --version v2 --checkpoint runs/v2/dynamic_selected/best.pt --audio example.flac --chunk-ms 360
```

**复跑时核对初始化权重。** 四个固定档配置锁定历史 v1 `best.pt` 的 SHA-256，动态配置锁定历史 G3 `best.pt`。使用自己训练的权重时，先核对前一阶段，再用 `sha256sum` 计算新文件的指纹，将配置副本中的 `init_weights_sha256` 更新为该值，传给下一条训练命令。固定档四组应引用同一个 v1 文件。历史指纹见下表。检查点含训练状态，全量反序列化只适用于自己生成或来源可信的文件。

推理示例接受非空的 16 kHz 单声道 WAV/FLAC，按包读取输入，跨包保留编码器缓存、空白词元和重复词元的解码状态，输出整句文本和有效帧数。v1 使用 `--version v1 --checkpoint runs/v1/full_v1/best.pt`。v2 从检查点配置读取注意力模式和历史倍数。

## 评测与来源

| 模型或阶段 | 完整检查点 SHA-256 |
|---|---|
| v1 最终 | `54c9e4873f464f5f88e998c8841a2cafe92d96294ab5c3593cfbcc4e0098c23d` |
| G3 固定块 | `34e2d05b93711855e4ca4b4ccdcbfc42fbebb6a1fbeb1ac70ae67d22e03651ae` |
| v2 最终（第 12 轮，第 26,364 步） | `9ba6bd0cd7041da909ec16fe7a6f63b9ec29b2c5a2c6f5b3bb43c94aab4a4ac4` |

v2 最终模型在 LibriSpeech 全量测试集上的逐块词错误率（WER）如下。两个测试子集分别为 2,620 和 2,939 句。

| 块长 | test-clean | test-other |
|---|---:|---:|
| 300 毫秒 | 5.474% | 13.478% |
| 360 毫秒 | 5.042% | 12.208% |
| 660 毫秒 | 4.221% | 10.051% |
| 960 毫秒 | 3.882% | 9.455% |

运行独立掩码语义测试和模型探针：

```bash
python v2/eval/test_semantics.py
python v2/eval/check_model_mask.py
python v2/eval/vectorized_parity.py --model-dir assets/SenseVoiceSmall --checkpoint runs/v2/dynamic_selected/best.pt --out runs/parity.json
```

最后一项用固定和切换块长的合成输入，显式比较整句掩码路径和在线路径。指定检查点时采用其实际历史倍数。全量测试的四档共 22,236 次逐句对照，两条路径的词元序列及规范化文本一致。单路设备延迟仍待测量。

源码来自原实验的 v1 项目与 v2 实验目录。v1 的 `model/streaming_sensevoice.py` 保留训练时版本，`streaming_sensevoice_online.py` 为随后修正零帧尾包的在线版本。两代完全相同的数据模块合并在 `data/svstream`。发布版调整了路径与配置读取，提供便携的推理和词表准备入口。v2 的数值诊断按检查点配置严格加载权重。实际运行快照另存为 JSON，数值超参数、训练阶段与历史选模依据保留。[原始与发布文件指纹](SOURCE_SHA256.json)
