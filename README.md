# Transformer 德英翻译

这是一个面向本科毕业设计与 Transformer 原理学习的简易神经机器翻译项目。项目不依赖 PyTorch 内置的 `nn.Transformer`，而是从基础模块实现编码器—解码器 Transformer，并在 Multi30K/WMT16 多模态翻译任务的德语—英语平行语料上完成训练、验证、BLEU 评估和注意力可视化。

## 主要功能

- Moses 分词与联合 BPE 子词编码
- 基于 token 数量的动态批处理
- 正弦位置编码与词嵌入
- 缩放点积多头注意力
- 6 层编码器与 6 层解码器
- Decoder 因果掩码和 Encoder–Decoder 交叉注意力
- 标签平滑交叉熵、Adam 优化器与 Noam 学习率调度
- 验证集早停、TensorBoard 日志与最佳模型保存
- 贪心解码、BLEU-1 评估和注意力热力图

## 模型配置

| 参数 | 默认值 |
| --- | ---: |
| 最大序列长度 | 128 |
| 隐藏维度 `d_model` | 512 |
| 前馈层维度 | 2048 |
| 注意力头数 | 8 |
| Encoder / Decoder 层数 | 6 / 6 |
| Dropout | 0.1 |
| 标签平滑 | 0.1 |
| Warmup steps | 4000 |
| 训练轮数 | 20 |

## 项目结构

```text
.
├── transformer_带bleu.ipynb   # 推荐入口：完整实验流程与运行输出
├── transformer_带bleu.py      # Notebook 导出的完整 Python 实现
├── data_multi30k.py           # Moses 分词脚本
├── data_multi30k.sh           # 分词、BPE 训练与编码流水线
├── requirements.txt
└── wmt16/
    ├── train.de / train.en    # 训练集原文
    ├── val.de / val.en        # 验证集原文
    ├── test.de / test.en      # 测试集原文
    ├── *_src.bpe / *_trg.bpe  # 已处理的 BPE 数据
    ├── bpe.20000              # BPE codes
    └── vocab                  # 联合词表
```

模型权重 `best.ckpt` 和 `epoch125-step132426.ckpt` 可放在项目根目录供本地实验使用，但已由 `.gitignore` 排除，避免超过代码托管平台的单文件限制。

## 环境安装

建议使用 Python 3.10 或 3.11，并按本机 CUDA 版本安装合适的 PyTorch。随后安装其余依赖：

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`fastBPE` 和数据预处理脚本在 Linux、WSL 或 Git Bash 环境下更容易使用。仅阅读模型或运行已完成的 Notebook 单元时，可以暂不重新生成数据。

## 运行方式

推荐启动 JupyterLab 后按章节运行最新版 Notebook：

```bash
jupyter lab transformer_带bleu.ipynb
```

也可以执行导出的脚本：

```bash
python transformer_带bleu.py
```

该脚本保留了 Notebook 的端到端执行顺序，会初始化数据、训练 20 轮、评估并加载根目录下的 `best.ckpt` 做翻译演示。完整训练建议使用支持 CUDA 的 GPU；如果只想推理，请在 Notebook 中从数据、模型定义和 checkpoint 加载相关单元开始执行。

## 重新预处理数据

仓库已经包含可直接读取的 BPE 文件。如需从原始德英语料重新生成，在 Bash 环境中运行：

```bash
bash data_multi30k.sh wmt16 wmt16_cut de en
```

脚本会依次完成 Moses 分词、联合学习 20,000 个 BPE merge operations，并生成训练、验证和测试所需的 `*_src.bpe`、`*_trg.bpe`、`bpe.20000` 与 `vocab`。

## 数据与复现说明

- 数据来源：WMT16 Multimodal Translation Task / Multi30K 德英平行语料。
- 当前数据规模约为 29,000 对训练样本、1,014 对验证样本和 1,000 对测试样本；预处理时会跳过空行。
- 数据集缓存会写入 `wmt16/.cache/`，训练日志写入 `runs/`，两者均不会提交到 Git。
- 代码固定随机种子为 42，但 GPU、PyTorch 版本和硬件差异仍可能造成结果波动。

## 实现流程

```text
德语句子
  → Moses 分词
  → BPE 子词编码
  → Encoder（自注意力 + 前馈网络）
  → Decoder（因果自注意力 + 交叉注意力 + 前馈网络）
  → 线性层与 Softmax
  → 贪心解码
  → 英语句子 / BLEU / 注意力热力图
```
