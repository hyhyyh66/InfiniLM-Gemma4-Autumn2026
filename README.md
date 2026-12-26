# Gemma 4 · 晴天晒太阳队

2026 秋季启元人工智能大赛，推理引擎赛道题目 1。目标是在 [InfiniLM](https://github.com/InfiniTensor/InfiniLM) 中适配 Gemma 4。

| 入口 | 当前进展 |
|---|---|
| [InfiniLM 开发分支](https://github.com/hyhyyh66/InfiniLM-Gemma4-Autumn2026/tree/gemma4-dev/csrc/models/gemma4) | C++ 配置解析、分块 KV 缓存读写规划、权重清单校验 |
| [权重检查复现方法](https://github.com/hyhyyh66/InfiniLM-Gemma4-Autumn2026/tree/gemma4-dev/test/models/gemma4) | 在本地检查三种模型的 safetensors 文件头，无需把权重载入显存 |
| [测试记录](RESULTS.md) | C550 随机小模型实测、权重元数据核验、E2B 缓存数据检查 |

## 准备模型文件

Linux 环境下可运行 `python fetch_models.py --root /data/models --models E2B`。省略
`--models E2B` 将依次下载 E2B、E4B、31B，合计约 88.88 GB。仅在有权使用模型的环境运行。
文件清单见 [gemma4_files.json](gemma4_files.json)。程序优先访问 ModelScope，
失败时也会尝试固定版本的 Hugging Face。每个文件在本地验证后才移入模型目录。
重跑相同命令可复用完整分块。单项 READY 表示该模型的文件已通过校验。

## 在 C550 上复现组件测试

在带有沐曦版 PyTorch 和支持 Gemma 4 的 Transformers 环境运行

```bash
python -u c550_smoke.py
python -u c550_multimodal.py
```

脚本不下载权重。依次检查 BF16 矩阵乘法、分组查询注意力与 PyTorch SDPA 的数值差异、逐层嵌入查表，以及四层随机初始化 Gemma 4 文本模型的增量解码和完整前缀计算结果。滑窗宽度为 8，测试覆盖窗口前后及单步、多步查询。

多模态脚本为同一个随机初始化模型提供合成图像块和音频特征。它检查重复运行的一致性，并确认替换为零输入后，最后一个位置的文本 logits 发生变化。

## 核验正式用例

从[赛题说明](https://gxtctab8no8.feishu.cn/wiki/JC9cwbnV6idBfxkDbwCcqdIPnEg)取得参考测试包并解压。用 `PKG` 指向含有 `assets` 和 `scripts` 的目录。官方素材、模型权重和生成答案不随仓库分发。

```bash
python -m unittest test_eval_matrix
python eval_matrix.py "$PKG"
python eval_matrix.py "$PKG" --port 8000 --commands results/hf
python eval_matrix.py "$PKG" --port 8001 --commands results/engine
python eval_matrix.py "$PKG" --compare results/hf results/engine
```

`--commands` 仅打印官方脚本的运行命令。分别在本地参考服务和待测服务加载对应模型后执行相应命令，服务与脚本应能访问同一媒体路径。两组结果齐备后再运行 `--compare`。比较工具核对用例 ID、输入、请求错误、文本必含子串和完整输出字符串。它不能替代逐 token 对齐、设备执行跟踪或官方评分。

## 直接运行 Transformers 参考模型

在包含沐曦版 PyTorch、支持 Gemma 4 的 Transformers、Pillow、SciPy 和 SoundFile 的环境下运行。模型目录默认为 `/data/models`，其下每个子目录名与模型 ID 的末段一致。前两条命令分别检查测试逻辑和三种模型的真实输入。后两条需要一张 C550，每次加载一个模型。

```bash
python -m unittest test_fetch_models test_eval_matrix test_c550_reference
HF_HUB_OFFLINE=1 python c550_reference.py "$PKG" --check-inputs
HF_HUB_OFFLINE=1 python c550_reference.py "$PKG" results/direct --model gemma-4-E2B-it
HF_HUB_OFFLINE=1 python c550_reference.py "$PKG" results/direct --model gemma-4-E4B-it
```

输入检查在本地加载处理器、渲染聊天模板、解码媒体、检查必需字段和文本掩码。生成时用 BF16、贪心解码和 KV 缓存，记录输出词元、解码文本、耗时和分配显存峰值。重新测试请换空输出目录。脚本直接调用 Transformers，耗时不含 HTTP 和预处理开销。此路径仅用于建立参考结果，正式评测使用主办方脚本。单卡脚本不加载 31B。

## 下一阶段

在开发分支实现 InfiniLM 模型注册、实际权重绑定及 C550 前向计算。对 E2B、E4B、31B 运行固定集并检查中间张量驻留情况，通过正确性后再测吞吐、首 token 延迟、预填充时间和显存。
