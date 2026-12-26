# Gemma 4 · 晴天晒太阳队

2026 秋季启元人工智能大赛，推理引擎赛道题目 1。目标是在 [InfiniLM](https://github.com/InfiniTensor/InfiniLM) 中适配 Gemma 4。

| 入口 | 当前进展 |
|---|---|
| [InfiniLM 开发分支](https://github.com/hyhyyh66/InfiniLM-Gemma4-Autumn2026/tree/gemma4-dev/csrc/models/gemma4) | C++ 配置解析、混合注意力 KV 布局、权重清单校验 |
| [权重检查复现方法](https://github.com/hyhyyh66/InfiniLM-Gemma4-Autumn2026/tree/gemma4-dev/test/models/gemma4) | 在本地检查三种模型的 safetensors 文件头，无需把权重载入显存 |
| [第一轮测试记录](RESULTS.md) | C550 随机小模型实测、真实权重元数据核验、已知限制 |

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

## 下一阶段

在开发分支实现 InfiniLM 模型注册、实际权重绑定及 C550 前向计算。对 E2B、E4B、31B 运行固定集并检查中间张量驻留情况，通过正确性后再测吞吐、首 token 延迟、预填充时间和显存。
