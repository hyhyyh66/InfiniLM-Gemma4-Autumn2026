# Gemma 4 · 晴天晒太阳队

2026 秋季启元人工智能大赛，推理引擎赛道题目 1。目标是在 [InfiniLM](https://github.com/InfiniTensor/InfiniLM) 中适配 Gemma 4。当前先建立可复现的沐曦 C550 对照测试。

在带有沐曦版 PyTorch 和支持 Gemma 4 的 Transformers 环境运行

```bash
python -u c550_smoke.py
```

脚本不下载权重。依次检查 BF16 矩阵乘法、分组查询注意力与 PyTorch SDPA 的数值差异、逐层嵌入查表，以及四层随机初始化 Gemma 4 文本模型的增量解码和完整前缀计算结果。滑窗宽度为 8，测试覆盖窗口前后及单步、多步查询。

这些是开发阶段的对照测试。正式验收还需要 InfiniLM 实现、E2B / E4B / 31B 预训练权重、多模态用例和设备执行路径审计。
