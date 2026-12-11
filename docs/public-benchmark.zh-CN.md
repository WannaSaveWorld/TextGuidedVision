# 公开模型横向对照

所有方法使用相同 160 张 COCO 验证图和 person、bicycle、car、bus、truck、traffic light 六个类别。使用 COCOeval 掩码 AP（IoU 0.50—0.95），每图最多保留 100 个候选。速度为 RTX 5060 上 PyTorch 的单张推理中位数，包含已解码图像的预处理、模型推理和输出掩码后处理。排除文件读写和模型加载。

| 模型及设置 | 掩码 AP | 小目标 AP | P50 |
|---|---:|---:|---:|
| COCO 预训练 YOLO26s-seg，低阈值 0.001 | 36.74% | 16.92% | 9.75 ms |
| Grounding DINO 的上游文本后处理 + SAM 2.1 + 质量重排 | 36.87% | 16.00% | 267.55 ms |
| TextGuidedVision 文本提示 + 质量重排 | 38.28% | 18.33% | 266.03 ms |
| YOLOE-26s-seg 文本提示，低阈值 0.001 | 32.55% | 13.53% | 12.40 ms |

公开 YOLO 系列从置信度 0.001 收集 AP 候选。TextGuidedVision 与上游文本后处理对照均借助同样的权重和 0.25 检测阈值。不同置信度的绝对值未经校准。上游对照使用 Hugging Face 的短语解码逻辑，复用项目的 SAM 2.1 分割和评测代码。

对固定类别的 YOLO26s-seg 对照，TextGuidedVision 的掩码 AP 高 1.54 个百分点，速度明显更慢。每个模型取分数最高的 600 个掩码时，TextGuidedVision 有 274 个高重合（掩码 IoU ≥ 0.75）匹配，YOLO26s-seg 有 263 个。掩码 IoU ≥ 0.50 时分别匹配 376 和 397 个，反映覆盖与高重合质量的取舍。

复现脚本为 scripts/evaluate_public_segmenter.py。YOLOE 文本评测需要额外准备 MobileCLIP2 文本编码器。

## 另一批 120 张图及复核预算

在原 120 张复核图上，同口径掩码 AP 为 TextGuidedVision 35.17%、YOLOE-26s-seg 34.07%、YOLO26s-seg 27.31%。两组图像互不重叠。固定到新 160 张图交由人工查看的前 600 个候选时，YOLOE-26s-seg 有 219 个掩码 IoU ≥ 0.75 的匹配，TextGuidedVision 有 274 个。候选量不代表实际人工时间。

YOLOE 新样本的单图耗时按候选分割阶段计量。六个文本标签预编码一次，模型加载和文本编码均排除在单图延迟之外。硬件结果只适用于本机同类运行设置。

公开模型的本地权重位于 runs/assets。运行 YOLOE 时从含 mobileclip2_b.ts 的资产目录启动，传入脚本和样本的绝对路径。COCO 预训练 YOLO26s-seg 使用同一个评测脚本。
