# 辅助标注实测

## 候选掩码核查

在 120 张 COCO 留出图、六个类别、287 个非 crowd 实例上，按检测分数从高到低对同类掩码进行一对一匹配。下表比较同一 Grounding DINO 阈值 0.25 下的 MobileSAM 与 SAM 2.1 原始排序。掩码 IoU ≥ 0.75 代表高重合候选，仍需人工复核。

| 分割后端 | 高重合候选 | IoU 0.50～0.75 的匹配 | 未匹配真值 | 未匹配预测 | crowd 忽略 |
|---|---:|---:|---:|---:|---:|
| MobileSAM | 149 | 77 | 61 | 279 | 77 |
| SAM 2.1 Small | 170 | 70 | 47 | 265 | 77 |

这组统计衡量预标注候选覆盖与重合度，人工编辑耗时单独计量。未匹配真值按掩码 IoU 0.50 定义。

## 人工计时

从零标注和编辑预标注分别使用四张不同照片，按每图行人实例数配对。两组各有六个非 crowd 行人实例。题目顺序交替调整，尽量减少顺序影响。实验仅评测行人，图像不重复呈现给同一标注者。

加载完图像后自动开始逐图计时，点击「完成此图」记录时间。所有题目完成后下载 JSON，保留逐图时间和最终掩码。用标注真值计算各组用时中位数、漏标和掩码重合度。建议一次完成，避免中途切换窗口干扰时间。

```powershell
& $py scripts/make_annotation_trial.py --annotations runs/coco-holdout120/annotations.json --detections runs/precision-sam2-cli-holdout/detections.json --images runs/coco-holdout120/images --output runs/annotation-trial/行人标注计时.html
& $py scripts/grade_annotation_trial.py --annotations runs/coco-holdout120/annotations.json --record path/to/annotation-trial.json
```

人工时间与最终掩码结果待标注者实际完成后记录。程序测试生成的记录仅用于验证页面与评分流程。
