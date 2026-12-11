# 小目标遗漏与候选误检复核

切片在旧复核集上新增 148 个候选，其中 2 个通过同类框的一对一匹配，111 个无邻近标注目标，22 个定位重合不足，13 个与其他类别的标注框重合。统计用框 IoU 0.50 判断匹配，并用同类 IoU 0.10 区分无邻近标注与定位不足。无邻近标注的候选需要人工复核才能确认是否是真正误检。

## 验证规模

- 开发集为原 120 张。
- 旧复核集为原先的另 120 张。
- 新复核集从 COCO val2017 排除前两组图像后，按图像 ID 排序并以种子 20261209 抽取 160 张，三组图像互不重叠。
- 所有对照使用相同六类、同一 SAM 2.1 Small 以及 COCOeval 掩码指标。此处的独立性只针对本项目的实验样本选择与轻量排序器训练。

## 方法与结果

**学习掩码排序。** 借鉴 [Mask Scoring R-CNN](https://openaccess.thecvf.com/content_CVPR_2019/html/Huang_Mask_Scoring_R-CNN_CVPR_2019_paper.html) 的质量估计思路，以检测置信度、SAM 质量分、掩码面积、填充率、框掩码 IoU、宽高比及尺度与质量交互项作为输入。用同类真值的掩码 IoU 跨过 COCO 阈值的比例作为监督，拟合带 L2 正则的逻辑模型。开发集中 725 个候选，剔除干扰 crowd 的样本后 534 个用于拟合。推理复用原有候选和掩码。

**融合互补框提议。** 用 [COCO 预训练 YOLO26s](https://docs.ultralytics.com/models/yolo26) 为已知类别提供第二组框，两个分支均由 SAM 2.1 生成掩码。同类框 IoU ≥ 0.50 时给 Grounding DINO 候选增加一致性分数。保留检测分数至少 0.10 且未重叠的 YOLO 提议，以 0.55 权重参与排序。YOLO 预测时收集分数至少 0.05 的候选。这是闭集预训练辅助实验，保持开放词汇模式原样，指标与开放词汇结果分开报告。

| 设置 | 旧复核集掩码 AP | 新 160 张掩码 AP | 新 160 张小目标 AP |
|---|---:|---:|---:|
| 全图 Grounding DINO + SAM 2.1 + 质量平方重排 | 35.17% | 38.28% | 18.33% |
| 学习掩码排序 | 38.63% | 38.15% | 18.57% |
| YOLO26s 单独提议 | 35.09% | 36.44% | 15.85% |
| 双检测器互补提议 | 37.05% | 39.31% | 19.05% |

融合使新复核集候选从 1,030 增到 1,145。两个分支的新复核集单图中位数分别约 266 和 99 ms，分别计时，尚无整条融合管线的延迟数据。学习排序在新图上未提高总体 AP。两种策略仍保留为实验。

## 复现

```powershell
& $py scripts/calibrate_masks.py fit --annotations runs/coco120/annotations.json --run runs/precision-sam2-cli-dev --model runs/calibration.json
& $py scripts/calibrate_masks.py evaluate --annotations runs/coco-fresh160/annotations.json --run runs/precision-fresh160 --model runs/calibration.json --output runs/calibration-fresh-repro
& $py scripts/evaluate_yolo_proposals.py --yolo runs/assets/yolo26s.pt evaluate --images runs/coco-fresh160/images --annotations runs/coco-fresh160/annotations.json --sam2-model runs/assets/sam2.1-hiera-small --prompts person bicycle car bus truck 'traffic light' --threshold .05 --device cuda --skip-oracle --previews 0 --output runs/yolo-fresh-repro
& $py scripts/combine_box_proposals.py --annotations runs/coco-fresh160/annotations.json --primary runs/precision-fresh160 --secondary runs/yolo-fresh-repro --output runs/fusion-fresh-repro
```

YOLO 对照要求已有 Ultralytics 运行环境与官方权重。权重 SHA-256 为 646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b。
