# TextGuidedVision

文本引导实例分割与辅助标注。输入图像和目标词，Grounding DINO Tiny 输出目标框，MobileSAM 或 SAM 2.1 复用单图特征逐批生成实例掩码。结果可导出为 COCO 风格的压缩 RLE 标注，并叠加到原图供复核。

预训练权重来自 [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) 和 [MobileSAM](https://github.com/ChaoningZhang/MobileSAM)。项目实现了文本短语到类别的映射、类内 NMS、掩码导出和两阶段误差诊断。

## 安装

以下命令以 Windows PowerShell 和 CUDA 12.8 版 PyTorch 为例。CPU 环境使用对应的 PyTorch wheel，并传入 --device cpu。

```powershell
python -m venv .venv
$py = './.venv/Scripts/python.exe'
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -e .
& $py -m pip install 'https://codeload.github.com/ChaoningZhang/MobileSAM/zip/f706ad9c4eb7f219c00d9050e46328518ffb65d2'
New-Item -ItemType Directory -Path runs/weights -Force
curl.exe -fL https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt -o runs/weights/mobile_sam.pt
```

## 生成标注

```powershell
& $py -m textguided infer --images 'path/to/images' --prompts person 'car=automobile' 'traffic light' --sam-checkpoint runs/weights/mobile_sam.pt --device cuda --output runs/predictions
```

--images 接受单张图片或平铺目录。--prompts 中等号左侧是导出的类别名，右侧是送入检测器的文本。Grounding DINO Tiny 的预训练版本已固定，可通过 --detector 指向本地模型目录。输出包含 annotations.json、detections.json 与预览图。置信度是检测分数，mask_score 是 SAM 质量估计。标注需要人工复核后进入训练集。

## SAM 2.1 高精度选项

下载已验证的 [SAM 2.1 Hiera Small 权重](https://huggingface.co/facebook/sam2.1-hiera-small/tree/ee5bba1d82bb8749febdf90f45e84b687142ba03)，然后将 infer 或 evaluate 的 --sam-checkpoint 替换为 --sam2-model。

```powershell
& $py -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/sam2.1-hiera-small', revision='ee5bba1d82bb8749febdf90f45e84b687142ba03', local_dir='runs/weights/sam2.1-hiera-small', allow_patterns=['*.json','model.safetensors'])"
& $py -m textguided infer --images 'path/to/images' --prompts person car --sam2-model runs/weights/sam2.1-hiera-small --device cuda --output runs/sam2-preview
```

[精度对照](docs/accuracy.zh-CN.md)记录了两个独立子集上的效果和代价。对 evaluate 生成的预测，可用 scripts/rescore_masks.py 重新排序，也可合并两个分辨率的结果。

```powershell
& $py scripts/rescore_masks.py --annotations runs/coco120/annotations.json --primary runs/sam2-eval --mask-power 2 --output runs/sam2-rerank
```

## 小目标切片定位

可对 infer 或 evaluate 加 --slice-detection。参考 SAHI 的重叠切片定位方法，在全图检测之外对四块重叠区域检测，将结果映射回全图坐标。切片分支排除触及内部切边的框，只补充小候选，同类重复优先保留全图框。SAM 2.1 仍基于原图特征生成掩码。

该选项每图最多额外执行四次定位，适合以召回为优先的离线复核。实验数据见[精度对照](docs/accuracy.zh-CN.md)。[SAHI 原论文](https://arxiv.org/abs/2202.06934)

## COCO 评测

[Public-model benchmark](docs/public-benchmark.zh-CN.md): 38.28% mask AP on 160 held-out COCO val images (six categories), with 266.03 ms median latency on an RTX 5060.

[RTX 5060 上的 COCO 子集实测](docs/results.zh-CN.md)记录了提示词、阈值及真值框对照结果。

```powershell
& $py scripts/prepare_coco.py --output runs/coco120 --count 120 --seed 42
& $py -m textguided evaluate --images runs/coco120/images --annotations runs/coco120/annotations.json --prompts person bicycle car bus truck 'traffic light' --threshold 0.25 --sam-checkpoint runs/weights/mobile_sam.pt --device cuda --output runs/coco120-baseline
& $py -m textguided evaluate --images runs/coco120/images --annotations runs/coco120/annotations.json --prompts 'person=a person' 'bicycle=a bicycle' 'car=a car' 'bus=a bus' 'truck=a truck' 'traffic light=a traffic light' --threshold 0.25 --sam-checkpoint runs/weights/mobile_sam.pt --device cuda --output runs/coco120-article-content
```

--source 可直接使用已下载的官方 COCO 2017 标注 ZIP 或 instances_val2017.json。评测只覆盖显式指定的类别，图片来自总体验证集的固定种子随机抽样，保留没有目标类的图片。无样本的切片指标记为 null。加冠词的对照可使用 --token-pooling all 将冠词一并计入类别分数。默认 content 仍将冠词送入模型，但从类别分数池化中剔除开头的 a、an、the。阈值对照沿用基线提示词，将 --threshold 改为 0.40 并指定新的输出目录。COCO 图像与标注归属以 [COCO 官方说明](https://cocodataset.org/#download) 为准，数据和模型权重留在 runs/ 下。

- **端到端指标**。官方 COCOeval 计算检测框和掩码 AP。AP 受候选框最低阈值和每图保留上限影响。更改提示词或阈值时应报告完整配置。
- **真值框诊断**。按同类别、框 IoU ≥ 0.5 做分数优先一对一匹配。在相同匹配实例上，比较预测框与真值框生成掩码的平均 IoU。全体真值框的结果另行记录，以免把匹配样本上的结论外推到漏检实例。
- **错误样本**。bad_cases.json 记录漏检、未匹配预测及匹配后掩码 IoU < 0.5 的实例。诊断匹配排除 crowd 标注，与官方 COCOeval 的 crowd 处理口径不同。
- **速度与显存**。延迟覆盖已解码图像的文本定位、分割和 CPU 端后处理，包括 GPU 同步，剔除文件读写、模型加载、预热与真值框对照。显存统计为 PyTorch peak allocated。

[辅助标注实测](docs/annotation-trial.zh-CN.md)提供候选掩码核查与人工计时复现步骤。

[候选误检与新样本验证](docs/proposal-validation.zh-CN.md)记录了质量排序器与双检测器提议对照。

运行本地测试。

```powershell
& $py -m unittest discover -s tests -v
```
