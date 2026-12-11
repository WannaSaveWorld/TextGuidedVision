import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .core import box_iou, xywh, xyxy


def encode_mask(mask):
    encoded = coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))
    return {"size": [int(x) for x in encoded["size"]], "counts": encoded["counts"].decode("ascii")}


def decode_mask(encoded):
    return coco_mask.decode(encoded).astype(bool)


def prediction(image_id, category_id, instance):
    return {
        "image_id": image_id, "category_id": category_id,
        "bbox": xywh(instance.hit.xyxy), "score": instance.hit.score,
        "segmentation": encode_mask(instance.mask), "mask_score": instance.mask_score,
    }


def annotation_from_prediction(det, annotation_id):
    rle = det["segmentation"]
    return {
        "id": annotation_id, "image_id": det["image_id"], "category_id": det["category_id"],
        "bbox": coco_mask.toBbox(rle).tolist(), "area": int(coco_mask.area(rle)),
        "segmentation": rle, "iscrowd": 0, "score": det["score"], "mask_score": det["mask_score"],
    }


def diagnose(ground_truth, detections, threshold):
    remaining = {ann["id"]: ann for ann in ground_truth if not ann.get("iscrowd", 0)}
    pairs, unmatched = [], []
    for index in sorted(range(len(detections)), key=lambda i: -detections[i]["score"]):
        det = detections[index]
        candidates = [
            (box_iou(xyxy(det["bbox"]), xyxy(ann["bbox"])), ann_id)
            for ann_id, ann in remaining.items() if ann["category_id"] == det["category_id"]
        ]
        overlap, ann_id = max(candidates, default=(0.0, None))
        if ann_id is not None and overlap >= threshold:
            pairs.append((index, ann_id))
            del remaining[ann_id]
        else:
            unmatched.append(index)
    return pairs, list(remaining), unmatched


def official_ap(ground_truth, detections, ids, categories, kind):
    fields = {"image_id", "category_id", "score", "segmentation" if kind == "segm" else "bbox"}
    if kind == "segm":
        detections = [item for item in detections if coco_mask.area(item["segmentation"]) > 0]
    results = [{key: item[key] for key in fields} for item in detections]
    # COCO.loadRes indexes the first result, so an empty run needs an explicit empty COCO result object.
    console = io.StringIO()
    with redirect_stdout(console):
        if results:
            result_set = ground_truth.loadRes(results)
        else:
            result_set = COCO()
            result_set.dataset = {
                "images": [ground_truth.imgs[i] for i in ids],
                "categories": [ground_truth.cats[i] for i in categories],
                "annotations": [],
            }
            result_set.createIndex()
        evaluator = COCOeval(ground_truth, result_set, kind)
        evaluator.params.imgIds = ids
        evaluator.params.catIds = categories
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    values = [round(float(x), 6) if x >= 0 else None for x in evaluator.stats]
    return dict(zip(("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
                     "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"), values, strict=True))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
