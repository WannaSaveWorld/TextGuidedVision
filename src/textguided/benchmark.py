from pathlib import Path
from time import perf_counter
from collections import Counter
import hashlib

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from .coco import diagnose, official_ap, prediction, write_json
from .core import BoxHit, Instance, clip_box, segment_image, xyxy
from .visuals import overlay
from .models import GROUNDING_MODEL, GROUNDING_REVISION


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def summarize_times(values):
    return {"p50_ms": round(float(np.percentile(values, 50)), 2),
            "p95_ms": round(float(np.percentile(values, 95)), 2)}


def mask_iou(first, second):
    union = np.count_nonzero(first | second)
    return float(np.count_nonzero(first & second) / union) if union else 0.0


def evaluate(args, backend, prompts):
    ground_truth = COCO(str(args.annotations))
    metadata = ground_truth.loadImgs(sorted(ground_truth.getImgIds()))
    if not metadata:
        raise ValueError("The COCO annotation file has no images")
    category_names = {item["name"].casefold(): item["id"] for item in ground_truth.cats.values()}
    unknown = {item.label for item in prompts} - category_names.keys()
    if unknown:
        raise ValueError(f"Prompts need COCO category names before '=': {', '.join(sorted(unknown))}")
    category_ids = {item.label: category_names[item.label] for item in prompts}
    all_ids = [item["id"] for item in metadata]
    for item in metadata:
        if not (args.images / item["file_name"]).is_file():
            raise FileNotFoundError(f"Missing image {item['file_name']}; use the matching COCO subset JSON")
    for _ in range(args.warmup):
        image = read_rgb(args.images / metadata[0]["file_name"])
        segment_image(image, prompts, backend, args.threshold, args.nms, args.limit)
    all_preds, missed_rows, times = [], [], []
    counts = Counter()
    truth_ious, paired_truth_ious, paired_det_ious = [], [], []
    peak = 0.0
    for index, item in enumerate(metadata, 1):
        image = read_rgb(args.images / item["file_name"])
        if image.size != (item["width"], item["height"]):
            raise ValueError(f"Image dimensions disagree with COCO: {item['file_name']}")
        backend.synchronize()
        backend.reset_memory()
        start = perf_counter()
        instances = segment_image(image, prompts, backend, args.threshold, args.nms, args.limit)
        backend.synchronize()
        times.append((perf_counter() - start) * 1000)
        peak = max(peak, backend.peak_memory_mib() or 0)
        detections = [prediction(item["id"], category_ids[x.hit.label], x) for x in instances]
        all_preds.extend(detections)
        gt = [ann for ann in ground_truth.imgToAnns[item["id"]]
              if ann["category_id"] in category_ids.values()]
        normal = [ann for ann in gt if not ann.get("iscrowd", 0)]
        counts["targets"] += len(normal)
        pairs, missed, unmatched = diagnose(gt, detections, 0.5)
        counts["matched"] += len(pairs)
        counts["detections"] += len(detections)
        counts["unmatched"] += len(unmatched)
        oracle_by_id = {}
        if not args.skip_oracle:
            oracle_candidates = [(ann, clip_box(xyxy(ann["bbox"]), image.size)) for ann in normal]
            oracle_candidates = [(ann, box) for ann, box in oracle_candidates if box is not None]
            masks = backend.masks(image, [box for _, box in oracle_candidates])
            for (ann, _), (mask, _) in zip(oracle_candidates, masks, strict=True):
                oracle_by_id[ann["id"]] = mask_iou(mask, ground_truth.annToMask(ann).astype(bool))
            truth_ious.extend(oracle_by_id.values())
        weak_masks = []
        for det_index, ann_id in pairs:
            truth = ground_truth.annToMask(ground_truth.anns[ann_id]).astype(bool)
            overlap = mask_iou(instances[det_index].mask, truth)
            if overlap < 0.5:
                weak_masks.append({"detection_index": det_index, "annotation_id": ann_id, "mask_iou": round(overlap, 4)})
            if ann_id in oracle_by_id:
                paired_det_ious.append(overlap)
                paired_truth_ious.append(oracle_by_id[ann_id])
        if missed or unmatched or weak_masks:
            missed_rows.append({"image_id": item["id"], "file_name": item["file_name"],
                                "missed_annotation_ids": missed, "unmatched_detection_indices": unmatched,
                                "weak_masks": weak_masks})
            if len(missed_rows) <= args.previews:
                label = {ident: name for name, ident in category_ids.items()}
                truth_instances = []
                for ann in normal:
                    box = clip_box(xyxy(ann["bbox"]), image.size)
                    if box:
                        truth_instances.append(Instance(BoxHit(label[ann["category_id"]], box, 1.0),
                                                        ground_truth.annToMask(ann).astype(bool), 1.0))
                overlay(image, instances, args.output / "previews" / f"{item['id']}_prediction.jpg")
                overlay(image, truth_instances, args.output / "previews" / f"{item['id']}_ground_truth.jpg")
        if index % 20 == 0 or index == len(metadata):
            print(f"Evaluated {index}/{len(metadata)} images", flush=True)
    def ratio(numerator, denominator):
        return round(numerator / denominator, 6) if denominator else None

    def mean(values):
        return round(float(np.mean(values)), 6) if values else None

    ids = sorted(category_ids.values())
    metrics = {
        "runtime": backend.runtime(),
        "annotation_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
        "image_ids": all_ids, "images": len(all_ids), "prompts": [item.__dict__ for item in prompts],
        "config": {"threshold": args.threshold, "nms_iou": args.nms, "max_detections": args.limit,
                   "detector_size": args.detector_size, "mask_batch": args.mask_batch, "warmup": args.warmup,
                   "token_pooling": args.token_pooling,
                   "oracle_enabled": not args.skip_oracle, "detector": args.detector,
                   "detector_revision": GROUNDING_REVISION if args.detector == GROUNDING_MODEL else None,
                   "sam_checkpoint_sha256":
                   hashlib.sha256(args.sam_checkpoint.read_bytes()).hexdigest()},
        "coco_bbox": official_ap(ground_truth, all_preds, all_ids, ids, "bbox"),
        "coco_segm": official_ap(ground_truth, all_preds, all_ids, ids, "segm"),
        "diagnostics": {
            "noncrowd_targets": counts["targets"], "matched_targets": counts["matched"],
            "detected_instances": counts["detections"], "unmatched_detections": counts["unmatched"],
            "box_recall_iou50": ratio(counts["matched"], counts["targets"]),
            "miss_rate_iou50": ratio(counts["targets"] - counts["matched"], counts["targets"]),
            "oracle_box_masks": len(truth_ious), "oracle_all_mean_mask_iou": mean(truth_ious),
            "paired_masks": len(paired_det_ious), "predicted_box_mean_mask_iou_paired": mean(paired_det_ious),
            "oracle_box_mean_mask_iou_paired": mean(paired_truth_ious),
        },
        "latency": {**summarize_times(times), "peak_pytorch_allocated_mib": peak or None},
    }
    write_json(args.output / "detections.json", all_preds)
    write_json(args.output / "bad_cases.json", missed_rows)
    write_json(args.output / "metrics.json", metrics)
    print(f"Mask AP {metrics['coco_segm']['AP']}; box recall {metrics['diagnostics']['box_recall_iou50']}")
