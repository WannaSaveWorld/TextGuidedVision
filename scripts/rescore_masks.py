import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from pycocotools import mask as coco_mask
from pycocotools.coco import COCO

from textguided.coco import official_ap, write_json


def rerank_masks(primary, secondary, *, mask_power=1.0, secondary_weight=1.0, mask_nms=None):
    adjusted = []
    for detections, weight in ((primary, 1.0), (secondary, secondary_weight)):
        for detection in detections:
            box_score = detection["score"]
            quality = min(1.0, max(0.0, detection["mask_score"]))
            adjusted.append({**detection, "detector_score": box_score,
                             "score": box_score * quality ** mask_power * weight})
    if mask_nms is None:
        return adjusted

    groups = defaultdict(list)
    for detection in adjusted:
        groups[detection["image_id"], detection["category_id"]].append(detection)
    kept = []
    for group in groups.values():
        if len(group) == 1:
            kept.extend(group)
            continue
        group.sort(key=lambda detection: -detection["score"])
        masks = [detection["segmentation"] for detection in group]
        overlaps = coco_mask.iou(masks, masks, [0] * len(masks))
        removed = set()
        for index, detection in enumerate(group):
            if index in removed:
                continue
            kept.append(detection)
            removed.update(other for other in range(index + 1, len(group))
                           if overlaps[index, other] > mask_nms)
    return kept


def load_run(directory, annotation_digest):
    metadata = json.loads((directory / "metrics.json").read_bytes())
    if metadata["annotation_sha256"] != annotation_digest:
        raise ValueError(f"{directory} was evaluated on a different annotation file")
    detections = json.loads((directory / "detections.json").read_bytes())
    return metadata, detections


def main():
    parser = argparse.ArgumentParser(description="Re-rank COCO masks or fuse two prediction sets")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--secondary", type=Path)
    parser.add_argument("--secondary-weight", type=float, default=0.8)
    parser.add_argument("--mask-power", type=float, default=1.0)
    parser.add_argument("--mask-nms", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.secondary_weight <= 1 or not 0 <= args.mask_power <= 10:
        parser.error("Secondary weight must be in (0, 1] and mask power in [0, 10]")
    if args.mask_nms is not None and not 0 < args.mask_nms <= 1:
        parser.error("Mask NMS must be in (0, 1]")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose an empty output directory")
    digest = sha256(args.annotations.read_bytes()).hexdigest()
    meta, primary = load_run(args.primary, digest)
    secondary = []
    if args.secondary is not None:
        other, secondary = load_run(args.secondary, digest)
        if other["image_ids"] != meta["image_ids"] or other["prompts"] != meta["prompts"]:
            raise ValueError("Prediction sets must cover the same images and prompts")
    ranked = rerank_masks(primary, secondary, mask_power=args.mask_power,
                          secondary_weight=args.secondary_weight, mask_nms=args.mask_nms)
    ground_truth = COCO(str(args.annotations))
    categories = {item["name"].casefold(): key for key, item in ground_truth.cats.items()}
    ids = [categories[prompt["label"]] for prompt in meta["prompts"]]
    stats = official_ap(ground_truth, ranked, meta["image_ids"], ids, "segm")
    write_json(args.output / "detections.json", ranked)
    write_json(args.output / "metrics.json", {
        "annotation_sha256": digest, "image_ids": meta["image_ids"], "prompts": meta["prompts"],
        "primary": str(args.primary), "secondary": str(args.secondary) if args.secondary else None,
        "mask_power": args.mask_power, "secondary_weight": args.secondary_weight, "mask_nms": args.mask_nms,
        "detections_kept": len(ranked), "coco_segm": stats,
    })
    print(f"Mask AP {stats['AP']}; small mask AP {stats['AP_small']}; {len(ranked)} detections")


if __name__ == "__main__":
    main()
