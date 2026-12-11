"""Evaluate complementary box proposals on the same COCO images."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from textguided.coco import official_ap, write_json
from textguided.core import box_iou, xyxy

if __package__:
    from .rescore_masks import load_run
else:
    from rescore_masks import load_run


def mask_quality(row):
    return float(np.clip(row["mask_score"], 0, 1)) ** 2


def combine(primary, secondary, support_iou=0.50, min_secondary=0.10):
    primary_groups, secondary_groups = defaultdict(list), defaultdict(list)
    for row in primary:
        primary_groups[row["image_id"], row["category_id"]].append(row)
    for row in secondary:
        if row["score"] >= min_secondary:
            secondary_groups[row["image_id"], row["category_id"]].append(row)
    ranked = []
    for row in primary:
        key = row["image_id"], row["category_id"]
        box = xyxy(row["bbox"])
        support = max(
            (other["score"] * overlap for other in secondary_groups[key]
             if (overlap := box_iou(box, xyxy(other["bbox"]))) >= support_iou), default=0.0
        )
        ranked.append({**row, "score": row["score"] * mask_quality(row) * (1 + support)})
    for key, group in secondary_groups.items():
        for row in group:
            box = xyxy(row["bbox"])
            if any(box_iou(box, xyxy(other["bbox"])) >= support_iou for other in primary_groups[key]):
                continue
            ranked.append({**row, "score": 0.55 * row["score"] * mask_quality(row)})
    return ranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--secondary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    digest = sha256(args.annotations.read_bytes()).hexdigest()
    primary_meta, primary = load_run(args.primary, digest)
    secondary_meta, secondary = load_run(args.secondary, digest)
    for key in ("image_ids", "prompts"):
        if primary_meta[key] != secondary_meta[key]:
            raise ValueError(f"Inconsistent {key} across proposal sets")
    coco = COCO(str(args.annotations))
    names = {prompt["label"] for prompt in primary_meta["prompts"]}
    ids = sorted(key for key, value in coco.cats.items() if value["name"] in names)
    merged = combine(primary, secondary)
    baseline = [{**row, "score": row["score"] * mask_quality(row)} for row in primary]
    report = {}
    for name, rows in (("baseline", baseline), ("combined", merged)):
        measures = official_ap(coco, rows, primary_meta["image_ids"], ids, "segm")
        report[name] = {"candidates": len(rows), **measures}
        print(name, f"{len(rows)} candidates", "AP", measures["AP"], "small AP", measures["AP_small"])
    write_json(args.output / "metrics.json", report)
    write_json(args.output / "detections.json", merged)


if __name__ == "__main__":
    main()
