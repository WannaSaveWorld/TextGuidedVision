import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from pycocotools import mask as masks
from pycocotools.coco import COCO


def load(path):
    return json.loads(Path(path).read_bytes())


def counts_for_image(coco, image_id, detections, categories):
    gt = [a for a in coco.imgToAnns[image_id] if a["category_id"] in categories]
    values = Counter()
    for category in categories:
        refs = [a for a in gt if a["category_id"] == category]
        preds = sorted((d for d in detections if d["category_id"] == category), key=lambda d: -d["score"])
        values["target"] += sum(not a["iscrowd"] for a in refs)
        if not preds:
            continue
        overlap = masks.iou([d["segmentation"] for d in preds], [coco.annToRLE(a) for a in refs],
                            [int(a["iscrowd"]) for a in refs]) if refs else None
        unused = {i for i, ann in enumerate(refs) if not ann["iscrowd"]}
        for index, _ in enumerate(preds):
            ranked = [(overlap[index, j], j) for j in unused if overlap[index, j] >= 0.5]
            if ranked:
                iou, chosen = max(ranked)
                unused.remove(chosen)
                values["match75" if iou >= 0.75 else "match50_only"] += 1
            elif refs and any(a["iscrowd"] and overlap[index, j] >= 0.5 for j, a in enumerate(refs)):
                values["ignored_crowd"] += 1
            else:
                values["unmatched"] += 1
    values["missed"] = values["target"] - values["match75"] - values["match50_only"]
    return values


def audit(args):
    coco = COCO(str(args.annotations))
    categories = {coco_name: next(k for k, c in coco.cats.items() if c["name"] == coco_name)
                  for coco_name in args.classes}
    by_image = defaultdict(list)
    for row in load(args.detections):
        if row["image_id"] not in coco.imgs:
            raise ValueError("Detections and annotations cover different images")
        if row["score"] >= args.min_score:
            by_image[row["image_id"]].append(row)
    totals = Counter()
    for image_id in coco.imgs:
        totals.update(counts_for_image(coco, image_id, by_image[image_id], categories.values()))
    print(json.dumps({"images": len(coco.imgs), "min_score": args.min_score, **totals}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure review workload proxies with COCO instance masks")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--detections", required=True)
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--min-score", type=float, default=0.25)
    audit(parser.parse_args())
