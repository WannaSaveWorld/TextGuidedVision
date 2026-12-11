import argparse
import base64
import io
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
from pycocotools import mask as masks
from pycocotools.coco import COCO


def as_data_url(data, kind):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode("ascii")


def mask_url(mask):
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[mask.astype(bool)] = (48, 169, 255, 210)
    output = io.BytesIO()
    Image.fromarray(rgba).save(output, format="PNG", optimize=True)
    return as_data_url(output.getvalue(), "png")


def main():
    parser = argparse.ArgumentParser(description="Build an offline timed person-annotation trial")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=219)
    args = parser.parse_args()
    coco = COCO(str(args.annotations))
    person, = coco.getCatIds(catNms=["person"])
    predictions = json.loads(args.detections.read_bytes())
    by_image = {}
    for d in predictions:
        if d["category_id"] == person and d["score"] >= 0.4:
            by_image.setdefault(d["image_id"], []).append(d)
    groups = {1: [], 2: []}
    for item in coco.imgs.values():
        people = [a for a in coco.imgToAnns[item["id"]] if a["category_id"] == person]
        if len(people) in groups and all(not a["iscrowd"] and a["area"] >= 1024 for a in people):
            groups[len(people)].append(item)
    rng = random.Random(args.seed)
    pairs = []
    for count, options in groups.items():
        if len(options) < 4:
            raise ValueError(f"Too few eligible images with {count} people")
        choices = rng.sample(sorted(options, key=lambda item: item["id"]), 4)
        pairs.extend([choices[:2], choices[2:]])
    cases = []
    for number, pair in enumerate(pairs):
        rng.shuffle(pair)
        for j, item in enumerate(pair):
            assisted = (number + j) % 2 == 1
            content = (args.images / item["file_name"]).read_bytes()
            proposals = by_image.get(item["id"], []) if assisted else []
            cases.append({"id": item["id"], "width": item["width"], "height": item["height"],
                          "assisted": assisted, "image": as_data_url(content, "jpeg"),
                          "masks": [mask_url(masks.decode(d["segmentation"])) for d in proposals]})
    template = Path(__file__).with_name("annotation_trial.html").read_text(encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("/* GENERATED_CASES */", json.dumps(cases)),
                           encoding="utf-8")
    print(f"Prepared {len(cases)} distinct images | {args.output}")


if __name__ == "__main__":
    main()
