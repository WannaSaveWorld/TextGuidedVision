import argparse
from collections import Counter, defaultdict
import json
import math
from statistics import median

from pycocotools import mask as masks
from pycocotools.coco import COCO

from audit_annotation_candidates import counts_for_image, load


def main():
    parser = argparse.ArgumentParser(description="Grade downloaded annotation trial results")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--record", required=True)
    args = parser.parse_args()
    coco = COCO(args.annotations)
    person, = coco.getCatIds(catNms=["person"])
    times = defaultdict(list)
    totals = defaultdict(Counter)
    seen = set()
    for row in load(args.record)["results"]:
        image_id = row["image_id"]
        seconds = row["seconds"]
        if image_id in seen or not isinstance(row["assisted"], bool) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid or repeated trial record")
        seen.add(image_id)
        meta = coco.imgs[image_id]
        size = [meta["height"], meta["width"]]
        detections = []
        for mask in row["masks"]:
            rle_counts = mask["counts"]
            if mask["size"] != size or sum(rle_counts) != size[0] * size[1]:
                raise ValueError(f"Mask shape does not match image {image_id}")
            encoded = masks.frPyObjects(mask, *size)
            detections.append({"category_id": person, "score": 1.0, "segmentation": encoded})
        condition = "assisted" if row["assisted"] else "from_scratch"
        totals[condition].update(counts_for_image(coco, image_id, detections, [person]))
        times[condition].append(seconds)
    if len(seen) != 8 or sorted(map(len, times.values())) != [4, 4]:
        raise ValueError("The trial must include four completed images per condition")
    summary = {mode: {"images": len(values), "median_seconds": round(median(values), 2), **totals[mode]}
               for mode, values in times.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
