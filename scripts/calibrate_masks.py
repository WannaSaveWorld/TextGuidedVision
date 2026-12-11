"""Learn mask quality from fixed candidate sets and score disjoint evaluation images."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as cm
from pycocotools.coco import COCO

from textguided.coco import official_ap, write_json


def load_run(annotations, directory):
    dataset = COCO(str(annotations))
    meta = json.loads((directory / "metrics.json").read_bytes())
    if hashlib.sha256(annotations.read_bytes()).hexdigest() != meta["annotation_sha256"]:
        raise ValueError("Mismatched annotation file and candidate run")
    rows = json.loads((directory / "detections.json").read_bytes())
    prompts = sorted(prompt["label"] for prompt in meta["prompts"])
    return dataset, rows, prompts


def features(rows):
    if not rows:
        return np.empty((0, 7), dtype=float)
    coordinates=np.asarray([d["bbox"] for d in rows])
    sizes=np.asarray([d["segmentation"]["size"] for d in rows])
    masks=[d["segmentation"] for d in rows]
    areas=np.asarray([cm.area(r) for r in masks])
    extents=np.asarray([cm.toBbox(r) for r in masks])
    box_areas=coordinates[:,2:].prod(axis=1).clip(1)
    intersection_size=(np.minimum(coordinates[:,:2]+coordinates[:,2:],extents[:,:2]+extents[:,2:])
                       - np.maximum(coordinates[:,:2], extents[:,:2])).clip(0)
    intersection=intersection_size.prod(axis=1)
    iou=intersection/(box_areas+extents[:,2:].prod(axis=1)-intersection).clip(1)
    box=np.log(np.asarray([d["score"] for d in rows]).clip(.005,1.0))
    mask=np.log(np.asarray([d["mask_score"] for d in rows]).clip(.005,1.0))
    area=np.log((areas+1)/(sizes.prod(axis=1)))
    fill=np.log((areas+1)/box_areas)
    shape=np.abs(np.log((coordinates[:,2]+1)/(coordinates[:,3]+1)))
    return np.column_stack((box,mask,area,fill,iou,shape,area*mask))


def labels(dataset,rows):
    groups=defaultdict(list)
    for index,d in enumerate(rows):
        groups[d["image_id"],d["category_id"]].append(index)
    target=np.zeros(len(rows),dtype=float)
    include=np.ones(len(rows),dtype=bool)
    thresholds=np.linspace(.50, .95, 10)
    for (image,category),ids in groups.items():
        ground=[a for a in dataset.imgToAnns[image] if a["category_id"]==category]
        if not ground:
            continue
        crowd=np.array([bool(a["iscrowd"]) for a in ground],dtype=bool)
        ious=cm.iou([rows[j]["segmentation"] for j in ids],
                    [dataset.annToRLE(a) for a in ground],crowd.astype(int).tolist())
        noncrowd=ious[:,~crowd].max(axis=1) if (~crowd).any() else np.zeros(len(ids))
        target[ids]=(noncrowd[:,None]>=thresholds).mean(axis=1)
        if crowd.any():
            include[ids]=(noncrowd>=.5)|(ious[:,crowd].max(axis=1)<.5)
    return target,include


def fit(x, y, penalty=5):
    if not len(x) or not np.any(y > 0) or not np.any(y < 1):
        raise ValueError("Calibration requires examples with varying mask quality")
    mean=x.mean(axis=0)
    scale=np.maximum(.001,x.std(axis=0))
    z=np.column_stack((np.ones(len(x)),(x-mean)/scale))
    w=np.zeros(z.shape[1])
    regularizer=np.diag([0]+[penalty]*(z.shape[1]-1))
    for _ in range(30):
        p=sigmoid(z@w)
        h=p*(1-p)
        change=np.linalg.solve(z.T@(h[:,None]*z)+regularizer,z.T@(p-y)+regularizer@w)
        w-=change
        if np.max(np.abs(change))<1e-7:
            break
    return mean,scale,w


def sigmoid(logits):
    return 1/(1+np.exp(-np.clip(logits,-35,35)))


def score(x,weights):
    mean,scale,w=weights
    return sigmoid(w[0]+((x-mean)/scale)@w[1:])


def fit_run(args, dataset, rows, prompts):
    target, keep = labels(dataset, rows)
    values = features(rows)[keep]
    mean, scale, coef = fit(values, target[keep])
    write_json(args.model, {
        "feature_version": 1, "mean": mean.tolist(), "scale": scale.tolist(), "coef": coef.tolist(),
        "class_names": prompts, "training_images": sorted(dataset.imgs), "training_candidates": int(keep.sum()),
        "l2_penalty": 5,
    })
    print(f"Fitted on {int(keep.sum())} usable candidates from {len(dataset.imgs)} images")


def evaluate_run(args, dataset, rows, prompts):
    model = json.loads(args.model.read_bytes())
    if model["feature_version"] != 1 or model["class_names"] != prompts:
        raise ValueError("Calibrator feature version or categories do not match")
    if set(model["training_images"]) & set(dataset.imgs):
        raise ValueError("Evaluation images overlap the calibration training set")
    weights = tuple(np.asarray(model[key]) for key in ("mean", "scale", "coef"))
    expected = score(features(rows), weights)
    baseline = [{**d, "score": d["score"] * float(np.clip(d["mask_score"], 0, 1)) ** 2} for d in rows]
    ranked = [{**d, "score": float(p), "detector_score": d["score"]}
              for d, p in zip(rows, expected, strict=True)]
    categories = sorted(k for k, value in dataset.cats.items() if value["name"] in prompts)
    image_ids = sorted(dataset.imgs)
    results = {"images": len(image_ids), "candidates": len(rows), "coco_segm": {}}
    for key, predictions in (("baseline", baseline), ("calibrated", ranked)):
        result = official_ap(dataset, predictions, image_ids, categories, "segm")
        results["coco_segm"][key] = result
        print(key, "AP", result["AP"], "AP50", result["AP50"], "small AP", result["AP_small"])
    write_json(args.output / "metrics.json", results)
    write_json(args.output / "detections.json", ranked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--annotations", type=Path, required=True)
    shared.add_argument("--run", type=Path, required=True)
    shared.add_argument("--model", type=Path, required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("fit", parents=[shared])
    evaluate = actions.add_parser("evaluate", parents=[shared])
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load_run(args.annotations, args.run)
    if args.action == "fit":
        fit_run(args, *data)
    else:
        evaluate_run(args, *data)


if __name__ == "__main__":
    main()
