import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
import torch
from ultralytics import YOLO, YOLOE

from textguided.coco import encode_mask, official_ap, write_json

CLASSES = ("person", "bicycle", "car", "bus", "truck", "traffic light")


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--weights",type=Path,required=True)
    cli.add_argument("--dataset",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--conf",type=float,default=.001)
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    truth=COCO(str(args.dataset/"annotations.json"))
    ids=sorted(truth.imgs)
    cat_names={row["name"]:key for key,row in truth.cats.items()}
    text_model=args.weights.name.startswith("yoloe")
    model=(YOLOE if text_model else YOLO)(str(args.weights))
    if text_model:
        names=list(CLASSES)
        model.set_classes(names,model.get_text_pe(names))
    model_cat={int(idx):cat_names[name] for idx,name in model.names.items() if name in CLASSES}
    if set(model_cat.values())!={cat_names[name] for name in CLASSES}:
        raise ValueError(f"Unexpected checkpoint labels: {model.names}")

    def frame(item):
        with Image.open(args.dataset/"images"/item["file_name"]) as image:
            bgr=np.asarray(image.convert("RGB"))[:,:,::-1].copy()
        torch.cuda.synchronize()
        start=perf_counter()
        result=model.predict(bgr,imgsz=640,classes=list(model_cat),conf=args.conf,
                             max_det=100,retina_masks=True,device=0,verbose=False)[0]
        if result.masks is not None:
            masks=result.masks.data.to(dtype=torch.bool).cpu().numpy()
            cls=result.boxes.cls.tolist()
            confidence=result.boxes.conf.tolist()
            assert masks.shape[1:]==(item["height"],item["width"])
        else:
            masks,cls,confidence=[],[],[]
        torch.cuda.synchronize()
        latency=(perf_counter()-start)*1000
        rows=[{"image_id":item["id"],"category_id":model_cat[int(c)],"score":float(s),
               "segmentation":encode_mask(mask)} for mask,c,s in zip(masks,cls,confidence,strict=True)
              if mask.any()]
        return rows,latency

    for _ in range(3):
        frame(truth.imgs[ids[0]])
    predictions,times=[],[]
    torch.cuda.reset_peak_memory_stats()
    for index,key in enumerate(ids,1):
        rows,elapsed=frame(truth.imgs[key])
        predictions.extend(rows)
        times.append(elapsed)
        if index%40==0:
            print(f"Processed {index}/{len(ids)}",flush=True)
    all_scores=official_ap(truth,predictions,ids,sorted(model_cat.values()),"segm")
    thresholded=[row for row in predictions if row["score"]>=.25]
    matched_scores=official_ap(truth,thresholded,ids,sorted(model_cat.values()),"segm")
    report={"model":args.weights.name,"prompt_mode":"text" if text_model else "COCO pretrained",
            "images":len(ids),"image_ids":ids,"classes":CLASSES,"confidence_floor":args.conf,
            "all_candidates":len(predictions),"mask_AP_at_floor":all_scores,
            "candidates_at_025":len(thresholded),"mask_AP_at_025":matched_scores,
            "p50_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95)),
            "peak_pytorch_mib":torch.cuda.max_memory_allocated()/1048576}
    write_json(args.output/"detections.json",predictions)
    write_json(args.output/"metrics.json",report)
    print(report["model"],"AP low",all_scores["AP"],"AP .25",matched_scores["AP"],
          "small AP .25",matched_scores["AP_small"],"P50",report["p50_ms"],flush=True)


if __name__=="__main__":
    main()
