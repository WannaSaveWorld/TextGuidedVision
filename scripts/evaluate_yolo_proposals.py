import argparse
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from textguided.__main__ import parser
from textguided.benchmark import evaluate
from textguided.core import BoxHit, parse_prompts
from textguided.models import GroundedSAM2


class YoloSAM2(GroundedSAM2):
    def __init__(self, args, checkpoint, prompts):
        super().__init__(args.sam2_model,args.detector,args.device,args.detector_size,args.mask_batch,args.token_pooling)
        del self.detector, self.processor
        self.yolo = YOLO(str(checkpoint))
        names = {str(name).casefold(): idx for idx,name in self.yolo.names.items()}
        unknown = {p.label for p in prompts} - names.keys()
        if unknown:
            raise ValueError(f"YOLO profile only supports its pretrained categories: {unknown}")
        self.classes = [names[p.label] for p in prompts]
        self.imgsz = args.detector_size

    def detect(self, image, prompts, threshold):
        bgr = np.asarray(image)[:,:,::-1].copy()
        result = self.yolo.predict(bgr, imgsz=self.imgsz, conf=threshold, classes=self.classes,
                                   device=str(self.device), verbose=False)[0]
        return [BoxHit(str(result.names[int(cls)]),tuple(coords),float(score))
                for cls,coords,score in zip(result.boxes.cls.tolist(),result.boxes.xyxy.tolist(),
                                           result.boxes.conf.tolist(),strict=True)]

    def runtime(self):
        return {**super().runtime(),"proposal_backend":"COCO-pretrained YOLO26s"}


def main():
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--yolo", type=Path, required=True)
    setup, rest = options.parse_known_args()
    args = parser().parse_args(rest)
    if args.action != "evaluate" or args.sam2_model is None:
        options.error("The proposal experiment requires evaluate and --sam2-model")
    args.sam_checkpoint = args.sam2_model / "model.safetensors"
    prompts = parse_prompts(args.prompts)
    backend = YoloSAM2(args, setup.yolo, prompts)
    args.detector = str(setup.yolo)
    evaluate(args, backend, prompts)


if __name__ == "__main__":
    main()
