import argparse
from pathlib import Path
import sys

from .benchmark import evaluate, read_rgb
from .coco import annotation_from_prediction, prediction, write_json
from .core import parse_prompts, segment_image
from .models import GROUNDING_MODEL, GroundedMobileSAM, GroundedSAM2
from .visuals import overlay
from .slicing import SlicedDetection


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def infer(args, backend, prompts):
    source = args.images
    if not source.exists():
        raise FileNotFoundError(source)
    paths = [source] if source.is_file() else sorted(
        path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise ValueError("No supported images found")
    categories = [{"id": i, "name": prompt.label} for i, prompt in enumerate(prompts, 1)]
    category_ids = {item["name"]: item["id"] for item in categories}
    images, detections = [], []
    for image_id, path in enumerate(paths, 1):
        image = read_rgb(path)
        images.append({"id": image_id, "file_name": path.name, "width": image.width, "height": image.height})
        instances = segment_image(image, prompts, backend, args.threshold, args.nms, args.limit)
        detections.extend(prediction(image_id, category_ids[x.hit.label], x) for x in instances)
        overlay(image, instances, args.output / "previews" / f"{path.name}.jpg")
    annotations = [annotation_from_prediction(det, i) for i, det in enumerate(detections, 1)]
    annotations = [ann for ann in annotations if ann["area"] > 0]
    write_json(args.output / "detections.json", detections)
    write_json(args.output / "annotations.json", {
        "info": {"description": "Model suggestions for manual review"},
        "images": images, "categories": categories, "annotations": annotations,
    })
    print(f"{len(images)} images, {len(annotations)} nonempty masks. Review: {args.output}")


def parser():
    command = argparse.ArgumentParser(prog="textguided", description="Text-guided instance segmentation")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--images", type=Path, required=True)
    common.add_argument("--prompts", nargs="+", required=True, metavar="LABEL[=PHRASE]")
    mask_model = common.add_mutually_exclusive_group(required=True)
    mask_model.add_argument("--sam-checkpoint", type=Path, help="MobileSAM ViT-T checkpoint")
    mask_model.add_argument("--sam2-model", type=Path, help="Local Transformers SAM 2 checkpoint directory")
    common.add_argument("--detector", default=GROUNDING_MODEL)
    common.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    common.add_argument("--detector-size", type=int, default=640)
    common.add_argument("--mask-batch", type=int, default=4)
    common.add_argument("--token-pooling", choices=("content", "all"), default="content")
    common.add_argument("--threshold", type=float, default=0.30)
    common.add_argument("--nms", type=float, default=0.6)
    common.add_argument("--limit", type=int, default=100)
    common.add_argument("--slice-detection", action="store_true", help="Use overlapping crops to recover small objects")
    common.add_argument("--output", type=Path, required=True)
    actions = command.add_subparsers(dest="action", required=True)
    actions.add_parser("infer", parents=[common], help="Export suggested COCO annotations")
    eval_cmd = actions.add_parser("evaluate", parents=[common], help="Evaluate selected COCO categories")
    eval_cmd.add_argument("--annotations", type=Path, required=True)
    eval_cmd.add_argument("--warmup", type=int, default=3)
    eval_cmd.add_argument("--previews", type=int, default=6)
    eval_cmd.add_argument("--skip-oracle", action="store_true")
    return command


def main():
    command = parser()
    args = command.parse_args()
    if (not 0 < args.threshold <= 1 or not 0 < args.nms <= 1 or args.limit < 1
            or args.detector_size < 64 or args.mask_batch < 1):
        command.error("Thresholds must be in (0,1], detector size at least 64, and counts positive")
    if args.action == "evaluate" and (args.warmup < 0 or args.previews < 0):
        command.error("Warmup and preview counts must be nonnegative")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        command.error("Choose an empty output directory for each run")
    try:
        prompts = parse_prompts(args.prompts)
        shared = (args.detector, args.device, args.detector_size, args.mask_batch, args.token_pooling)
        if args.sam2_model is not None:
            args.sam_checkpoint = args.sam2_model / "model.safetensors"
            if not args.sam_checkpoint.is_file():
                raise FileNotFoundError(f"SAM 2 weights missing: {args.sam_checkpoint}")
            backend = GroundedSAM2(args.sam2_model, *shared)
        else:
            backend = GroundedMobileSAM(args.sam_checkpoint, *shared)
        if args.slice_detection:
            backend = SlicedDetection(backend)
        (infer if args.action == "infer" else evaluate)(args, backend, prompts)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
