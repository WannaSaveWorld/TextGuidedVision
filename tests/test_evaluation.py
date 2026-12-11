import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from textguided.__main__ import infer
from textguided.benchmark import evaluate, mask_iou
from textguided.coco import official_ap
from textguided.core import BoxHit, parse_prompts
from textguided.models import build_prompt


class EvaluationTests(unittest.TestCase):
    def test_prompt_offsets_cover_exact_class_phrases(self):
        text, spans = build_prompt(parse_prompts(["car=an automobile", "traffic light"]))
        self.assertEqual(text, "an automobile. traffic light.")
        self.assertEqual([text[a:b] for a, b in spans], ["automobile", "traffic light"])
        _, all_spans = build_prompt(parse_prompts(["car=an automobile", "traffic light"]), token_pooling="all")
        self.assertEqual([text[a:b] for a, b in all_spans], ["an automobile", "traffic light"])

    def test_iou_counts_shared_and_total_positive_pixels(self):
        self.assertEqual(mask_iou(np.array([[True, True, False]]), np.array([[False, True, True]])), 1/3)

    def test_empty_predictions_produce_zero_ap(self):
        dataset = COCO()
        dataset.dataset = {
            "images": [{"id": 1, "width": 4, "height": 4}],
            "categories": [{"id": 1, "name": "car"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                             "bbox": [0, 0, 2, 2], "area": 4, "iscrowd": 0}],
        }
        dataset.createIndex()
        self.assertEqual(official_ap(dataset, [], [1], [1], "bbox")["AP"], 0.0)

    def test_inference_command_exports_correct_json_and_preview(self):
        class DummyBackend:
            def detect(self, image, prompts, threshold):
                return [BoxHit("car", (0, 0, 3, 3), 0.8)]

            def masks(self, image, boxes):
                return [(np.ones((image.height, image.width), bool), 0.9)]

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "car.png"
            Image.new("RGB", (4, 3), "white").save(source)
            args = SimpleNamespace(images=source, output=Path(temp) / "output",
                                   threshold=0.3, nms=0.6, limit=100)
            infer(args, DummyBackend(), parse_prompts(["car"]))
            data = json.loads((args.output / "annotations.json").read_text(encoding="utf-8"))
            self.assertEqual(data["annotations"][0]["area"], 12)
            self.assertEqual(data["annotations"][0]["segmentation"]["size"], [3, 4])
            self.assertTrue((args.output / "previews" / "car.png.jpg").is_file())


    def test_evaluation_compares_same_instance_for_both_box_sources(self):
        class DummyBackend:
            def detect(self, image, prompts, threshold):
                return [BoxHit("car", (0, 0, 2, 2), 0.9)]

            def masks(self, image, boxes):
                mask = np.zeros((image.height, image.width), bool)
                mask[:2, :2] = True
                return [(mask, 0.9) for _ in boxes]

            def synchronize(self):
                pass

            def reset_memory(self):
                pass

            def peak_memory_mib(self):
                return None

            def runtime(self):
                return {"device": "test"}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (4, 4)).save(root / "example.jpg")
            annotation = root / "groundtruth.json"
            annotation.write_text(json.dumps({
                "images": [{"id": 10, "file_name": "example.jpg", "width": 4, "height": 4}],
                "categories": [{"id": 3, "name": "car"}],
                "annotations": [{"id": 20, "image_id": 10, "category_id": 3, "bbox": [0, 0, 2, 2],
                                 "segmentation": [[0, 0, 2, 0, 2, 2, 0, 2]], "area": 4, "iscrowd": 0}],
            }), encoding="utf-8")
            checkpoint = root / "dummy.pt"
            checkpoint.write_bytes(b"fixture")
            args = SimpleNamespace(images=root, annotations=annotation, output=root / "output",
                                   threshold=0.3, nms=0.6, limit=100, warmup=0, skip_oracle=False,
                                   previews=0, detector_size=640, mask_batch=4, detector="fixture",
                                   sam_checkpoint=checkpoint, token_pooling="content")
            evaluate(args, DummyBackend(), parse_prompts(["car"]))
            metrics = json.loads((args.output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["coco_segm"]["AP"], 1.0)
            self.assertEqual(metrics["diagnostics"]["predicted_box_mean_mask_iou_paired"], 1.0)
            self.assertEqual(metrics["diagnostics"]["oracle_box_mean_mask_iou_paired"], 1.0)


if __name__ == "__main__":
    unittest.main()
