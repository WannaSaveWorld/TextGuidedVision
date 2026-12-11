import unittest

import numpy as np

from scripts.rescore_masks import rerank_masks
from textguided.coco import encode_mask
from textguided.__main__ import parser


def detection(category, box_score, quality):
    return {
        "image_id": 1, "category_id": category, "score": box_score, "mask_score": quality,
        "segmentation": encode_mask(np.ones((3, 3), dtype=bool)),
    }


class MaskRankingTests(unittest.TestCase):
    def test_quality_changes_ranking_without_mutating_detections(self):
        candidates = [detection(1, 0.9, 0.5), detection(1, 0.7, 0.9)]
        result = rerank_masks(candidates, (), mask_power=1)
        self.assertGreater(result[1]["score"], result[0]["score"])
        self.assertEqual(candidates[0]["score"], 0.9)
        self.assertEqual(result[0]["detector_score"], 0.9)

    def test_mask_nms_suppresses_only_same_class_duplicates(self):
        first = [detection(1, 0.6, 1.0), detection(2, 0.9, 1.0)]
        second = [detection(1, 0.7, 1.0)]
        result = rerank_masks(first, second, secondary_weight=0.8, mask_nms=0.5)
        self.assertEqual(sorted(d["category_id"] for d in result), [1, 2])
        self.assertEqual(result[0]["detector_score"], 0.6)


class BackendSelectionTests(unittest.TestCase):
    def test_cli_accepts_sam2_model_directory(self):
        args = parser().parse_args([
            "infer", "--images", "images", "--prompts", "person",
            "--sam2-model", "sam2-weights", "--output", "result",
        ])
        self.assertEqual(args.sam2_model.name, "sam2-weights")
        self.assertIsNone(args.sam_checkpoint)
