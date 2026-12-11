import unittest

import numpy as np
from PIL import Image

from textguided.core import BoxHit, Prompt, clip_box, parse_prompts, segment_image
from textguided.coco import encode_mask, decode_mask, diagnose


class CoreTests(unittest.TestCase):
    def test_prompt_alias_preserves_coco_label(self):
        prompts = parse_prompts(["car=automobile", "traffic light"])
        self.assertEqual(prompts, [Prompt("car", "automobile"), Prompt("traffic light", "traffic light")])
        with self.assertRaises(ValueError):
            parse_prompts(["car", "CAR=automobile"])

    def test_clip_and_reject_invalid_box(self):
        self.assertEqual(clip_box((-1, 1, 8, 4), (5, 5)), (0.0, 1.0, 5.0, 4.0))
        self.assertIsNone(clip_box((float("nan"), 0, 4, 4), (5, 5)))
        self.assertIsNone(clip_box((0, 6, 4, 8), (5, 5)))

    def test_segment_image_keeps_overlapping_distinct_classes(self):
        class Backend:
            def detect(self, image, prompts, threshold):
                return [
                    BoxHit("car", (0, 0, 4, 4), 0.9),
                    BoxHit("car", (0, 0, 4, 4), 0.8),
                    BoxHit("bus", (0, 0, 4, 4), 0.85),
                    BoxHit("bus", (5, 5, 6, 6), 0.87),
                ]

            def masks(self, image, boxes):
                self.boxes = boxes
                return [(np.ones((4, 4), bool), 0.95) for _ in boxes]

        backend = Backend()
        result = segment_image(
            Image.new("RGB", (4, 4)), parse_prompts(["car", "bus"]),
            backend, threshold=0.3, nms_threshold=0.5, limit=100,
        )
        self.assertEqual([x.hit.label for x in result], ["car", "bus"])
        self.assertEqual(len(backend.boxes), 2)

    def test_coco_rle_round_trip_for_non_square_mask(self):
        mask = np.array([[False, True, True], [True, False, False]])
        encoded = encode_mask(mask)
        self.assertEqual(encoded["size"], [2, 3])
        self.assertIsInstance(encoded["counts"], str)
        np.testing.assert_array_equal(decode_mask(encoded), mask)

    def test_diagnostic_does_not_match_duplicate_or_wrong_category(self):
        gt = [{"id": 1, "category_id": 3, "bbox": [0, 0, 4, 4]}]
        detections = [
            {"category_id": 1, "bbox": [0, 0, 4, 4], "score": 0.99},
            {"category_id": 3, "bbox": [0, 0, 4, 4], "score": 0.85},
            {"category_id": 3, "bbox": [0, 0, 4, 4], "score": 0.8},
        ]
        pairs, missed, unmatched = diagnose(gt, detections, threshold=0.5)
        self.assertEqual(pairs, [(1, 1)])
        self.assertEqual(missed, [])
        self.assertEqual(unmatched, [0, 2])


if __name__ == "__main__":
    unittest.main()
