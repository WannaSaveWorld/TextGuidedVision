import unittest

from scripts.combine_box_proposals import combine


def det(label, box, score):
    return {"image_id": 3, "category_id": label, "bbox": box, "score": score, "mask_score": 1.0}


class ProposalFusionTests(unittest.TestCase):
    def test_same_class_confirmation_preserves_primary_candidate(self):
        primary = det(1, [0, 0, 10, 10], .6)
        result = combine([primary], [det(1, [0, 0, 10, 10], .7)])
        self.assertEqual(len(result), 1)
        self.assertGreater(result[0]["score"], .6)
        self.assertEqual(primary["score"], .6)

    def test_distinct_classes_survive_and_weak_extra_is_filtered(self):
        result = combine([det(1, [0, 0, 10, 10], .6)], [
            det(2, [0, 0, 10, 10], .4), det(2, [20, 20, 10, 10], .07),
        ])
        self.assertEqual([item["category_id"] for item in result], [1, 2])
