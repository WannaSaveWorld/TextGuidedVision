import unittest
from PIL import Image
from textguided.core import BoxHit
from textguided.slicing import overlapping_tiles, restore_hit


class SlicingTests(unittest.TestCase):
    def test_tiles_cover_odd_sizes_and_overlap(self):
        tiles = overlapping_tiles((641, 479))
        self.assertEqual(len(tiles), 4)
        self.assertEqual(tiles[0][:2], (0, 0))
        self.assertEqual(tiles[-1][2:], (641, 479))
        self.assertGreater(tiles[0][2], tiles[1][0])
        self.assertGreater(tiles[0][3], tiles[2][1])

    def test_restore_uses_full_image_coordinates_and_rejects_internal_cut(self):
        tile = (40, 0, 100, 60)
        self.assertIsNone(restore_hit(BoxHit("person", (0, 5, 10, 12), .6), tile, (100, 100)))
        self.assertEqual(restore_hit(BoxHit("person", (52, 6, 60, 15), .6), tile, (100, 100)),
                         BoxHit("person", (92.0, 6.0, 100.0, 15.0), .6))

    def test_tiling_keeps_full_detection_and_adds_only_new_small_target(self):
        from textguided.slicing import SlicedDetection

        class Backend:
            def detect(self, image, prompts, threshold):
                if image.size == (100, 100):
                    return [BoxHit("car", (5, 6, 13, 14), .8)]
                return [BoxHit("car", (5, 6, 13, 14), .7),
                        BoxHit("car", (14, 25, 20, 35), .7)]

        hits = SlicedDetection(Backend()).detect(Image.new("RGB", (100, 100)), [], .25)
        self.assertEqual(hits[0], BoxHit("car", (5, 6, 13, 14), .8))
        self.assertEqual(sum(hit.xyxy == (5,6,13,14) for hit in hits), 1)
        self.assertTrue(any(hit.xyxy == (14,25,20,35) for hit in hits))
