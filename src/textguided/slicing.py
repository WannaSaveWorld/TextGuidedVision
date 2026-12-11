from math import ceil

from .core import BoxHit, box_iou, clip_box


def overlapping_tiles(size):
    width, height = size
    tile_width, tile_height = ceil(.60 * width), ceil(.60 * height)
    if tile_width >= width or tile_height >= height:
        return []
    return [(x, y, x + tile_width, y + tile_height)
            for y in (0, height - tile_height) for x in (0, width - tile_width)]


def restore_hit(hit, tile, image_size):
    left, top, right, bottom = tile
    width, height = right - left, bottom - top
    box = clip_box(hit.xyxy, (width, height))
    if box is None:
        return None
    x1, y1, x2, y2 = box
    margin = 2
    if ((left > 0 and x1 < margin) or (top > 0 and y1 < margin)
            or (right < image_size[0] and x2 > width - margin)
            or (bottom < image_size[1] and y2 > height - margin)):
        return None
    return BoxHit(hit.label, (x1 + left, y1 + top, x2 + left, y2 + top), hit.score)


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


class SlicedDetection:
    """Keep full-image boxes and use overlapping crops to recover new small ones."""

    def __init__(self, backend):
        self.backend = backend

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def detect(self, image, prompts, threshold):
        full = list(self.backend.detect(image, prompts, threshold))
        tiled = []
        max_area = image.width * image.height * .025
        for tile in overlapping_tiles(image.size):
            for local in self.backend.detect(image.crop(tile), prompts, threshold):
                restored = restore_hit(local, tile, image.size)
                if restored is not None and area(restored.xyxy) <= max_area:
                    tiled.append(restored)
        for hit in sorted(tiled, key=lambda candidate: -candidate.score):
            if not any(old.label == hit.label and box_iou(old.xyxy, hit.xyxy) >= .5 for old in full):
                full.append(hit)
        return full

    def runtime(self):
        return {**self.backend.runtime(), "detection_slices": "full_and_2x2_overlapping"}
