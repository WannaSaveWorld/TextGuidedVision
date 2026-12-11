from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Prompt:
    label: str
    phrase: str


@dataclass(frozen=True)
class BoxHit:
    label: str
    xyxy: tuple[float, float, float, float]
    score: float


@dataclass
class Instance:
    hit: BoxHit
    mask: np.ndarray
    mask_score: float


def parse_prompts(values):
    prompts = []
    labels = set()
    phrases = set()
    for value in values:
        label, sep, phrase = value.partition("=")
        label = " ".join(label.casefold().split())
        phrase = " ".join(phrase.casefold().split()) if sep else label
        if not label or not phrase or "." in phrase or "=" in phrase:
            raise ValueError(f"Expected LABEL or LABEL=PHRASE, received {value!r}")
        if label in labels or phrase in phrases:
            raise ValueError(f"Repeated label or phrase: {value!r}")
        labels.add(label)
        phrases.add(phrase)
        prompts.append(Prompt(label, phrase))
    if not prompts:
        raise ValueError("Provide at least one text prompt")
    return prompts


def clip_box(box, size):
    x1, y1, x2, y2 = (float(x) for x in box)
    if not all(map(isfinite, (x1, y1, x2, y2))):
        return None
    width, height = size
    clipped = (
        min(max(x1, 0.0), width), min(max(y1, 0.0), height),
        min(max(x2, 0.0), width), min(max(y2, 0.0), height),
    )
    return clipped if clipped[0] < clipped[2] and clipped[1] < clipped[3] else None


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def xyxy(box):
    x, y, w, h = box
    return (x, y, x + w, y + h)


def box_iou(a, b):
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap *= max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def segment_image(image, prompts, backend, threshold, nms_threshold, limit):
    kept = []
    for hit in sorted(backend.detect(image, prompts, threshold), key=lambda h: -h.score):
        box = clip_box(hit.xyxy, image.size)
        if box is None or not isfinite(hit.score) or hit.score < threshold:
            continue
        if any(hit.label == old.label and box_iou(box, old.xyxy) > nms_threshold for old in kept):
            continue
        kept.append(BoxHit(hit.label, box, hit.score))
        if len(kept) >= limit:
            break
    if not kept:
        return []
    masks = backend.masks(image, [h.xyxy for h in kept])
    if len(masks) != len(kept):
        raise RuntimeError("Segmenter returned a different number of masks than boxes")
    return [Instance(h, mask, score) for h, (mask, score) in zip(kept, masks, strict=True)]
