from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def overlay(image, instances, destination):
    bitmap = image.convert("RGBA")
    palette = [(56, 172, 255), (255, 154, 62), (110, 222, 119), (230, 111, 172), (196, 151, 250)]
    if instances:
        layer = np.zeros((bitmap.height, bitmap.width, 4), dtype=np.uint8)
        for index, item in reversed(list(enumerate(instances))):
            color = palette[index % len(palette)]
            layer[item.mask] = (*color, 105)
        bitmap = Image.alpha_composite(bitmap, Image.fromarray(layer))
    painter = ImageDraw.Draw(bitmap)
    for index, item in reversed(list(enumerate(instances))):
        color = (*palette[index % len(palette)], 255)
        x, y, _, _ = item.hit.xyxy
        painter.rectangle(item.hit.xyxy, outline=color, width=2)
        title = f"{item.hit.label} {item.hit.score:.2f}"
        title = title.encode("latin-1", errors="replace").decode("latin-1")
        bounds = painter.textbbox((x, max(0, y - 14)), title)
        painter.rectangle(bounds, fill=(18, 25, 39, 255))
        painter.text((x, max(0, y - 14)), title, fill=(255, 255, 255, 255))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    bitmap.convert("RGB").save(destination)
