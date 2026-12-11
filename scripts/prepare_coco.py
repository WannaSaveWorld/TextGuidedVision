import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
from urllib.request import urlopen
from time import sleep
import zipfile


COCO_ROOT = "https://s3.amazonaws.com/images.cocodataset.org"


def download(url, output):
    if output.is_file() and output.stat().st_size:
        return
    partial = output.with_suffix(output.suffix + ".part")
    for attempt in range(4):
        try:
            with urlopen(url, timeout=20) as response, partial.open("wb") as file:
                shutil.copyfileobj(response, file)
                expected = response.headers.get("Content-Length")
                if expected and file.tell() != int(expected):
                    raise OSError(f"Incomplete response for {url}")
            partial.replace(output)
            return
        except OSError:
            if attempt == 3:
                raise
            sleep(attempt + 1)


def main():
    parser = argparse.ArgumentParser(description="Prepare a reproducible COCO 2017 validation subset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Official instances_val2017.json or annotations ZIP")
    parser.add_argument("--image-base-url", default=f"{COCO_ROOT}/val2017")
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.source
    if source is None:
        source = args.output / "coco2017-annotations.zip"
        download(f"{COCO_ROOT}/annotations/annotations_trainval2017.zip", source)
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive, archive.open("annotations/instances_val2017.json") as file:
            data = json.load(file)
    else:
        data = json.loads(source.read_text(encoding="utf-8"))
    candidates = sorted(data["images"], key=lambda item: item["id"])
    if args.count > len(candidates):
        parser.error("Count exceeds the number of annotated images")
    chosen = sorted(random.Random(args.seed).sample(candidates, args.count), key=lambda item: item["id"])
    ids = {item["id"] for item in chosen}
    subset = {"info": data.get("info", {}), "licenses": data.get("licenses", []),
              "images": chosen, "annotations": [a for a in data["annotations"] if a["image_id"] in ids],
              "categories": data["categories"]}
    images = args.output / "images"
    images.mkdir(exist_ok=True)

    def fetch(item):
        filename = item["file_name"]
        if Path(filename).name != filename:
            raise ValueError(f"Unsafe COCO file name: {filename!r}")
        download(f"{args.image_base_url.rstrip('/')}/{filename}", images / filename)

    with ThreadPoolExecutor(max_workers=12) as pool:
        for index, _ in enumerate(pool.map(fetch, chosen), 1):
            if index % 20 == 0 or index == len(chosen):
                print(f"Downloaded {index}/{len(chosen)} images", flush=True)
    output = args.output / "annotations.json"
    output.write_text(json.dumps(subset, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"COCO validation subset ready. Seed {args.seed}. {output}")


if __name__ == "__main__":
    main()
