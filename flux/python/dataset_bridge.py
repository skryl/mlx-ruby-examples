"""Read RGB images from Pillow or a Hugging Face training split."""

import json
import sys

import numpy as np
from PIL import Image

mode, source, target = sys.argv[1:]


def save_image(image):
    np.save(target, np.asarray(image.convert("RGB"), dtype=np.uint8))


if mode == "image":
    with Image.open(source) as image:
        save_image(image)
elif mode == "dataset":
    from datasets import load_dataset

    data = load_dataset(source, split="train")
    print(len(data), flush=True)
    for index in sys.stdin:
        row = data[int(index)]
        save_image(row["image"])
        print(json.dumps(row["prompt"]), flush=True)
else:
    raise ValueError(f"Unknown dataset mode {mode!r}")
