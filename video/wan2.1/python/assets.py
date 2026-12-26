"""Optional file and tokenizer adapters for the native Ruby Wan example."""

import json
import sys


def download(repository, filename):
    from huggingface_hub import hf_hub_download

    print(hf_hub_download(repo_id=repository, filename=filename))


def convert(source, destination):
    import torch
    from safetensors.torch import save_file

    weights = torch.load(source, map_location="cpu", weights_only=True)
    save_file({key: value.contiguous() for key, value in weights.items()}, destination)


def tokenize(path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(path)
    token_ids = tokenizer.encode(sys.stdin.read()).ids
    print(json.dumps({"ids": token_ids, "pad": tokenizer.token_to_id("<pad>") or 0}))


def image(source, destination, width, height, clip_size):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(source) as source_image:
        rgb = source_image.convert("RGB")
    # The VAE sees the center crop at output resolution. CLIP sees the
    # complete image rescaled to the square input of the vision encoder.
    frame = ImageOps.fit(rgb, (int(width), int(height)), method=Image.Resampling.BICUBIC)
    clip = rgb.resize((int(clip_size), int(clip_size)), Image.Resampling.BICUBIC)
    np.savez(destination, frame=np.asarray(frame), clip=np.asarray(clip))


if __name__ == "__main__":
    commands = {"download": download, "convert": convert, "tokenize": tokenize, "image": image}
    commands[sys.argv[1]](*sys.argv[2:])
