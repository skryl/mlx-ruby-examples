# CLIP

The Ruby example pairs a small image encoder with a byte tokenizer and text
encoder. It uses random weights to demonstrate the contrastive loss. Run it
from the repository root after `bundle install`.

```bash
bundle exec ruby clip/test.rb
bundle exec ruby no_dsl/clip/test.rb
bundle exec ruby clip/clip.rb --text "a cat" --text "a dog" --image-size 32 --patch-size 8
bundle exec ruby clip/linear_probe.rb --samples 128 --classes 5 --image-size 32 --epochs 3
```

Pass `--images-npz FILE` to load an image batch of shape `[N,H,W,3]` from
the first array in an NPZ file. Supply one `--text` argument per image.
Without an input file the script generates random images.

## Optional Python conversion

The conversion wrapper calls the pinned Python CLIP example. Install Python
MLX and the converter dependencies in an active virtual environment.

```bash
git submodule update --init mlx-examples
python -m pip install -r benchmark/requirements.txt -r clip/requirements.txt
bundle exec ruby clip/convert.rb \
  --hf-repo openai/clip-vit-base-patch32 --mlx-path clip/mlx_model
```

The converter reads `pytorch_model.bin` and writes weights for the upstream
Python implementation. The compact Ruby demo does not load these weights.
