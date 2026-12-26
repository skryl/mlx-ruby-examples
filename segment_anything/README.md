# Segment Anything

Use the small model to run the image encoder, prompt encoder, mask decoder
and automatic mask generator. The benchmark compares predicted IoU scores
for a synthetic image and point prompts.

```bash
bundle exec ruby segment_anything/test.rb
bundle exec ruby no_dsl/segment_anything/test.rb
bundle exec ruby segment_anything/main.rb --output segment_anything/output
```

The CLI writes `masks.json` in the output directory. [predictor.rb](predictor.rb)
supports repeated prompts on one encoded image.

## Try a checkpoint and image

Install the conversion packages in a virtual environment. The Python converter
downloads a Hugging Face snapshot and expects a single `model.safetensors`
file and `config.json`. Put the input RGB array in an NPZ file under the key
`image` with shape `[H,W,3]`.

```bash
python -m pip install -r segment_anything/requirements.txt
bundle exec ruby segment_anything/convert.rb \
  --hf-path facebook/sam-vit-base --mlx-path segment_anything/sam-vit-base
bundle exec ruby segment_anything/main.rb \
  --model segment_anything/sam-vit-base --input-npz path/to/image.npz \
  --output segment_anything/output
```

Check both paths before interpreting the masks. A missing model directory
selects the tiny model, and a missing input file selects a random image.
The loader accepts partial weights, so confirm that the converted directory
contains both the configuration and the weights.
