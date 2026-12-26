# LLaVA

The model joins a CLIP vision encoder to a Llama language model through a
multimodal projector. Both local checks use synthetic images and weights.

```bash
bundle exec ruby llava/test.rb
bundle exec ruby no_dsl/llava/test.rb
```

## Ask about an image

The CLI accepts a local image or an image URL. Supply one image and an
`<image>` marker in the prompt. Python's Transformers processor prepares the
inputs and decodes the resulting tokens. Install its dependencies in a
virtual environment.

```bash
python -m pip install -r llava/requirements.txt
bundle exec ruby llava/generate.rb \
  --model llava-hf/llava-1.5-7b-hf --image path/to/photo.jpg \
  --prompt 'USER: <image>\nWhat is in this image?\nASSISTANT:' \
  --max-tokens 128 --temp 0.0
```

The first run may download several gigabytes. To use a local snapshot,
pass its directory to `--model`. Include the processor and tokenizer assets,
`config.json` and compatible safetensors or NPZ weights.
