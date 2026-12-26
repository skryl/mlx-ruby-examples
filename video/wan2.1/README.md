# Wan 2.1 text-to-video and image-to-video

This Ruby port follows [the upstream Wan 2.1 example](https://github.com/ml-explore/mlx-examples/tree/796f5b53cab69a3d48a44233ce21aae889e94a08/video/wan2.1).
Its diffusion transformer accepts channels-last video latents, a timestep and
text embeddings. The image-to-video variant also accepts CLIP features and
first-frame conditioning. The forward pass returns the predicted latent
update and a block residual for reuse by TeaCache.

## Offline checks

From the repository root, run the small synthetic model. It exercises 3D
convolution, rotary embeddings along time, height and width, fused attention,
gated feed-forward layers and both conditioning paths. The DSL variant uses
`MLX::DSL.run_stack`. The plain variant calls each block directly.

```bash
bundle exec ruby video/wan2.1/test.rb
bundle exec ruby no_dsl/video/wan2.1/test.rb
```

Run the pipeline tests with tiny, randomly initialized encoders and an
autoencoder. They cover classifier-free guidance, residual reuse, 4-bit
weights, both sampling algorithms and causal processing across frame chunks.

```bash
bundle exec ruby test/wan_pipeline_test.rb
bundle exec ruby test/wan_components_test.rb
bundle exec ruby test/wan_sampler_test.rb
```

## Compare against Python

The benchmark compares the latent update and block residual for the same
synthetic inputs and deterministic parameters. The first run installs the
Python reference packages. For a strict Metal check, replace `DEVICES=cpu`
with `DEVICES=gpu` on an Apple silicon Mac.

```bash
git submodule update --init mlx-examples
MODELS=video/wan2.1 DEVICES=cpu bundle exec rake benchmark benchmark:no_dsl
```

## Pretrained inference

The transformer, UMT5 text encoder, CLIP vision encoder, video autoencoder
and samplers run in Ruby MLX. Python handles downloads, SentencePiece-compatible
tokenization through the Hugging Face tokenizer, PyTorch checkpoint conversion
and image loading. Install [FFmpeg](https://ffmpeg.org/) with `libx264` on your
PATH and set up the optional Python packages in a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r video/wan2.1/requirements.txt
```

The first run downloads large checkpoints from Wan-AI on Hugging Face. The
14B models require tens of gigabytes of memory and disk space. See the
[upstream guide](https://github.com/ml-explore/mlx-examples/tree/796f5b53cab69a3d48a44233ce21aae889e94a08/video/wan2.1)
for hardware estimates. Start with the smaller text-to-video model.

```bash
MLX_DEFAULT_DEVICE=gpu bundle exec ruby video/wan2.1/txt2video.rb \
  "Sunlight on ripples in a pond" --model t2v-1.3B --frames 17 --seed 42 --output pond.mp4

MLX_DEFAULT_DEVICE=gpu bundle exec ruby video/wan2.1/img2video.rb \
  "Clouds passing over a forest" --image forest.png --quantize=8 --output clouds.mp4
```

The plain `MLX::NN` entry points under `no_dsl/video/wan2.1` take the same
options. GPU execution uses `MLX::Core.compile` by default. CPU execution is
eager. Use `--compile` or `--no-compile` to override the default.

- Choose `--model t2v-14B` for the larger text model. The image model is
  `i2v-14B` at 480p.
- Set `--size WIDTHxHEIGHT` in multiples of 16 and `--frames` to one plus
  a multiple of four. The defaults are 832×480 and 81 frames at 16 fps.
- Pass `--quantize=4` or `--quantize=8` to quantize the transformer and
  `--no-cache` to disable MLX buffer caching.
- Use `--teacache 0.05` to reuse block residuals on similar steps. Add
  `--verbose` to see which steps ran the block stack.
- For a compatible distilled transformer, pass `--checkpoint FILE`,
  `--sampler euler`, `--steps 4` and `--guidance 1`. Euler disables TeaCache.

### Local weights

Use `--model-dir DIR` for offline inference from a Wan-AI repository snapshot.
Include the transformer safetensors file or index and its shards,
`Wan2.1_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth` and
`google/umt5-xxl/tokenizer.json`. Image conditioning also needs
`models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth`.
The loader uses `torch.load(..., weights_only=True)` to convert PyTorch tensors
in a temporary file. It also accepts local safetensors files with the same
base names and original tensor layouts. For example, convert the VAE once
to reuse it across runs.

```bash
python video/wan2.1/python/assets.py convert \
  weights/Wan2.1_VAE.pth weights/Wan2.1_VAE.safetensors
```

The `--checkpoint` option overrides only the transformer. It takes precedence
over `WAN_T2V_1_3B`, `WAN_T2V_14B` or `WAN_I2V_14B` for the matching model.

## ONNX export

```bash
bundle exec ruby video/wan2.1/export.rb wan.onnx
```

This exports a small, randomly initialized text-to-video transformer for
testing inference. Its three float32 inputs are a latent `[2, 4, 4, 4]`,
a timestep `[1]` and text embeddings `[4, 12]`. The outputs are the update
`[2, 4, 4, 4]` and the residual `[1, 8, 24]`. The example runs entirely
offline and does not require pretrained weights.
