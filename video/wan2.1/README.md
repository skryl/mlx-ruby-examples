# Wan 2.1 video transformer

This Ruby port follows [the upstream Wan 2.1 example](../../mlx-examples/video/wan2.1).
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
MODELS=video/wan2.1 DEVICES=cpu bundle exec rake benchmark benchmark:no_dsl
```

The benchmark compares both output arrays with the Python implementation
using the same synthetic inputs and deterministic parameters.

## ONNX export

```bash
bundle exec ruby video/wan2.1/export.rb wan.onnx
```

This exports a small, randomly initialized text-to-video transformer for
testing inference. Its three float32 inputs are a latent `[2, 4, 4, 4]`,
a timestep `[1]` and text embeddings `[4, 12]`. The outputs are the update
`[2, 4, 4, 4]` and the residual `[1, 8, 24]`. The example runs entirely
offline and does not require pretrained weights.
