# Stable Diffusion

These compact examples show how the tokenizer, text encoder, denoiser, sampler
and autoencoder fit together. Both `--model sd` and `--model sdxl` use random
weights. The resulting pixels illustrate the pipeline and do not measure
pretrained image quality.

```bash
bundle exec ruby stable_diffusion/test.rb
bundle exec ruby no_dsl/stable_diffusion/test.rb
```

## Try the two pipelines

Both scripts write binary PPM files. For image-to-image, supply a P6 PPM image
at least 64 pixels on each side. The loader crops each dimension to a multiple
of 64.

```bash
bundle exec ruby stable_diffusion/txt2image.rb \
  --model sdxl --n-images 2 --steps 2 --output samples.ppm "A red cube on a table"
bundle exec ruby stable_diffusion/image2image.rb \
  --output variation.ppm input.ppm "A lit fireplace"
```

For an example that loads pretrained diffusion checkpoints, see
[FLUX.1](../flux/README.md).
