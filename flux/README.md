# FLUX (MLX Ruby + DSL)

This example uses compact FLUX layers, text encoders and a latent autoencoder.
Run the offline example to exercise sampling with randomly initialized weights.
The compact dimensions differ from the full FLUX.1 checkpoints. For local
weights, select matching dimensions in `flux/utils.rb` and set `FLUX_SCHNELL`
or `FLUX_DEV` and `AE` to the corresponding files.

## Files

- `flux/flux.rb`: `FluxPipeline` generation/training API.
- `flux/model.rb`: core transformer model (`Flux`, `FluxParams`).
- `flux/layers.rb`: attention/modulation blocks and embeddings.
- `flux/autoencoder.rb`: latent autoencoder.
- `flux/clip.rb`: CLIP text encoder.
- `flux/t5.rb`: T5 text encoder.
- `flux/tokenizers.rb`: CLIP/T5 tokenizers.
- `flux/sampler.rb`: FLUX sampler.
- `flux/lora.rb`: LoRA linear module.
- `flux/datasets.rb`: local/HF dataset loaders.
- `flux/trainer.rb`: dataset encoding and training iterator.
- `flux/utils.rb`: model specs/loaders/config utilities.
- `txt2image.rb`: prompt-to-image CLI.
- `generate_interactive.rb`: interactive generation CLI.
- `dreambooth.rb`: LoRA finetuning script.
- `test.rb`: end-to-end synthetic tests.
- `python/hf_download.py`: HF download bridge used by `flux/utils.rb`.

## Run

Run the offline text-to-image pipeline.

```bash
bundle exec ruby flux/txt2image.rb --offline --model schnell --n-images 2 --image-size 256x256 --seed 7 "A photo of an astronaut riding a horse on Mars"
```

Use `--quantize` for weight quantization. On multiple MLX ranks, the CLI
splits a divisible batch across ranks and gathers the result on rank zero.
For an uneven batch or `--force-shard`, it splits whole attention heads and
MLP channels across ranks. The group size must divide both. Each rank needs
the same weights and prompt. Sharding fuses LoRA adapters before quantization.
The CLI writes PPM output only on rank zero.

Start an interactive session.

```bash
ruby flux/generate_interactive.rb --model schnell --output flux/out.ppm
```

Fine-tune a LoRA adapter with DreamBooth.

```bash
ruby flux/dreambooth.rb \
  --progress-prompt "A photo of a dog on the beach" \
  --iterations 50 \
  --batch-size 1 \
  path/to/dataset
```

## Test

```bash
ruby flux/test.rb
```

## DSL Notes

- Dreambooth iteration in `dreambooth.rb` uses DSL data-pipeline iteration helpers for training-step traversal.
