# FLUX.1

Run the schnell and dev variants with Ruby MLX 0.33. Both the DSL and
[plain MLX::NN implementation](../no_dsl/flux) include the joint text and
image transformer, convolutional autoencoder, CLIP and T5 text encoders,
tokenizers, sampler and LoRA training loop.

## Offline demo

Run these commands from the repository root after `bundle install`.

```bash
bundle exec ruby flux/test.rb
bundle exec ruby no_dsl/flux/test.rb
bundle exec ruby flux/txt2image.rb --offline --model schnell --n-images 1 --image-size 64x64 --seed 7 "A red bicycle"
```

`--offline` explicitly selects smaller models with random weights and a
synthetic vocabulary. The resulting pixels are useful for testing the pipeline.
No pretrained files or Python model packages are required in this mode.

## Pretrained checkpoints

Install the Python dependencies in a virtual environment. Set `PYTHON_BIN`
to that environment's interpreter. Model inference and training run in Ruby.
Python handles Hugging Face downloads, SentencePiece tokenization, optional
Pillow decoding and the Hugging Face datasets API.

```bash
python -m pip install -r flux/requirements.txt
bundle exec ruby flux/txt2image.rb --model schnell --steps 4 --output sample.ppm "A red bicycle"
bundle exec ruby flux/generate_interactive.rb --model dev
```

The first run downloads large model files from the corresponding
[FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell)
or [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)
repository. Some models require access approval and a Hugging Face token.

Use `--model-dir PATH` to load a complete local snapshot without downloading.
It should contain `flux1-schnell.safetensors` or `flux1-dev.safetensors`,
`ae.safetensors`, `text_encoder/`, `text_encoder_2/`, `tokenizer/` and
`tokenizer_2/`. The T5 loader supports a single local safetensors file or
an index with multiple shards. When using the download path, set `FLUX_SCHNELL`,
`FLUX_DEV` and `AE` to override individual weight paths. The loader checks
keys and shapes, and missing or incompatible checkpoints stop the run.

Use `--quantize` for weight quantization. On multiple MLX ranks, the CLI
splits a divisible batch across ranks and gathers results on rank zero.
For uneven batches or `--force-shard`, it splits whole attention heads and
MLP channels across ranks. The group size must divide both. Each rank needs
the same weights and prompt. Sharding fuses LoRA adapters before quantization.
The CLI writes PPM output only on rank zero.

## DreamBooth

Provide a Hugging Face dataset with an image and prompt in each training row,
or use a local directory with `train.jsonl` and one record per image.

```json
{"image":"bicycle.png","prompt":"A red bicycle"}
```

```bash
bundle exec ruby flux/dreambooth.rb --model dev --progress-prompt "A red bicycle" \
  --iterations 50 --batch-size 1 --output-dir tmp/flux-adapter path/to/dataset
bundle exec ruby flux/txt2image.rb --model dev --adapter tmp/flux-adapter/final_adapters.safetensors \
  --fuse-adapter "A red bicycle by a stream"
```

Training freezes the base model, accumulates LoRA gradients, and uses linear
warmup followed by cosine decay. The saved safetensors adapter includes the
rank and number of blocks. The CLI also reads older Ruby NPZ adapters with
their JSON sidecars. Use `--offline` with binary PPM (P6) images to test the
training loop locally on the compact architecture.

## Checkpoint parity

To check the loader with small local weights, run the following commands in
an active Python virtual environment.

```bash
git submodule update --init mlx-examples
python -m pip install -r benchmark/requirements.txt
PYTHON_BIN=python bundle exec ruby test/flux_round_trip.rb
```

The test creates miniature external checkpoints from Python MLX, including
a two-shard T5 encoder and a local SentencePiece model. It compares token
IDs, text features, encoded and decoded images, and the transformer prediction
against both Ruby implementations. No pretrained checkpoint is downloaded.
