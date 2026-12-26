# EnCodec (MLX Ruby + DSL)

The Ruby and plain MLX examples share convolution, transposed convolution and
LSTM layers. They support both weight normalization and time group
normalization, with causal or asymmetric padding.

## Files

- `encodec.rb`: EnCodec model/config, processor, quantizer, and pretrained-loading helpers.
- `utils.rb`: audio I/O utilities (`save_audio`, `load_audio`) with FFmpeg-based decoding.
- `example.rb`: encode/decode demo script.
- `convert.rb`: checkpoint conversion utility.
- `test.rb`: local model/preprocess/quantizer/audio utility tests.
- `python/snapshot_download.py`: Hugging Face snapshot bridge used by Ruby scripts.
- `python/upload_to_hub.py`: optional Hugging Face upload bridge for converted checkpoints.

## Setup

Install optional Python dependencies used by bridge scripts:

```bash
pip install -r encodec/requirements.txt
```

Install FFmpeg to enable `load_audio`:

```bash
brew install ffmpeg
```

## Convert a checkpoint

The converter reads a Transformers directory containing `config.json` and
`model.safetensors`. Supply a local directory, a Hugging Face repository ID,
or one of the documented variants. It folds PyTorch weight normalization,
converts convolution kernel layouts and merges LSTM biases. The resulting
`model.safetensors` and config can also be loaded by the upstream MLX example.

```bash
bundle exec ruby encodec/convert.rb --model 48khz --dtype float32 --output encodec/mlx_models/encodec
```

## Run Example

With synthetic audio:

```bash
bundle exec ruby encodec/example.rb --model encodec/mlx_models/encodec --seconds 1.0 --output encodec/reconstructed.wav
```

With an input audio file:

```bash
bundle exec ruby encodec/example.rb --model encodec/mlx_models/encodec --input path/to/audio.wav --output encodec/reconstructed.wav --bandwidth 3.0
```

## Test

```bash
bundle exec ruby encodec/test.rb
bundle exec ruby no_dsl/encodec/test.rb
```
