# EnCodec

The Ruby implementations support convolution, transposed convolution, LSTM
layers, weight normalization and time group normalization. Start with small
local models that need no downloaded weights.

```bash
bundle exec ruby encodec/test.rb
bundle exec ruby no_dsl/encodec/test.rb
```

The Python reference uses a custom Metal kernel for its LSTM. CPU comparisons
exercise convolution and quantization. The Ruby checks also run recurrent
layers on CPU.

## Convert a checkpoint

Provide a Transformers directory containing `config.json` and a single
`model.safetensors` file, a Hugging Face repository ID or a variant such
as `24khz`, `32khz` or `48khz`. Install the download dependency in a virtual
environment for remote models.

```bash
python -m pip install -r encodec/requirements.txt
bundle exec ruby encodec/convert.rb --model 48khz --dtype float32 \
  --output encodec/mlx_models/encodec
```

The converter folds weight normalization, changes convolution kernel layouts
and merges LSTM biases. Keep the resulting config and weights together.

## Reconstruct audio

Both commands load the converted model. The first uses a second of synthetic
samples. The second reads a file and requires `ffmpeg` on your PATH.

```bash
bundle exec ruby encodec/example.rb --model encodec/mlx_models/encodec \
  --seconds 1.0 --output encodec/synthetic.wav
bundle exec ruby encodec/example.rb --model encodec/mlx_models/encodec \
  --input path/to/audio.wav --bandwidth 3.0 --output encodec/reconstructed.wav
```
