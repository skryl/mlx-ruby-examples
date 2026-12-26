# MusicGen (MLX Ruby + DSL)

Ruby/DSL port of `mlx-examples/musicgen`.

## Files

- `musicgen.rb`: MusicGen model, cache, transformer blocks, sampling helpers, and pretrained-loading utilities.
- `generate.rb`: text-to-audio generation CLI.
- `utils.rb`: audio saving utility.
- `encodec.rb`: local wrapper for the Ruby EnCodec implementation.
- `t5.rb`: local wrapper for the Ruby T5 implementation.
- `test.rb`: local model/cache/sampling/generation tests.
- `python/snapshot_download.py`: Hugging Face snapshot bridge.
- `python/extract_state_dict.py`: converts MusicGen `state_dict.bin` to `.npz` for Ruby loading.

## Setup

Install optional Python dependencies for bridge scripts:

```bash
pip install -r musicgen/requirements.txt
```

## Checkpoints

The pretrained loader validates the upstream MusicGen decoder state dictionary
together with the separate T5 and EnCodec components. It accepts
`state_dict.bin` with a `best_state` dictionary or local `state_dict.npz` and
`state_dict.safetensors` files using those parameter names. Use
`--text-model` and `--text-weights` to select a local Transformers T5 directory
and a converted T5 NPZ file. Pass `--audio-model` to use a local
[MLX EnCodec checkpoint](../encodec). Otherwise the loader resolves both models
from the decoder config and converts T5 in a temporary directory.

## Generate

```bash
bundle exec ruby musicgen/generate.rb \
  --model facebook/musicgen-medium \
  --text "happy rock" \
  --max-steps 200 \
  --output-path musicgen/out.wav
```

## Test

The tests use small random models and synthetic tensors. Sampling uses
temperature and top-k filtering. Set temperature to zero for greedy selection.
The delayed codebook pattern requires at least one step per codebook.

```bash
bundle exec ruby musicgen/test.rb
bundle exec ruby no_dsl/musicgen/test.rb
```
