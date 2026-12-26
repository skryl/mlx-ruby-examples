# MusicGen

The local checks use random miniature models and synthetic tensors. They
exercise the decoder, cache and delayed codebook pattern. Python parity
compares decoder logits for fixed audio tokens and conditioning.

```bash
bundle exec ruby musicgen/test.rb
bundle exec ruby no_dsl/musicgen/test.rb
```

## Prepare the three components

Install the optional packages in a virtual environment with
`python -m pip install -r musicgen/requirements.txt`. The pretrained loader
needs three compatible components.

| Component | Local inputs |
| --- | --- |
| Decoder | `--model` points to a directory with `config.json` and `state_dict.bin` containing `best_state`, or a `state_dict.npz` or `state_dict.safetensors` file with the same keys. |
| Text encoder | `--text-model` selects a Transformers [T5](../t5/README.md) directory and `--text-weights` selects its converted NPZ file. |
| Audio decoder | `--audio-model` selects a converted [EnCodec](../encodec/README.md) directory. |

If you omit the text and audio overrides, the loader derives them from the
decoder config. The first run may download multiple checkpoints and convert
T5 in a temporary directory.

```bash
bundle exec ruby musicgen/generate.rb \
  --model facebook/musicgen-medium \
  --text "happy rock" \
  --max-steps 200 \
  --output-path musicgen/out.wav
```

Sampling uses temperature and top-k filtering. A temperature of zero selects
the highest-scoring token. Allow at least one step per codebook.
