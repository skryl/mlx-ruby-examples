# Mixtral

Run the two small mixture-of-experts models before preparing full weights.

```bash
bundle exec ruby llms/mixtral/test.rb
bundle exec ruby no_dsl/llms/mixtral/test.rb
```

## Convert consolidated shards

The converter expects numbered `consolidated.*.pt` files and `tokenizer.model`
in the same directory. A snapshot containing only Transformers safetensors
will not supply these shards. Use [params.json](params.json) for the default
architecture or pass `--params-path` for a compatible configuration.

Activate a Python virtual environment and set `MIXTRAL_MODEL` to your
local checkpoint directory. Run the converter from the examples repository.

```bash
python -m pip install -r llms/requirements.txt
export MIXTRAL_MODEL=/path/to/Mixtral-8x7B-v0.1
bundle exec ruby llms/mixtral/convert.rb \
  --torch-path "$MIXTRAL_MODEL" --mlx-path llms/mixtral/mlx_model
```

For 4-bit conversion, add `--quantize --q-group-size 64 --q-bits 4`. Keep
the resulting `weights.*.npz` shards, `config.json` and `tokenizer.model`
together.

## Generate text

```bash
bundle exec ruby llms/mixtral/mixtral.rb \
  --model-path llms/mixtral/mlx_model --prompt "Write a quicksort in Ruby." \
  --max-tokens 100 --temp 0.0
```
