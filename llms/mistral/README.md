# Mistral

Use the synthetic checks to try both implementations without a checkpoint.

```bash
bundle exec ruby llms/mistral/test.rb
bundle exec ruby no_dsl/llms/mistral/test.rb
```

## Convert and run Mistral 7B

The converter reads the original Mistral 7B v0.1 layout. Supply a directory
with `consolidated.00.pth`, `params.json` and `tokenizer.model`. Install
the converter and tokenizer dependencies in a virtual environment.

```bash
python -m pip install -r llms/requirements.txt
bundle exec ruby llms/mistral/convert.rb \
  --torch-path /path/to/mistral-7B-v0.1 --mlx-path llms/mistral/mlx_model
bundle exec ruby llms/mistral/mistral.rb \
  --model-path llms/mistral/mlx_model --prompt "Explain how rainbows form." \
  --max-tokens 100 --temp 0.0
```

For 4-bit conversion, add `--quantize --q-group-size 64 --q-bits 4` and
select a different output directory. The optional token comparison uses the
converted checkpoint.

```bash
bundle exec ruby llms/mistral/test.rb --integration-model-path llms/mistral/mlx_model
```
