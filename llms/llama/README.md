# Llama and TinyLlama

From the repository root, run both synthetic models without downloading weights.

```bash
bundle exec ruby llms/llama/test.rb
bundle exec ruby no_dsl/llms/llama/test.rb
```

## Convert a local checkpoint

For `--model-name llama`, point `--torch-path` at a directory containing
`consolidated.*.pth` shards, `params.json` and `tokenizer.model`. For
`--model-name tiny_llama`, supply a local Transformers checkpoint with
`tokenizer.model`. Install the converter dependencies in a virtual environment.

```bash
python -m pip install -r llms/requirements.txt
bundle exec ruby llms/llama/convert.rb \
  --torch-path /path/to/llama --model-name llama --mlx-path llms/llama/mlx_model
```

For 4-bit weights, add `--quantize --q-group-size 64 --q-bits 4` and choose
a separate output directory. Keep the generated NPZ files, `config.json` and
`tokenizer.model` together.

## Generate text

```bash
bundle exec ruby llms/llama/llama.rb \
  --model-path llms/llama/mlx_model --prompt "Explain how rainbows form." \
  --max-tokens 100 --temp 0.0
```
