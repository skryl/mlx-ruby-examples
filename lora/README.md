# LoRA adapters

Run training and fusion with a tiny base model and synthetic data.

```bash
bundle exec ruby lora/test.rb
bundle exec ruby no_dsl/lora/test.rb
```

## Train and reuse an adapter

`--synthetic-model` selects the base weights. The training CLI still needs a
dataset. Initialize the Python examples submodule to use its sample data or
pass a directory containing `train.jsonl` and `valid.jsonl` to `--data`.
The `--test` option also needs `test.jsonl`. Each line must be a JSON object
with a `text` field.

```bash
git submodule update --init mlx-examples
bundle exec ruby lora/lora.rb --synthetic-model --train \
  --data mlx-examples/lora/data --iters 100 --batch-size 4 \
  --lora-layers 1 --adapter-file lora/adapters.npz
bundle exec ruby lora/lora.rb --synthetic-model --lora-layers 1 \
  --adapter-file lora/adapters.npz --prompt "select the average price by category"
bundle exec ruby lora/fuse.rb --synthetic-model \
  --adapter-file lora/adapters.npz --save-path lora/fused_model
```

Keep the base model and layer count consistent when loading an adapter.
Use `--resume-adapter-file PATH` to start another training run from saved
adapter weights. The synthetic setup demonstrates the workflow with a byte
tokenizer and does not produce a trained SQL model.

## Use local weights

For a compatible Llama-style model, replace `--synthetic-model` in the
training command with `--real-model --model PATH`. Supply `config.json`,
NPZ or safetensors weights, and a tokenizer. Install the Hugging Face
tokenizer dependencies with `python -m pip install -r lora/requirements.txt`
in a virtual environment. The optional `lora/convert.rb` wrapper uses the
[Llama converter](../llms/llama/README.md) and its Python dependencies.
