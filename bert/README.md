# BERT

From the repository root, run the synthetic BERT examples without downloading
a model or installing PyTorch.

```bash
bundle exec ruby bert/test.rb
bundle exec ruby no_dsl/bert/test.rb
```

## Convert and run a Transformers checkpoint

Install the conversion and tokenizer dependencies in a virtual environment.
The converter writes weights and a matching `.config.json` file.

```bash
python -m pip install -r bert/requirements.txt
bundle exec ruby bert/convert.rb \
  --bert-model bert-base-uncased --mlx-model bert/weights/bert-base-uncased.npz
bundle exec ruby bert/model.rb \
  --bert-model bert-base-uncased --mlx-model bert/weights/bert-base-uncased.npz \
  --config-path bert/weights/bert-base-uncased.config.json \
  --text "This is an example of BERT working in MLX Ruby."
```

The runner prints sequence and pooled output shapes. Use `--json-out PATH`
to save the tensors.

## Compare with PyTorch

The optional integration check uses the converted checkpoint and the matching
Hugging Face reference model. The standard `MODELS=bert` benchmark compares
a reduced model against Python MLX instead.

```bash
bundle exec ruby bert/test.rb --integration \
  --bert-model bert-base-uncased --mlx-model bert/weights/bert-base-uncased.npz \
  --config-path bert/weights/bert-base-uncased.config.json \
  --text "This is an example of BERT working in MLX Ruby."
```
