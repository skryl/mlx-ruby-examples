# Graph convolutional network

Both implementations train a node classifier. The default dataset is a
synthetic graph. Use `--gpu` in place of `--cpu` to request GPU training.

```bash
bundle exec ruby gcn/test.rb
bundle exec ruby no_dsl/gcn/test.rb
bundle exec ruby gcn/main.rb --cpu --synthetic --epochs 20
```

## Keep the best checkpoint

The DSL trainer monitors validation loss. Use `--patience` and `--min-delta`
to control early stopping. To keep the best weights and resume later, save
a run report.

```bash
bundle exec ruby gcn/main.rb --synthetic --epochs 10 --run-bundle tmp/gcn.json
bundle exec ruby gcn/main.rb --synthetic --epochs 20 --resume-from tmp/gcn.json
```

The first command saves the best checkpoint at `tmp/gcn.json.safetensors`.
Use `--best-ckpt PATH` to override its location. `--resume-from` accepts
the report or checkpoint. Keep the checkpoint's `.mlxmeta.json` sidecar
for the optimizer state and epoch count.

## Train on Cora

Install NumPy and SciPy in a virtual environment. The first real run downloads
the citation graph and caches the processed arrays in `gcn/data/cora_processed.npz`.

```bash
python -m pip install -r gcn/requirements.txt
bundle exec ruby gcn/main.rb --real --data-root gcn/data --epochs 100
```
