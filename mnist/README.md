# MNIST and Fashion-MNIST

Train a multilayer perceptron on handwritten digits or clothing images.
Start with a small synthetic dataset from the repository root.

```bash
bundle exec ruby mnist/test.rb
bundle exec ruby no_dsl/mnist/test.rb
bundle exec ruby mnist/main.rb --cpu --synthetic --epochs 1 \
  --batch-size 128 --train-size 4096 --test-size 1024
```

## Compile the training step

Both implementations accept `--cpu` and `--gpu`. On Apple silicon, the GPU
commands require Metal. The first epoch includes compilation time. A shorter
final batch can cause MLX to trace another graph.

```bash
bundle exec ruby mnist/main.rb --gpu --synthetic --compile --epochs 2 --train-size 1000 --test-size 100
bundle exec ruby no_dsl/mnist/main.rb --gpu --synthetic --compile --epochs 2 --train-size 1000 --test-size 100
```

The DSL trainer compiles the loss, gradients and evaluation and applies the
optimizer update separately. The plain version captures model and optimizer
state to compile the complete update.

## Resume a DSL run

```bash
bundle exec ruby mnist/main.rb --synthetic --epochs 1 --run-bundle tmp/mnist.json
bundle exec ruby mnist/main.rb --synthetic --epochs 2 --resume-from tmp/mnist.json
```

`--run-bundle PATH` saves a report and a checkpoint at `PATH.safetensors`.
`--resume-from` accepts either path. Keep the checkpoint's `.mlxmeta.json`
sidecar to restore optimizer state and epoch count. Set `--epochs` to the new
total, so the second command above trains one additional epoch.

## Download a dataset

Install NumPy in a virtual environment for the Python dataset loader. It
downloads and caches the selected dataset under `--data-root`.

```bash
python -m pip install -r mnist/requirements.txt
bundle exec ruby mnist/main.rb --dataset mnist --data-root mnist/data --epochs 10
bundle exec ruby mnist/main.rb --dataset fashion_mnist --data-root mnist/data --epochs 10
```
