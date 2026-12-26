# MNIST MLP (MLX Ruby + DSL)

Ruby port of `mlx-examples/mnist` with a Python bridge for dataset preparation.

## Files

- `mnist.rb`: MNIST/Fashion-MNIST dataset loader and synthetic fallback.
- `main.rb`: MLP training script.
- `test.rb`: local forward/training/data tests.
- `python/prepare_dataset.py`: Python bridge script that downloads/parses IDX files into `.npz`.

## Setup

Install Python dependency for the dataset bridge:

```bash
pip install -r mnist/requirements.txt
```

## Run

Train on synthetic data (fast smoke run):

```bash
ruby mnist/main.rb --synthetic --epochs 1 --batch-size 128 --train-size 4096 --test-size 1024
```

Train on MNIST (downloads and caches into `--data-root`):

```bash
ruby mnist/main.rb --dataset mnist --data-root mnist/data --epochs 10
```

Train on Fashion-MNIST:

```bash
ruby mnist/main.rb --dataset fashion_mnist --data-root mnist/data --epochs 10
```

## Compiled training

Pass `--compile` to compile the loss, gradients and evaluation with MLX 0.33.
The DSL trainer applies the optimizer update. The plain version captures both
model and optimizer state and compiles the entire update step. MLX can trace
a separate graph for a short final batch. The first epoch includes compilation
time. Both versions accept `--cpu` and `--gpu`.

```bash
bundle exec ruby mnist/main.rb --synthetic --compile --epochs 2 --train-size 1000 --test-size 100
bundle exec ruby no_dsl/mnist/main.rb --synthetic --compile --epochs 2 --train-size 1000 --test-size 100
```

## DSL Notes

- `main.rb` uses `MLX::DSL.experiment` + `MLX::DSL::Trainer` with `MLX::DSL::Data` pipelines.
- `--run-bundle PATH` writes the DSL report and a checkpoint at `PATH.safetensors`.
- `--resume-from SOURCE` accepts the report or checkpoint path. Keep the
  checkpoint's `.mlxmeta.json` sidecar with it to restore the optimizer and
  epoch count. Set `--epochs` to the new total number of epochs.

```bash
bundle exec ruby mnist/main.rb --synthetic --epochs 1 --run-bundle tmp/mnist.json
bundle exec ruby mnist/main.rb --synthetic --epochs 2 --resume-from tmp/mnist.json
```

Run on GPU:

```bash
ruby mnist/main.rb --gpu --synthetic --epochs 1
```

## Test

```bash
ruby mnist/test.rb
```
