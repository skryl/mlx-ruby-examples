# Convolutional VAE on MNIST

Train a convolutional variational autoencoder to reconstruct grayscale images.
Start with the local model checks or a synthetic training run.

```bash
bundle exec ruby cvae/test.rb
bundle exec ruby no_dsl/cvae/test.rb
bundle exec ruby cvae/main.rb --cpu --synthetic --epochs 1 --batch-size 32 \
  --train-size 512 --test-size 128 --save-dir cvae/models_smoke
```

Under `--save-dir`, the DSL trainer writes `weights.npz`, epoch checkpoints
in `checkpoints/`, and PGM grids showing reconstructions and generated samples.
Use `--no-save-images` to skip the grids.

## Train on real images

Install NumPy in a virtual environment for the dataset loader. Choose one
dataset and keep the output directories separate.

```bash
python -m pip install -r cvae/requirements.txt
bundle exec ruby cvae/main.rb --dataset mnist --data-root cvae/data \
  --epochs 50 --save-dir cvae/models
bundle exec ruby cvae/main.rb --dataset fashion_mnist --data-root cvae/data \
  --epochs 50 --save-dir cvae/models_fashion
```
