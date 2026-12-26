# CIFAR-10 ResNet

Run the offline examples and train a small ResNet on synthetic images.
Replace `--cpu` with `--gpu` to require an available GPU.

```bash
bundle exec ruby cifar/test.rb
bundle exec ruby no_dsl/cifar/test.rb
bundle exec ruby cifar/main.rb --cpu --synthetic --epochs 1 --batch-size 64 \
  --train-samples 2048 --test-samples 512 --arch resnet20
```

## Train on CIFAR-10

Install the dataset dependencies in a virtual environment. The first run
prepares `cifar10_train.npz` and `cifar10_test.npz` in `--data-root`.

```bash
python -m pip install -r cifar/requirements.txt
bundle exec ruby cifar/main.rb --data-root cifar/data --epochs 30 --batch-size 256 --arch resnet20
```

See [resnet.rb](resnet.rb) for the available architectures. The top-level
script uses the DSL trainer on a single device. Distributed training uses an
explicit loop to aggregate gradients across processes.
