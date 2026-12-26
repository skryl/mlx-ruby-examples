# MLX Ruby Examples

[![CI](https://github.com/skryl/mlx-ruby-examples/actions/workflows/ci.yml/badge.svg)](https://github.com/skryl/mlx-ruby-examples/actions/workflows/ci.yml)

[MLX Ruby Examples 0.33.0](CHANGELOG.md) pairs the
[Ruby bindings](https://github.com/skryl/mlx-ruby) with MLX 0.33.0.
The top-level examples use the Ruby DSL where applicable.
The [no_dsl](no_dsl) tree shows the corresponding implementations with plain
`MLX::NN` layers. The tests use small synthetic inputs and run on CPU without
downloading model weights.

## Start with MNIST

Use Ruby 3.4, 4.0 or 4.1 with Bundler 4, Python 3.11 or newer, Git, CMake
3.25 or newer and a C++20 compiler. [Gemfile](Gemfile) and the lockfile pin the `mlx` 0.33.0 gem
to a Git commit with its native MLX and ONNX submodules. Bundler builds the extension on
the first install.

On Linux, install BLAS and LAPACK headers before running Bundler. On Ubuntu,
run the following commands.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake libopenblas-dev liblapacke-dev
```

On macOS with Apple silicon, install Xcode and its Metal toolchain.

```bash
sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
xcodebuild -downloadComponent MetalToolchain
xcrun --find metal
```

From this directory, install dependencies and run both implementations.

```bash
bundle install
bundle exec ruby mnist/test.rb
bundle exec ruby no_dsl/mnist/test.rb
```

Use `bundle exec` before the `ruby` commands in individual model guides to
select the locked gem. Set `CMAKE_BUILD_PARALLEL_LEVEL=2` during installation
to limit the compiler's memory use. CPU is the default. To use an available
GPU, set `MLX_DEFAULT_DEVICE=gpu`. On supported Linux hosts, CUDA also requires
a CUDA toolkit and `MLX_BUILD_CUDA=ON` during the native build.
Training scripts also accept `--cpu` and `--gpu`. An explicit `--gpu` request
fails when no GPU is available.

## Explore the models

- **Classification and training** · [MNIST](mnist), [CIFAR](cifar), [GCN](gcn), [normalizing flows](normalizing_flow)
- **Text** · [BERT](bert), [T5](t5), [Transformer LM](transformer_lm), [LoRA](lora)
- **Language model inference** · [Llama](llms/llama), [Mistral](llms/mistral), [Mixtral](llms/mixtral), [GGUF](llms/gguf_llm), [speculative decoding](llms/speculative_decoding)
- **Images** · [CVAE](cvae), [FLUX](flux), [Stable Diffusion](stable_diffusion)
- **Video** · [Wan 2.1](video/wan2.1)
- **Multimodal** · [CLIP](clip), [LLaVA](llava), [Segment Anything](segment_anything)
- **Audio** · [EnCodec](encodec), [MusicGen](musicgen), [Speech Commands](speechcommands), [Whisper](whisper)

For real datasets, conversion or pretrained models, see the individual model
guides. Install their Python dependencies in a virtual environment. The
top-level `requirements.txt` includes all optional model dependencies, including
PyTorch. The Ruby tests only need Python's standard library for NPZ files.

## Test the examples

```bash
bundle exec rake test
MODELS=mnist,bert bundle exec rake test:dsl
MODELS=mnist,bert bundle exec rake test:no_dsl
```

Each model runs in a separate Ruby process. Use `test:old` to run the model
scripts directly for both variants.

## Compare against Python

Initialize the [Python examples](https://github.com/ml-explore/mlx-examples)
submodule. The benchmarks use a dedicated environment under `tmp/benchmark/`
and install [the reference dependencies](benchmark/requirements.txt) on the
first run. Use Python 3.11 or newer. CI tests Python 3.12.

```bash
git submodule update --init mlx-examples
DEVICES=cpu MODELS=mnist,bert bundle exec rake benchmark
DEVICES=cpu MODELS=mnist,bert bundle exec rake benchmark:no_dsl
```

Omit `MODELS` to run the entire suite. By default the runner selects every
device supported by both Ruby and Python. Set `DEVICES=cpu`, `DEVICES=gpu` or
`DEVICES=cpu,gpu` to select devices explicitly. The Linux Python environment
uses `mlx[cpu]`. To reuse an existing environment with matching MLX 0.33.0
packages, including CUDA builds, set `PYTHON_BIN` to its Python executable and
`SKIP_PYTHON_REQUIREMENTS=1`.

```bash
RUNS=10 WARMUP=2 BENCH_TIMEOUT=1200 bundle exec rake benchmark
```

The runner measures all 24 Python and Ruby synthetic workloads and compares
shapes and values using the same inputs. A failed run or parity mismatch on
any selected device fails the task. A dash in the table marks an unmeasured
device. Inspect `tmp/benchmark/results/latest.json` for timings and
`tmp/benchmark/logs/` for subprocess output. These timings include model setup.

For additional checkpoint tests, activate a Python virtual environment and
install the reference packages there. The commands below create small weights
locally and check the Ruby loaders and predictions without pre-trained models.

```bash
python -m pip install -r benchmark/requirements.txt
PYTHON_BIN=python bundle exec ruby test/gguf_round_trip.rb
PYTHON_BIN=python bundle exec ruby test/flux_round_trip.rb
PYTHON_BIN=python bundle exec ruby test/whisper_round_trip.rb
```

Both GitHub Actions workflows test Ruby 3.4, 4.0 and 4.1. The
[CPU workflow](.github/workflows/ci.yml) runs on Linux and macOS for pull
requests and main branch pushes, and on Linux for manual runs. The
[Metal workflow](.github/workflows/gpu.yml) requires a working Apple GPU
before testing both Ruby variants against Python. Failed benchmarks upload
logs and results separately for each device, OS and Ruby version.

The [older performance snapshot](https://github.com/skryl/mlx-ruby-examples/blob/5d5d9cad15a94e6e4480cf897cddcc19c9d11b0c/README.md#benchmarks)
used MLX 0.30.7.3 and different benchmark code.
