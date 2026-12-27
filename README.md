# MLX Ruby Examples

[![CI](https://github.com/skryl/mlx-ruby-examples/actions/workflows/ci.yml/badge.svg)](https://github.com/skryl/mlx-ruby-examples/actions/workflows/ci.yml)

Each [MLX Ruby](https://github.com/skryl/mlx-ruby) example has a DSL version
and a [plain Ruby version](no_dsl) built with `MLX::NN`. Start with synthetic
data, compare the two implementations with Python, or follow a
[model guide](#model-directory) to train or load weights.

[Release notes](https://github.com/skryl/mlx-ruby-examples/releases)

## Install and run MNIST

Use Ruby 3.4, 4.0 or 4.1, Bundler 4.1.4, Python 3.11 or newer, Git, CMake
3.25 or newer and a C++20 compiler. CI uses Python 3.12. The [Gemfile](Gemfile)
pins the MLX Ruby source and its native submodules. Bundler compiles the
extension on the first install.

On Ubuntu, install the build tools and the BLAS and LAPACK headers.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake libopenblas-dev liblapacke-dev
```

On Apple silicon, install Xcode and select its Metal toolchain.

```bash
sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
xcrun --find metal || xcodebuild -downloadComponent MetalToolchain
```

Run commands from the repository root. These two examples use small random
inputs and need no pretrained weights or third-party Python packages.

```bash
gem install bundler -v 4.1.4
CMAKE_BUILD_PARALLEL_LEVEL=2 bundle install
bundle exec ruby mnist/test.rb
bundle exec ruby no_dsl/mnist/test.rb
```

### Train on CPU or Metal

CPU is the default. Run one synthetic epoch with either implementation.

```bash
bundle exec ruby mnist/main.rb --cpu --synthetic --epochs 1 --train-size 1024 --test-size 128
bundle exec ruby no_dsl/mnist/main.rb --gpu --synthetic --epochs 1 --train-size 1024 --test-size 128
```

Both commands accept either device flag. On Apple silicon, `--gpu` requires
Metal. See [MNIST](mnist/README.md) for compiled training and resuming a run.
For scripts without a device flag, `MLX_DEFAULT_DEVICE=gpu` requests a GPU
but can fall back to CPU. To require a GPU, use a supported `--gpu` flag or
`DEVICES=gpu` for benchmarks. Linux CUDA builds also require the CUDA toolkit
and `MLX_BUILD_CUDA=ON` at installation.

## Model directory

The model name opens the guide. The next two columns link to the corresponding
`test.rb` files. Use the **DSL path** as the exact `MODELS` value for either
implementation. The last column describes optional work beyond the synthetic
checks.

| Guide | DSL path / `MODELS` | Plain Ruby path | Optional data or checkpoint |
| --- | --- | --- | --- |
| [BERT](bert/README.md) | [`bert`](bert/test.rb) | [`no_dsl/bert`](no_dsl/bert/test.rb) | Convert a Transformers model and compare PyTorch outputs |
| [CIFAR](cifar/README.md) | [`cifar`](cifar/test.rb) | [`no_dsl/cifar`](no_dsl/cifar/test.rb) | Prepare CIFAR-10 batches for ResNet training |
| [CLIP](clip/README.md) | [`clip`](clip/test.rb) | [`no_dsl/clip`](no_dsl/clip/test.rb) | Try the byte tokenizer or the separate Python converter |
| [CVAE](cvae/README.md) | [`cvae`](cvae/test.rb) | [`no_dsl/cvae`](no_dsl/cvae/test.rb) | Reconstruct MNIST or Fashion-MNIST images |
| [EnCodec](encodec/README.md) | [`encodec`](encodec/test.rb) | [`no_dsl/encodec`](no_dsl/encodec/test.rb) | Convert a checkpoint and reconstruct audio |
| [FLUX.1](flux/README.md) | [`flux`](flux/test.rb) | [`no_dsl/flux`](no_dsl/flux/test.rb) | Load schnell or dev weights and train LoRA adapters |
| [GCN](gcn/README.md) | [`gcn`](gcn/test.rb) | [`no_dsl/gcn`](no_dsl/gcn/test.rb) | Prepare the Cora citation graph |
| [LLaVA](llava/README.md) | [`llava`](llava/test.rb) | [`no_dsl/llava`](no_dsl/llava/test.rb) | Supply one image and a compatible LLaVA checkpoint |
| [GGUF](llms/gguf_llm/README.md) | [`llms/gguf_llm`](llms/gguf_llm/test.rb) | [`no_dsl/llms/gguf_llm`](no_dsl/llms/gguf_llm/test.rb) | Load a Llama-style GGUF file and tokenizer metadata |
| [Llama](llms/llama/README.md) | [`llms/llama`](llms/llama/test.rb) | [`no_dsl/llms/llama`](no_dsl/llms/llama/test.rb) | Convert Llama or TinyLlama weights |
| [Mistral](llms/mistral/README.md) | [`llms/mistral`](llms/mistral/test.rb) | [`no_dsl/llms/mistral`](no_dsl/llms/mistral/test.rb) | Convert a consolidated PyTorch checkpoint |
| [Mixtral](llms/mixtral/README.md) | [`llms/mixtral`](llms/mixtral/test.rb) | [`no_dsl/llms/mixtral`](no_dsl/llms/mixtral/test.rb) | Convert expert weight shards |
| [Speculative decoding](llms/speculative_decoding/README.md) | [`llms/speculative_decoding`](llms/speculative_decoding/test.rb) | [`no_dsl/llms/speculative_decoding`](no_dsl/llms/speculative_decoding/test.rb) | Convert target and draft T5 models |
| [LoRA](lora/README.md) | [`lora`](lora/test.rb) | [`no_dsl/lora`](no_dsl/lora/test.rb) | Train and fuse adapters using JSONL examples |
| [MNIST](mnist/README.md) | [`mnist`](mnist/test.rb) | [`no_dsl/mnist`](no_dsl/mnist/test.rb) | Train on MNIST or Fashion-MNIST |
| [MusicGen](musicgen/README.md) | [`musicgen`](musicgen/test.rb) | [`no_dsl/musicgen`](no_dsl/musicgen/test.rb) | Load the decoder, T5 and EnCodec separately |
| [Normalizing flow](normalizing_flow/README.md) | [`normalizing_flow`](normalizing_flow/test.rb) | [`no_dsl/normalizing_flow`](no_dsl/normalizing_flow/test.rb) | Train RealNVP on generated two-moons data |
| [Segment Anything](segment_anything/README.md) | [`segment_anything`](segment_anything/test.rb) | [`no_dsl/segment_anything`](no_dsl/segment_anything/test.rb) | Load an RGB image from an NPZ file |
| [Speech Commands](speechcommands/README.md) | [`speechcommands`](speechcommands/test.rb) | [`no_dsl/speechcommands`](no_dsl/speechcommands/test.rb) | Train on preprocessed audio features |
| [Stable Diffusion](stable_diffusion/README.md) | [`stable_diffusion`](stable_diffusion/test.rb) | [`no_dsl/stable_diffusion`](no_dsl/stable_diffusion/test.rb) | Try PPM image input with synthetic weights |
| [T5](t5/README.md) | [`t5`](t5/test.rb) | [`no_dsl/t5`](no_dsl/t5/test.rb) | Convert a Transformers checkpoint for inference |
| [Transformer LM](transformer_lm/README.md) | [`transformer_lm`](transformer_lm/test.rb) | [`no_dsl/transformer_lm`](no_dsl/transformer_lm/test.rb) | Train a language model on PTB or WikiText |
| [Wan 2.1](video/wan2.1/README.md) | [`video/wan2.1`](video/wan2.1/test.rb) | [`no_dsl/video/wan2.1`](no_dsl/video/wan2.1/test.rb) | Load Wan-AI snapshots for text or image conditioning |
| [Whisper](whisper/README.md) | [`whisper`](whisper/test.rb) | [`no_dsl/whisper`](no_dsl/whisper/test.rb) | Transcribe audio with MLX weights and tokenizer assets |

## Run the Ruby checks

`bundle exec rake test` runs the full offline suite, including both model
trees. Python's standard library handles NPZ files. To select individual
model scripts, use the filtered tasks below. `MODELS` also accepts a single ID.

```bash
MODELS=mnist,video/wan2.1 bundle exec rake test:dsl
MODELS=mnist,video/wan2.1 bundle exec rake test:no_dsl
```

## Compare against Python

Initialize the [upstream examples](https://github.com/ml-explore/mlx-examples)
submodule once. The first benchmark creates a virtual environment under
`tmp/benchmark/` and installs [the reference packages](benchmark/requirements.txt).
Run a small CPU comparison, or use the second command on a Metal Mac.

```bash
git submodule update --init mlx-examples
DEVICES=cpu MODELS=mnist,bert bundle exec rake benchmark benchmark:no_dsl
DEVICES=gpu MODELS=mnist,bert bundle exec rake benchmark benchmark:no_dsl
```

Omit `MODELS` to run all 24 examples. Omit `DEVICES` to use every device
available to both Ruby and Python MLX. An explicit `DEVICES=cpu,gpu` requires
both. To reuse a configured Python environment, set `PYTHON_BIN` to its
interpreter and `SKIP_PYTHON_REQUIREMENTS=1`. Use the same MLX version in both
runtimes. The default Linux reference environment uses `mlx[cpu]`.

### Read the results

Each task compares Ruby with Python on the same synthetic inputs. It checks
input shape, input values, output shape and output values. Two implementations
across 24 models give **48 comparisons and 192 checks per device**.

- The table shows CPU first, then GPU. `✓/-` means CPU passed and GPU was
  unmeasured. An unavailable requested device or a mismatch fails the task.
- Numeric values use an absolute tolerance of `0.001`. Small differences can
  produce distinct signatures while still passing. Look for the first differing
  value or dimension in `tmp/benchmark/logs/`.
- `tmp/benchmark/results/latest.json` contains the last task's report. Use
  the timestamped JSON files to compare both styles. Timings include model
  setup and exclude the Ruby comparison with Python. For repeated measurements,
  prefix the benchmark command with `RUNS=10 WARMUP=2 BENCH_TIMEOUT=1200`.

The comparisons cover reduced workloads, such as the LoRA linear layer or
Whisper decoder logits. They do not establish full checkpoint compatibility
or pretrained output quality. The EnCodec reference includes recurrent layers
on Metal only. See [known limits](CHANGELOG.md#scope-and-known-limits).

## Checkpoints and real data

For the three local checkpoint checks, initialize `mlx-examples` as above
and install the reference packages in an active environment. These commands
create small local fixtures and need no pretrained downloads.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/requirements.txt
export PYTHON_BIN="$VIRTUAL_ENV/bin/python"
bundle exec ruby test/gguf_round_trip.rb
bundle exec ruby test/flux_round_trip.rb
bundle exec ruby test/whisper_round_trip.rb
```

GGUF checks tokenizer metadata and CLI generation. FLUX checks a sharded T5
encoder, tokenization, image encoding and transformer predictions. Whisper
checks audio features, tokenization, floating-point and quantized checkpoints.

For pretrained inference or real datasets, follow the model guide and install
its own `requirements.txt` in a virtual environment. The [combined list](requirements.txt)
includes large optional packages such as PyTorch. Some examples need additional
files, access to gated weights or external tools such as FFmpeg.

## Continuous integration

Both workflows cover Ruby 3.4, 4.0 and 4.1. [CPU CI](.github/workflows/ci.yml)
runs on Linux and macOS for pull requests and main branch pushes, and on
Linux for manual runs. [Metal CI](.github/workflows/gpu.yml) verifies that
Ruby and Python can use the Apple GPU before running both implementations.
Failed benchmarks upload logs and results by device, OS and Ruby version.
