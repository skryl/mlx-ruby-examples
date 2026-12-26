# Changelog

## 0.33.0

This source release targets MLX 0.33.0. Install dependencies with Bundler and
run examples from the checkout. The [setup guide](README.md) covers Linux CPU
and macOS Metal builds.

### Models

- Added [Wan 2.1](video/wan2.1) text-to-video and image-to-video examples,
  including T5 and CLIP encoders, a causal video autoencoder, Euler and UniPC
  sampling, an offline fixture and ONNX export.
- Updated [FLUX](flux) with joint attention, rotary embeddings, pretrained
  checkpoint loading, a convolutional autoencoder, quantized sharding and
  portable LoRA adapters.
- Updated [Whisper](whisper) to use native speech features, a convolutional
  encoder, cached decoding, byte-pair tokenization and word alignment. The
  local Whisper API is now 0.2.0.
- Replaced EnCodec's linear approximations with native convolutions,
  transposed convolutions and recurrent layers. The converter accepts
  Transformers checkpoints with time group or weight normalization.
- Updated T5 checkpoint conversion, output scaling and gated GELU activation
  for current Transformers configs. MusicGen now loads its T5 and EnCodec
  components explicitly and applies the delayed codebook pattern.
- Added compiled MNIST training and evaluation, restored optimizer and model
  state when resuming MNIST and GCN, and fixed CVAE training on labeled batches.
- Updated BERT conversion, GGUF metadata handling and LLaVA generation for
  current checkpoints and the Ruby MLX API.

### Compatibility and verification

- Pinned Ruby MLX, Python MLX and the reference examples. Both the DSL and
  plain Ruby implementations launch from a clean checkout.
- Compared inputs, outputs and values across 24 models per implementation.
  The runner reports unavailable devices and parity failures as errors.
- Added checkpoint comparisons using local GGUF, FLUX and Whisper fixtures.
  GitHub Actions tests Ruby 3.4, 4.0 and 4.1 on CPU and Apple Metal.

### Upgrade notes

Initialize the `mlx-examples` submodule for Python comparisons or pretrained
Whisper vocabulary files. Keep each training checkpoint and its
`.mlxmeta.json` sidecar with the run report. The old example benchmarks used
different workloads, so their timings cannot be compared directly.

### Scope and known limits

- The CPU and Metal suites use reduced model sizes and synthetic inputs. They
  check numerical behavior on those fixtures. They do not measure the quality
  of full-size pretrained checkpoints or validate multi-host performance.
- Standalone CLIP and Stable Diffusion remain small illustrative pipelines.
  CLIP uses a byte tokenizer. The Stable Diffusion examples use synthetic
  weights and PPM image files.
- The LLaVA example supports a Llama language model, a CLIP vision encoder
  and a single image-bearing input per batch. Where configured, LLaVA, GGUF
  and LoRA examples support linear RoPE scaling.
- Whisper supports greedy and temperature sampling, without beam search.
  The Whisper and EnCodec converters expect unsharded input checkpoints.
  MusicGen expects the upstream decoder state dictionary and separate T5 and
  EnCodec checkpoints.
- The Python EnCodec reference uses a custom Metal kernel for its recurrent
  layers. CPU parity compares the convolutional and quantization paths. The
  Ruby tests also exercise recurrent layers on CPU.
