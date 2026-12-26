# Whisper speech recognition

Run the same speech recognizer with the DSL in [whisper.rb](whisper.rb) or
[plain MLX layers](../no_dsl/whisper/whisper.rb). Both use a convolutional
encoder, a cached transformer decoder with tied embeddings, and MLX operations
for the audio spectrogram. The shared tokenizer reads the upstream byte-pair
vocabularies directly in Ruby.

## Try a local test

From the repository root, run the reduced synthetic models without downloading
weights or audio.

```bash
bundle exec ruby whisper/test.rb
bundle exec ruby no_dsl/whisper/test.rb
```

## Transcribe a recording

Install FFmpeg for audio files. The API also accepts a mono float waveform at
16 kHz. Initialize the pinned Python examples to get the English and
multilingual vocabularies. Alternatively, point `WHISPER_ASSETS` at a directory
containing `gpt2.tiktoken` and `multilingual.tiktoken`.

```bash
git submodule update --init mlx-examples
python3 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub
bundle exec ruby whisper/cli.rb --model mlx-community/whisper-tiny \
  --output-dir tmp/transcript --output-format all --word-timestamps true recording.wav
```

Pass a local MLX directory instead of the repository ID to work offline.
It must contain `config.json` and one of `model.safetensors`,
`weights.safetensors`, or `weights.npz`. The loader checks every parameter name
and shape and uses the quantization settings from the config. Use
`--fp16 false` for float32 inputs. The CLI also supports stdin with `-`,
`--task translate`, `--language en`, `--temperature 0,0.2,0.4` and time ranges in
seconds such as `--clip-timestamps 5,20,40,52`. Writers support TXT, VTT, SRT,
TSV and JSON.

```ruby
require_relative "whisper/mlx_whisper"

result = WhisperExample.transcribe(
  "recording.wav", path_or_hf_repo: "mlx-community/whisper-tiny",
  initial_prompt: "Names to recognize", word_timestamps: true
)
puts result.fetch("text")
```

The transcriber uses multiple windows for long recordings. It can detect the
language of a multilingual model, retry with higher temperatures, skip silent
windows and condition the next window on the previous text. Word times use
cross-attention and dynamic time warping. Decoding supports greedy selection
and temperature sampling with `best_of`. Beam search is unsupported.

## Convert a checkpoint

The converter accepts Hugging Face aliases or repositories, local Transformers
directories with a single safetensors or PyTorch weights file, and local OpenAI
`.pt` checkpoints. PyTorch is only needed to read `.bin` or `.pt` files.

```bash
python -m pip install -r whisper/requirements.txt
bundle exec ruby whisper/convert.rb --torch-name-or-path tiny --mlx-path tmp/whisper
bundle exec ruby whisper/convert.rb --torch-name-or-path tiny --mlx-path tmp/whisper-4bit \
  --quantize --q-bits 4 --q-group-size 64
```

## Compare with Python

Run this check in a Python virtual environment. It creates local floating-point
and 4-bit Python MLX checkpoints. It compares the two Ruby variants against
both checkpoints and checks 80- and 128-channel spectrograms, tokenization,
language probabilities and greedy predictions.

```bash
git submodule update --init mlx-examples
python -m pip install -r benchmark/requirements.txt
PYTHON_BIN=python bundle exec ruby test/whisper_round_trip.rb
```
