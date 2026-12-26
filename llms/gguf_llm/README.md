# GGUF LLM (MLX Ruby + DSL)

Ruby/DSL port of `mlx-examples/llms/gguf_llm`.

## Files

- `models.rb`: GGUF model loader, tokenizer bridge, and generation core.
- `utils.rb`: sentencepiece tokenizer construction helpers from GGUF metadata.
- `generate.rb`: CLI text generation entrypoint.
- `test.rb`: local tests for model behavior and helper mappings.

## Setup

Install Python dependencies used by tokenizer and download bridges:

```bash
python3 -m pip install sentencepiece protobuf huggingface_hub
```

## Run

Using a local GGUF file:

```bash
ruby llms/gguf_llm/generate.rb \
  --gguf /path/to/model.gguf \
  --prompt "Write a quicksort in Python" \
  --max-tokens 100
```

Download from Hugging Face repo automatically:

```bash
ruby llms/gguf_llm/generate.rb \
  --repo TheBloke/Mistral-7B-v0.1-GGUF \
  --gguf mistral-7b-v0.1.Q8_0.gguf \
  --prompt "Write a quicksort in Python"
```

## Notes

- Supported quantization paths in this port match the Python example behavior:
  - `Q4_0` / `Q4_1` (4-bit)
  - `Q8_0` (8-bit)
- Other GGUF quantizations are loaded with a warning and cast to `float16`.

## Test

Run the model checks without weights.

```bash
ruby llms/gguf_llm/test.rb
```



After installing the tokenizer dependencies, run the local round-trip test.
It writes a synthetic GGUF file with a vocabulary large enough to exercise
the streaming metadata bridge and checks the text produced by both CLIs.

```bash
bundle exec ruby test/gguf_round_trip.rb
```
