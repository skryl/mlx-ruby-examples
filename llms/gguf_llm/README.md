# GGUF language models

The loader expects a Llama-style GGUF file with `llama.*` architecture fields,
a vocabulary and the tokenizer's beginning, end and unknown token IDs. It
rebuilds a SentencePiece tokenizer from the file's metadata. Use the local
model checks to exercise both implementations without a checkpoint.

```bash
bundle exec ruby llms/gguf_llm/test.rb
bundle exec ruby no_dsl/llms/gguf_llm/test.rb
```

## Load a checkpoint

Install the tokenizer dependencies in an active virtual environment. The
round trip writes a temporary GGUF file and checks both generation CLIs using
a synthetic vocabulary. It does not download a model.

```bash
python -m pip install sentencepiece protobuf huggingface_hub
bundle exec ruby test/gguf_round_trip.rb
```

For inference, supply a local file or a repository and its exact filename.

```bash
bundle exec ruby llms/gguf_llm/generate.rb \
  --gguf /path/to/model.gguf --prompt "Write a quicksort in Ruby" --max-tokens 100

bundle exec ruby llms/gguf_llm/generate.rb \
  --repo TheBloke/Mistral-7B-v0.1-GGUF --gguf mistral-7b-v0.1.Q8_0.gguf \
  --prompt "Write a quicksort in Ruby"
```

The example has explicit paths for floating-point weights and the `Q4_0`,
`Q4_1` and `Q8_0` quantizations. Other variants depend on the native reader
and may fail to load. The `llms/gguf_llm` benchmark compares logits from a
small synthetic model. Use the round trip to exercise the file reader.
