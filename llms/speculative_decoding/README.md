# Speculative decoding with T5

The draft model proposes tokens and the target model verifies them. The
offline examples check the model, cache reuse and cache truncation.

```bash
bundle exec ruby llms/speculative_decoding/test.rb
bundle exec ruby no_dsl/llms/speculative_decoding/test.rb
```

## Prepare both checkpoints

Use `t5-base` as the target and `t5-small` as the draft. The CLI loads both
models even in regular decoding mode. Keep the resulting `t5-base.npz` and
`t5-small.npz` files in the directory from which you run the CLI.

```bash
python -m pip install transformers numpy torch sentencepiece
bundle exec ruby llms/speculative_decoding/convert.rb --model t5-base --dtype float32
bundle exec ruby llms/speculative_decoding/convert.rb --model t5-small --dtype float32
```

## Compare the decoders

Use the same prompt and token limit for both runs. Speculative decoding also
reports how many draft tokens were accepted and how many decoding steps ran.

```bash
bundle exec ruby llms/speculative_decoding/main.rb \
  --model-name t5-base --draft-model-name t5-small --max-tokens 100 \
  --num-draft 5 --delta 0.1
bundle exec ruby llms/speculative_decoding/main.rb \
  --model-name t5-base --draft-model-name t5-small --max-tokens 100 \
  --regular-decode
```
