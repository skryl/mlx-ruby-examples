# T5

Run both implementations on synthetic token IDs before downloading a model.

```bash
bundle exec ruby t5/test.rb
bundle exec ruby no_dsl/t5/test.rb
```

## Convert a checkpoint

Install the converter and tokenizer dependencies in a virtual environment.
Supply a Hugging Face model ID or a local Transformers directory.

```bash
python -m pip install -r t5/requirements.txt
bundle exec ruby t5/convert.rb --model t5-small --dtype float32
```

This writes `t5-small.npz`. To change the destination, pass `--output PATH`
to the converter and `--weights-path PATH` to the inference script. Use the
same `--model` in both commands so the tokenizer, activation function and
decoder scaling match the weights.

## Generate text or inspect encoder outputs

```bash
bundle exec ruby t5/main.rb --model t5-small --prompt "translate English to German: A tasty apple"
bundle exec ruby no_dsl/t5/main.rb --model t5-small --encode-only \
  --prompt "translate English to German: That is good."
```

For the separate Transformers reference, run
`bundle exec ruby t5/hf_t5.rb --model t5-small`. Add `--encode-only` to
inspect its encoder outputs.
