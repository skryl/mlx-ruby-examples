# Transformer language model

Train a decoder-only Transformer from scratch. The synthetic run below
reports every five iterations and evaluates every ten. Use `--gpu` in place
of `--cpu` for GPU training.

```bash
bundle exec ruby transformer_lm/test.rb
bundle exec ruby no_dsl/transformer_lm/test.rb
bundle exec ruby transformer_lm/main.rb --cpu --synthetic \
  --num-iters 20 --steps-per-report 5 --steps-per-eval 10 \
  --batch-size 4 --context-size 64 --num-blocks 2 --dim 128 --num-heads 4
```

## Train on text

The dataset loader supports `ptb`, `wikitext2`, `wikitext103` and `enwik8`.
The first run downloads missing data into the cache selected by `--data-root`.
WikiText and enwik8 require the `unzip` command.

```bash
bundle exec ruby transformer_lm/main.rb --dataset ptb --data-root transformer_lm/data \
  --batch-size 2 --context-size 1024 --num-blocks 12 --dim 1024 --num-heads 16
```

`--checkpoint` enables gradient checkpointing to reduce activation memory.
Use `--eval-test` to evaluate the test split after training.
