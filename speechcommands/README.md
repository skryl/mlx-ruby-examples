# Speech Commands Keyword Transformer

Try the keyword classifier with synthetic audio features. Choose `kwt1`,
`kwt2` or `kwt3` with `--arch`.

```bash
bundle exec ruby speechcommands/test.rb
bundle exec ruby no_dsl/speechcommands/test.rb
bundle exec ruby speechcommands/main.rb --cpu --synthetic --epochs 1 --batch-size 32 \
  --num-classes 12 --train-samples 256 --val-samples 64 --test-samples 64
```

## Train on preprocessed features

`--real` expects a single NPZ file with a feature array and integer labels
for each split. The default feature shape is `[N,98,40,1]`. Match
`--num-classes` to your labels.

| Split | Features | Labels |
| --- | --- | --- |
| Training | `train_audio` | `train_label` |
| Validation | `validation_audio` | `validation_label` |
| Test | `test_audio` | `test_label` |

```bash
bundle exec ruby speechcommands/main.rb --real \
  --data-file speechcommands/data/speechcommands_mfsc.npz \
  --arch kwt1 --epochs 100 --batch-size 256
```

For the DSL trainer, use `--patience` and `--min-delta` to control early
stopping on validation loss and `--best-ckpt PATH` to keep the best weights.
