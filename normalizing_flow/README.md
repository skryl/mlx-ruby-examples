# RealNVP normalizing flow

Train a flow on generated two-moons data. The model checks cover shapes,
invertibility and a training step. No dataset download is needed.

```bash
bundle exec ruby normalizing_flow/test.rb
bundle exec ruby no_dsl/normalizing_flow/test.rb
bundle exec ruby normalizing_flow/main.rb --cpu \
  --n-steps 200 --n-batch 64 --n-transforms 6 --output normalizing_flow/samples.npz
```

The archive contains the training points under `original` and samples under
`transform_0` through `transform_6`. Compare successive arrays to see how
each coupling transform changes the distribution. The benchmark compares
the log density of a fixed batch.

See [bijectors.rb](bijectors.rb) for the affine and masked coupling transforms
and [flows.rb](flows.rb) for the conditioner and RealNVP model.
