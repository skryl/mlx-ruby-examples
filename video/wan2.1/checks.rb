# frozen_string_literal: true

require "optparse"
require_relative "wan/model"
require_relative "../../benchmark/parity"

module Wan
  module Checks
    SMALL = {
      in_dim: 4, out_dim: 4, dim: 24, ffn_dim: 48, freq_dim: 8, text_dim: 12,
      num_heads: 2, num_layers: 1, text_len: 4
    }.freeze

    module_function

    def run(model_class)
      seed = 21
      OptionParser.new do |parser|
        parser.on("--seed N", Integer, "Seed for the synthetic fixture") { |value| seed = value }
      end.parse!

      MX::Random.seed(seed)
      benchmark = ENV["MLX_BENCHMARK"] == "1"
      BenchmarkParity.prime_backend! if benchmark
      start = Process.clock_gettime(Process::CLOCK_MONOTONIC)

      model = model_class.new(**SMALL)
      BenchmarkDeterministic.reinitialize_module!(model) if benchmark
      x = MX.uniform([2, 4, 4, 4], -1.0, 1.0)
      t = MX.array([1.0])
      context = MX.uniform([4, 12], -1.0, 1.0)
      y, residual = model.call(x, t, context)
      MX.eval(y, residual)
      elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - start

      raise "Incorrect latent shape" unless y.shape == x.shape
      raise "Incorrect residual shape" unless residual.shape == [1, 8, 24]

      if benchmark
        return if ENV["MLX_BENCHMARK_DRYRUN"] == "1"

        BenchmarkParity.validate!(
          model_id: "video/wan2.1",
          inputs: { x: x, t: t, context: context },
          outputs: { y: y, residual: residual }
        )
        puts format("BENCHMARK_SECONDS=%.9f", elapsed)
        return
      end

      time = model.compute_time_embedding(t)
      cached, = model.call(x, t, context, block_residual: residual, precomputed_time: time)
      raise "Cached result differs" unless MX.allclose(y, cached, atol: 1e-5)

      image_model = model_class.new(**SMALL, model_type: "i2v", in_dim: 9, clip_dim: 16)
      clip = MX::Random.normal([1, 3, 16])
      first = MX::Random.normal([2, 4, 4, 5])
      conditioned, = image_model.call(x, t, context, clip_fea: clip, first_frame: first)
      raise "Image conditioning failed" unless conditioned.shape == x.shape && conditioned.mean.item.finite?

      puts "Wan 2.1 text, image and cached forward passes succeeded"
    end
  end
end
