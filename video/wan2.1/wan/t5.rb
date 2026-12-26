# frozen_string_literal: true

# Adapted from ml-explore/mlx-examples/video/wan2.1, © 2026 Apple Inc.
require_relative "core"

module Wan
  # UMT5 assigns separate position buckets to each direction. Near positions
  # have one bucket per token and distant positions use logarithmic spacing.
  class T5RelativeEmbedding < NN::Module
    def initialize(num_buckets, heads, max_dist: 128)
      super()
      @buckets = num_buckets / 2
      @exact = @buckets / 2
      @scale = (@buckets - @exact) / Math.log(max_dist.to_f / @exact)
      self.embedding = NN::Embedding.new(num_buckets, heads)
    end

    def call(length)
      positions = MX.arange(length)
      relative = positions.reshape(1, -1) - positions.reshape(-1, 1)
      offset = (relative > 0).astype(MX.int32) * @buckets
      distance = relative.abs
      log_distance = (MX.maximum(distance, 1).astype(MX.float32) / @exact).log
      far = @exact + (log_distance * @scale).astype(MX.int32)
      bucket = offset + MX.where(distance < @exact, distance, MX.minimum(far, @buckets - 1))
      MX.expand_dims(embedding.call(bucket).transpose(2, 0, 1), axis: 0)
    end
  end

  class T5Attention < NN::Module
    def initialize(dim, dim_attn, heads)
      super()
      raise ArgumentError, "Invalid attention width" unless (dim_attn % heads).zero?

      @heads = heads
      self.q = NN::Linear.new(dim, dim_attn, bias: false)
      self.k = NN::Linear.new(dim, dim_attn, bias: false)
      self.v = NN::Linear.new(dim, dim_attn, bias: false)
      self.o = NN::Linear.new(dim_attn, dim, bias: false)
    end

    def call(x, bias, mask)
      batch, length, = x.shape
      projections = [q, k, v].map do |projection|
        projection.call(x).reshape(batch, length, @heads, -1).transpose(0, 2, 1, 3)
      end
      if mask
        mask = mask.reshape(batch, 1, -1, length)
        bias = MX.where(MX.equal(mask, 0), -1e9, bias)
      end
      # UMT5 uses unscaled dot products.
      y = MX::Fast.scaled_dot_product_attention(*projections, scale: 1.0, mask: bias)
      o.call(y.transpose(0, 2, 1, 3).reshape(batch, length, -1))
    end
  end

  class T5FeedForward < NN::Module
    def initialize(dim, dim_ffn)
      super()
      self.gate = NN::Linear.new(dim, dim_ffn, bias: false)
      self.fc1 = NN::Linear.new(dim, dim_ffn, bias: false)
      self.fc2 = NN::Linear.new(dim_ffn, dim, bias: false)
    end

    def call(x)
      fc2.call(fc1.call(x) * NN.gelu_approx(gate.call(x)))
    end
  end

  class T5Block < NN::Module
    def initialize(dim, dim_attn, dim_ffn, heads, num_buckets, shared_pos)
      super()
      self.norm1 = NN::RMSNorm.new(dim, eps: 1e-6)
      self.attn = T5Attention.new(dim, dim_attn, heads)
      self.norm2 = NN::RMSNorm.new(dim, eps: 1e-6)
      self.ffn = T5FeedForward.new(dim, dim_ffn)
      self.pos_embedding = T5RelativeEmbedding.new(num_buckets, heads) unless shared_pos
    end

    def call(x, mask, bias)
      bias ||= pos_embedding.call(x.shape[1])
      x = x + attn.call(norm1.call(x), bias, mask)
      x + ffn.call(norm2.call(x))
    end
  end

  class T5Encoder < NN::Module
    # Defaults for the UMT5-XXL encoder in Wan 2.1.
    def initialize(vocab_size: 256_384, dim: 4096, dim_attn: 4096, dim_ffn: 10_240,
                   num_heads: 64, num_layers: 24, num_buckets: 32, shared_pos: false)
      super()
      self.token_embedding = NN::Embedding.new(vocab_size, dim)
      self.pos_embedding = T5RelativeEmbedding.new(num_buckets, num_heads) if shared_pos
      self.blocks = Array.new(num_layers) do
        T5Block.new(dim, dim_attn, dim_ffn, num_heads, num_buckets, shared_pos)
      end
      self.norm = NN::RMSNorm.new(dim, eps: 1e-6)
    end

    def call(ids, mask: nil)
      x = token_embedding.call(ids)
      bias = self[:pos_embedding]&.call(ids.shape[1])
      norm.call(blocks.reduce(x) { |hidden, block| block.call(hidden, mask, bias) })
    end

    def self.sanitize(weights)
      weights.each_with_object({}) do |(key, value), result|
        next if key.include?("ffn.gate.1") || key.include?("dropout")

        result[key.delete_prefix("model.").sub("ffn.gate.0.", "ffn.gate.")] = value
      end
    end
  end
end
