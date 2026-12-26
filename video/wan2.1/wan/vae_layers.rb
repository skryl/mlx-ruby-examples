# frozen_string_literal: true

# Adapted from ml-explore/mlx-examples/video/wan2.1, © 2026 Apple Inc.
require_relative "core"

module Wan
  # The temporal kernel sees only the present and past. A cache belongs to
  # one video, so the same VAE can encode or decode independent clips.
  class CausalConv3d < NN::Conv3d
    def initialize(input, output, kernel, padding: 0, stride: 1)
      time, height, width = padding.is_a?(Array) ? padding : [padding] * 3
      @past = 2 * time
      super(input, output, kernel, padding: [0, height, width], stride: stride)
    end

    def call(x, cache = nil)
      if @past.positive?
        previous = cache && cache[self]
        if previous
          x = MX.concatenate([previous, x], axis: 1)
        else
          x = MX.pad(x, [[0, 0], [@past, 0], [0, 0], [0, 0], [0, 0]])
        end
        cache[self] = x[0.., -@past..] if cache
      end
      super(x)
    end
  end

  class Resample < NN::Module
    def initialize(dim, up:, temporal:)
      super()
      @up = up
      @temporal = temporal
      if up
        self.upsample = NN::Upsample.new(scale_factor: [2.0, 2.0])
        self.conv = NN::Conv2d.new(dim, dim / 2, 3, padding: 1)
        self.time_conv = CausalConv3d.new(dim, dim * 2, [3, 1, 1], padding: [1, 0, 0]) if temporal
      else
        self.conv = NN::Conv2d.new(dim, dim, 3, stride: 2)
        self.time_conv = CausalConv3d.new(dim, dim, [3, 1, 1], stride: [2, 1, 1]) if temporal
      end
    end

    def call(x, cache)
      batch, frames, height, width, channels = x.shape
      if @up && @temporal
        if cache.key?(time_conv)
          x = time_conv.call(x, cache).reshape(batch, frames, height, width, 2, channels)
          frames *= 2
          x = x.transpose(0, 1, 4, 2, 3, 5).reshape(batch, frames, height, width, channels)
        else
          # The first latent represents one frame. Later latents expand in time.
          cache[time_conv] = MX.zeros([batch, 2, height, width, channels], x.dtype)
        end
      end

      x = x.reshape(batch * frames, height, width, channels)
      x = @up ? upsample.call(x) : MX.pad(x, [[0, 0], [0, 1], [0, 1], [0, 0]])
      x = conv.call(x)
      x = x.reshape(batch, frames, *x.shape.drop(1))
      if !@up && @temporal
        previous = cache[self]
        cache[self] = x[0.., -1..]
        x = time_conv.call(MX.concatenate([previous, x], axis: 1)) if previous
      end
      x
    end
  end

  class VAEResidualBlock < NN::Module
    def initialize(input, output)
      super()
      self.norm1 = NN::RMSNorm.new(input, eps: 1e-12)
      self.conv1 = CausalConv3d.new(input, output, 3, padding: 1)
      self.norm2 = NN::RMSNorm.new(output, eps: 1e-12)
      self.conv2 = CausalConv3d.new(output, output, 3, padding: 1)
      self.shortcut = CausalConv3d.new(input, output, 1) if input != output
    end

    def call(x, cache)
      residual = key?(:shortcut) ? shortcut.call(x) : x
      x = conv1.call(NN.silu(norm1.call(x)), cache)
      residual + conv2.call(NN.silu(norm2.call(x)), cache)
    end
  end

  class VAEAttention < NN::Module
    def initialize(dim)
      super()
      self.norm = NN::RMSNorm.new(dim, eps: 1e-12)
      self.to_qkv = NN::Linear.new(dim, dim * 3)
      self.proj = NN::Linear.new(dim, dim)
    end

    def call(x)
      batch, frames, height, width, channels = x.shape
      flat = x.reshape(batch * frames, 1, height * width, channels)
      q, k, v = to_qkv.call(norm.call(flat)).split(3, axis: -1)
      attended = MX::Fast.scaled_dot_product_attention(q, k, v, scale: channels**-0.5)
      proj.call(attended).reshape(x.shape) + x
    end
  end
end
