# frozen_string_literal: true

# Adapted from ml-explore/mlx-examples/video/wan2.1, © 2026 Apple Inc.
require "mlx"

module Wan
  MX = MLX::Core
  NN = MLX::NN

  # Split each head across time, height and width. Move each coordinate to
  # the sequence position of the fused RoPE kernel before rotating it.
  def self.rope_3d(x, grid, theta: 10_000.0)
    batch, length, heads, dim = x.shape
    spatial = 2 * (dim / 6)
    frame = dim - 2 * spatial
    parts = x.reshape(batch, *grid, heads, dim).split([frame, frame + spatial], axis: -1)
    rotated = parts.each_with_index.map do |part, axis|
      y = part.moveaxis(axis + 1, -2)
      width = y.shape.last
      z = MX::Fast.rope(
        y.reshape(-1, heads, grid[axis], width),
        dims: width, traditional: true, base: theta, scale: 1.0, offset: 0
      )
      z.reshape(y.shape).moveaxis(-2, axis + 1)
    end
    MX.concatenate(rotated, axis: -1).reshape(batch, length, heads, dim)
  end

  class Attention < NN::Module
    def initialize(dim, heads, eps)
      super()
      @heads = heads
      @head_dim = dim / heads
      self.norm_q = NN::RMSNorm.new(dim, eps: eps)
      self.norm_k = NN::RMSNorm.new(dim, eps: eps)
      self.o = NN::Linear.new(dim, dim)
    end

    private

    def split_heads(x, grid = nil)
      y = x.reshape(*x.shape.first(2), @heads, @head_dim)
      y = Wan.rope_3d(y, grid) if grid
      y.transpose(0, 2, 1, 3)
    end

    def attend(q, k, v)
      MX::Fast.scaled_dot_product_attention(q, k, v, scale: @head_dim**-0.5)
    end

    def project(x)
      o.call(x.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1))
    end
  end

  class SelfAttention < Attention
    def initialize(dim, heads, eps)
      super
      self.qkv = NN::Linear.new(dim, 3 * dim)
    end

    def call(x, grid)
      q, k, v = qkv.call(x).split(3, axis: -1)
      q = split_heads(norm_q.call(q), grid)
      k = split_heads(norm_k.call(k), grid)
      project(attend(q, k, split_heads(v)))
    end
  end

  class CrossAttention < Attention
    def initialize(dim, heads, eps, image:)
      super(dim, heads, eps)
      self.q = NN::Linear.new(dim, dim)
      self.kv = NN::Linear.new(dim, 2 * dim)
      return unless image

      self.k_img = NN::Linear.new(dim, dim)
      self.v_img = NN::Linear.new(dim, dim)
      self.norm_k_img = NN::RMSNorm.new(dim, eps: eps)
    end

    def call(x, text, image)
      query = split_heads(norm_q.call(q.call(x)))
      k, v = kv.call(text).split(2, axis: -1)
      y = attend(query, split_heads(norm_k.call(k)), split_heads(v))
      if image
        k = split_heads(norm_k_img.call(k_img.call(image)))
        y = y + attend(query, k, split_heads(v_img.call(image)))
      end
      project(y)
    end
  end

  class AttentionBlock < NN::Module
    def initialize(dim, ffn_dim, heads, eps, image:, cross_attn_norm:)
      super()
      @eps = eps
      self.norm3 = cross_attn_norm ? NN::LayerNorm.new(dim, eps: eps) : NN::Identity.new
      self.self_attn = SelfAttention.new(dim, heads, eps)
      self.cross_attn = CrossAttention.new(dim, heads, eps, image: image)
      self.ffn = NN::Sequential.new(
        NN::Linear.new(dim, ffn_dim), NN::GELU.new("tanh"), NN::Linear.new(ffn_dim, dim)
      )
      self.modulation = MX.zeros([1, 6, dim])
    end

    def call(x, time:, grid:, text:, image:)
      e = (modulation + time)[0]
      y = MX::Fast.layer_norm(x, weight: e[1], bias: e[0], eps: @eps)
      x = x + self_attn.call(y, grid) * e[2]
      x = x + cross_attn.call(norm3.call(x), text, image)
      y = MX::Fast.layer_norm(x, weight: e[4], bias: e[3], eps: @eps)
      x + ffn.call(y) * e[5]
    end
  end

  class Head < NN::Module
    def initialize(dim, out_dim, patch, eps)
      super()
      @eps = eps
      self.linear = NN::Linear.new(dim, patch.reduce(:*) * out_dim)
      self.modulation = MX.zeros([1, 2, dim])
    end

    def call(x, time)
      e = (modulation + time)[0]
      linear.call(MX::Fast.layer_norm(x, weight: e[1], bias: e[0], eps: @eps))
    end
  end
end
