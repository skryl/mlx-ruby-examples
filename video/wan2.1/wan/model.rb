# frozen_string_literal: true

# Adapted from ml-explore/mlx-examples/video/wan2.1, © 2026 Apple Inc.
require_relative "layers"

module Wan
  class WanModel < NN::Module
    attr_reader :patch_size, :dim, :text_len

    def initialize(model_type: "t2v", patch_size: [1, 2, 2], text_len: 512,
                   in_dim: 16, dim: 2048, ffn_dim: 8192, freq_dim: 256,
                   text_dim: 4096, out_dim: 16, num_heads: 16, num_layers: 32,
                   cross_attn_norm: true, eps: 1e-6, clip_dim: 1280)
      super()
      raise ArgumentError, "Unknown model_type #{model_type}" unless %w[t2v i2v].include?(model_type)
      unless num_heads.positive? && (dim % num_heads).zero? && (dim / num_heads).even? && dim / num_heads >= 6
        raise ArgumentError, "Each attention head must have an even dimension of at least 6"
      end
      raise ArgumentError, "freq_dim must be positive and even" unless freq_dim.positive? && freq_dim.even?
      unless patch_size.length == 3 && patch_size.all? { |n| n.is_a?(Integer) && n.positive? }
        raise ArgumentError, "patch_size must contain three positive integers"
      end

      @patch_size = patch_size
      @dim = dim
      @freq_dim = freq_dim
      @text_len = text_len
      @image = model_type == "i2v"
      self.patch_embedding = NN::Conv3d.new(in_dim, dim, patch_size, stride: patch_size)
      self.text_embedding = NN::Sequential.new(
        NN::Linear.new(text_dim, dim), NN::GELU.new("tanh"), NN::Linear.new(dim, dim)
      )
      self.time_embedding = NN::Sequential.new(
        NN::Linear.new(freq_dim, dim), NN::SiLU.new, NN::Linear.new(dim, dim)
      )
      self.time_projection = NN::Sequential.new(NN::SiLU.new, NN::Linear.new(dim, 6 * dim))

      if @image
        self.img_emb_norm1 = NN::LayerNorm.new(clip_dim)
        self.img_emb_linear1 = NN::Linear.new(clip_dim, clip_dim)
        self.img_emb_linear2 = NN::Linear.new(clip_dim, dim)
        self.img_emb_norm2 = NN::LayerNorm.new(dim)
      end

      self.blocks = Array.new(num_layers) do
        AttentionBlock.new(dim, ffn_dim, num_heads, eps, image: @image, cross_attn_norm: cross_attn_norm)
      end
      self.head = Head.new(dim, out_dim, patch_size, eps)
    end

    def compute_time_embedding(t)
      half = @freq_dim / 2
      frequencies = (-Math.log(10_000.0) * MX.arange(half, dtype: MX.float32) / half).exp
      phase = t.astype(MX.float32).reshape(-1, 1) * frequencies
      time = time_embedding.call(MX.concatenate([phase.cos, phase.sin], axis: -1).astype(t.dtype))
      [time, time_projection.call(time)]
    end

    # x is a channels-last latent clip [frames, height, width, channels].
    # Keeping the residual separate allows TeaCache to skip the block stack.
    def call(x, t, context, block_residual: nil, precomputed_time: nil, clip_fea: nil, first_frame: nil)
      unless x.ndim == 4 && patch_size.each_with_index.all? { |size, i| (x.shape[i] % size).zero? }
        raise ArgumentError, "Latent dimensions must be divisible by patch_size"
      end
      if @image
        raise ArgumentError, "Image conditioning requires CLIP features and a first frame" unless clip_fea && first_frame
      elsif clip_fea || first_frame
        raise ArgumentError, "Use the i2v model for image conditioning"
      end

      x = MX.concatenate([x, first_frame], axis: -1) if first_frame
      x = patch_embedding.call(MX.expand_dims(x, axis: 0))
      grid = x.shape[1, 3]
      x = x.reshape(1, -1, dim)
      time, projected = precomputed_time || compute_time_embedding(t)
      if block_residual
        raise ArgumentError, "Incompatible cached residual" unless block_residual.shape == x.shape

        x = x + block_residual
      else
        text = text_embedding.call(MX.expand_dims(context, axis: 0))
        image = embed_image(clip_fea) if clip_fea
        input = x
        x = run_blocks(x, time: projected.reshape(1, 6, dim), grid: grid, text: text, image: image)
        block_residual = x - input
      end

      # Interleave each patch dimension with its position on the 3D grid.
      x = head.call(x, time).reshape(*grid, *patch_size, -1).transpose(0, 3, 1, 4, 2, 5, 6)
      size = grid.zip(patch_size).map { |a, b| a * b }
      [x.reshape(*size, -1), block_residual]
    end

    def self.sanitize(weights)
      converted = {}
      image_keys = { "0" => "norm1", "1" => "linear1", "3" => "linear2", "4" => "norm2" }
      weights.each do |key, value|
        next if key.include?("weight_scale")

        key = key.delete_prefix("model.")
        key = key.gsub(/(ffn|text_embedding|time_embedding|time_projection)\.(\d+)\./, '\1.layers.\2.')
        key = key.sub("head.head.", "head.linear.")
        key = key.sub(/img_emb\.proj\.(\d+)\./) { "img_emb_#{image_keys.fetch(Regexp.last_match(1))}." }
        if key == "patch_embedding.weight" && value.ndim == 5
          value = value.transpose(0, 2, 3, 4, 1)
        elsif key.end_with?(".modulation")
          # Fold 1 + scale into the norm weights used by the fused kernel.
          shift = value.shape[1] == 6 ? [0, 1, 0, 0, 1, 0] : [0, 1]
          value = value + MX.array(shift, dtype: value.dtype).reshape(1, -1, 1)
        end
        converted[key] = value
      end

      converted.keys.each do |key|
        match = /\A(blocks\.\d+\.(self_attn|cross_attn))\.k\.(weight|bias)\z/.match(key)
        next unless match

        prefix, layer, suffix = match.captures
        projection = layer == "self_attn" ? "qkv" : "kv"
        names = projection.chars.map { |part| "#{prefix}.#{part}.#{suffix}" }
        values = names.map { |name| converted.fetch(name) }
        converted["#{prefix}.#{projection}.#{suffix}"] = MX.concatenate(values, axis: 0)
        names.each { |name| converted.delete(name) }
      end
      converted
    end

    private

    def embed_image(x)
      x = NN.gelu(img_emb_linear1.call(img_emb_norm1.call(x)))
      img_emb_norm2.call(img_emb_linear2.call(x))
    end

    def run_blocks(x, **conditioning)
      blocks.reduce(x) { |hidden, block| block.call(hidden, **conditioning) }
    end
  end
end
