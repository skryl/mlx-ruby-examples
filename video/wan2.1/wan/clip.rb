# frozen_string_literal: true

# Adapted from ml-explore/mlx-examples/video/wan2.1, © 2026 Apple Inc.
require_relative "core"

module Wan
  class CLIPAttentionBlock < NN::Module
    def initialize(dim, heads, mlp_ratio)
      super()
      self.norm1 = NN::LayerNorm.new(dim)
      self.self_attn = NN::MultiHeadAttention.new(dim, heads, bias: true)
      self.norm2 = NN::LayerNorm.new(dim)
      width = (dim * mlp_ratio).to_i
      self.mlp = NN::Sequential.new(NN::Linear.new(dim, width), NN::GELU.new, NN::Linear.new(width, dim))
    end

    def call(x)
      y = norm1.call(x)
      x = x + self_attn.call(y, y, y)
      x + mlp.call(norm2.call(x))
    end
  end

  class CLIPVisionEncoder < NN::Module
    attr_reader :image_size

    def initialize(image_size: 224, patch_size: 14, dim: 1280, num_heads: 16, num_layers: 32, mlp_ratio: 4)
      super()
      @image_size = image_size
      @dim = dim
      patches = (image_size / patch_size)**2
      self.patch_embedding = NN::Conv2d.new(3, dim, patch_size, stride: patch_size, bias: false)
      self.cls_embedding = MX.zeros([1, 1, dim])
      self.position_embedding = MX.zeros([1, patches + 1, dim])
      self.pre_norm = NN::LayerNorm.new(dim)
      self.blocks = Array.new(num_layers) { CLIPAttentionBlock.new(dim, num_heads, mlp_ratio) }
    end

    def call(image)
      batch = image.shape[0]
      patches = patch_embedding.call(image).reshape(batch, -1, @dim)
      cls = MX.broadcast_to(cls_embedding, [batch, 1, @dim])
      x = pre_norm.call(MX.concatenate([cls, patches], axis: 1) + position_embedding)
      # Wan conditions on the penultimate layer, including the CLS token.
      blocks[0...-1].reduce(x) { |hidden, block| block.call(hidden) }
    end

    def self.sanitize(weights)
      result = {}
      weights.each do |key, value|
        next unless key.start_with?("visual.")

        case key.delete_prefix("visual.")
        when "conv1.weight", "patch_embedding.weight"
          result["patch_embedding.weight"] = value.transpose(0, 2, 3, 1)
        when "class_embedding", "cls_embedding"
          result["cls_embedding"] = value.reshape(1, 1, -1)
        when "positional_embedding", "pos_embedding"
          result["position_embedding"] = value.reshape(1, -1, value.shape.last)
        when /\A(?:ln_pre|pre_norm)\.(.+)\z/
          result["pre_norm.#{Regexp.last_match(1)}"] = value
        when /\Atransformer\.(?:resblocks\.)?(\d+)\.(.*)\z/
          block = "blocks.#{Regexp.last_match(1)}"
          name = Regexp.last_match(2)
          if name =~ /\Aattn\.(?:in_proj_|to_qkv\.)(weight|bias)\z/
            suffix = Regexp.last_match(1)
            %w[query key value].zip(value.split(3, axis: 0)).each do |part, tensor|
              result["#{block}.self_attn.#{part}_proj.#{suffix}"] = tensor
            end
          else
            name = name.sub(/\Aattn\.(?:out_proj|proj)\./, "self_attn.out_proj.")
                       .sub(/\Aln_(\d)\./, 'norm\1.')
                       .sub(/\Amlp\.(?:c_fc|0)\./, "mlp.layers.0.")
                       .sub(/\Amlp\.(?:c_proj|2)\./, "mlp.layers.2.")
            result["#{block}.#{name}"] = value
          end
        end
      end
      result
    end
  end
end
