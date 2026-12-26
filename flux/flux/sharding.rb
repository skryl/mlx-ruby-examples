# frozen_string_literal: true

module FluxExample
  # Split complete attention heads and MLP channels across the group.
  module Sharding
    def shard(group = MLX::Core::Distributed.init)
      size = group.size
      return self if size == 1

      mlp_size = (hidden_size * params.mlp_ratio).to_i
      unless (params.num_heads % size).zero? && (mlp_size % size).zero?
        raise ArgumentError, "Attention heads and MLP width must divide evenly across the group"
      end

      # Use sharded-to-all layers for the reductions so each output bias is
      # added exactly once. Keep the Q, K, V and MLP segments independent.
      double_blocks.each do |block|
        block.num_heads /= size
        [block.img_attn, block.txt_attn].each do |attention|
          attention.num_heads /= size
          attention.qkv = MLX::NN.shard_linear(attention.qkv, "all-to-sharded", segments: 3, group: group)
          attention.proj = MLX::NN.shard_linear(attention.proj, "sharded-to-all", group: group)
        end
        [block.img_mlp, block.txt_mlp].each do |mlp|
          mlp.layers[0] = MLX::NN.shard_linear(mlp.layers[0], "all-to-sharded", group: group)
          mlp.layers[2] = MLX::NN.shard_linear(mlp.layers[2], "sharded-to-all", group: group)
        end
      end
      single_blocks.each do |block|
        block.num_heads /= size
        block.hidden_size /= size
        splits = [hidden_size, 2 * hidden_size, 3 * hidden_size]
        block.linear1 = MLX::NN.shard_linear(block.linear1, "all-to-sharded", segments: splits, group: group)
        block.linear2 = MLX::NN.shard_linear(block.linear2, "sharded-to-all", segments: [hidden_size], group: group)
      end
      self
    end
  end
end
