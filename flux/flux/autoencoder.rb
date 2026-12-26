# frozen_string_literal: true

require "mlx"
require "mlx/dsl"

module FluxExample
  class AutoEncoderParams
    include MLX::DSL::ConfigSchema

    field :resolution, Integer, default: 256
    field :in_channels, Integer, default: 3
    field :ch, Integer, default: 128
    field :out_ch, Integer, default: 3
    field :ch_mult, Array, default: [1, 2, 4, 4]
    field :num_res_blocks, Integer, default: 2
    field :z_channels, Integer, default: 16
    field :scale_factor, [Integer, Float], default: 0.3611
    field :shift_factor, [Integer, Float], default: 0.1159
  end
end

require_relative "autoencoder_layers"
