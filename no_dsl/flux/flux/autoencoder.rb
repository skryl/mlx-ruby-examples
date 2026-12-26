# frozen_string_literal: true

require "mlx"

module FluxExample
  class AutoEncoderParams
    attr_reader :resolution,
                :in_channels,
                :ch,
                :out_ch,
                :ch_mult,
                :num_res_blocks,
                :z_channels,
                :scale_factor,
                :shift_factor

    def initialize(
      resolution: 256,
      in_channels: 3,
      ch: 128,
      out_ch: 3,
      ch_mult: [1, 2, 4, 4],
      num_res_blocks: 2,
      z_channels: 16,
      scale_factor: 0.3611,
      shift_factor: 0.1159
    )
      @resolution = resolution
      @in_channels = in_channels
      @ch = ch
      @out_ch = out_ch
      @ch_mult = ch_mult
      @num_res_blocks = num_res_blocks
      @z_channels = z_channels
      @scale_factor = scale_factor
      @shift_factor = shift_factor
    end
  end
end

require_relative "autoencoder_layers"
