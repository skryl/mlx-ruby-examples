# frozen_string_literal: true

# Adapted from ml-explore/mlx-examples/video/wan2.1, © 2026 Apple Inc.
require_relative "vae_layers"

module Wan
  # Both halves of the VAE use the same residual stages, with opposite
  # sampling directions and a spatial attention bottleneck between them.
  class VideoCodec < NN::Module
    def initialize(decode:, dim:, z_dim:, dim_mult:, num_res_blocks:, temporal_downsample:)
      super()
      @decode = decode
      widths = dim_mult.map { |multiple| dim * multiple }
      middle = widths.last
      temporal = temporal_downsample
      if decode
        widths.reverse!
        temporal = temporal.reverse
      end
      input = decode ? middle : dim
      self.conv1 = CausalConv3d.new(decode ? z_dim : 3, input, 3, padding: 1)
      self.middle_res1 = VAEResidualBlock.new(middle, middle)
      self.middle_attn = VAEAttention.new(middle)
      self.middle_res2 = VAEResidualBlock.new(middle, middle)

      stages = widths.each_with_index.map do |output, index|
        stage = Array.new(num_res_blocks + (decode ? 1 : 0)) do
          layer = VAEResidualBlock.new(input, output)
          input = output
          layer
        end
        if index < widths.length - 1
          stage << Resample.new(output, up: decode, temporal: temporal.fetch(index))
          input /= 2 if decode
        end
        stage
      end
      self[decode ? :upsamples : :downsamples] = stages
      self.head_norm = NN::RMSNorm.new(input, eps: 1e-12)
      self.head_conv = CausalConv3d.new(input, decode ? 3 : 2 * z_dim, 3, padding: 1)
    end

    def call(x, cache)
      x = conv1.call(x, cache)
      x = bottleneck(x, cache) if @decode
      stages = @decode ? upsamples : downsamples
      stages.each { |stage| stage.each { |layer| x = layer.call(x, cache) } }
      x = bottleneck(x, cache) unless @decode
      head_conv.call(NN.silu(head_norm.call(x)), cache)
    end

    private

    def bottleneck(x, cache)
      x = middle_res1.call(x, cache)
      middle_res2.call(middle_attn.call(x), cache)
    end
  end

  class WanVAE < NN::Module
    MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921].freeze
    STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
           3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916].freeze

    attr_reader :z_dim, :stride

    def initialize(dim: 96, z_dim: 16, dim_mult: [1, 2, 4, 4], num_res_blocks: 2,
                   temporal_downsample: [false, true, true])
      super()
      raise ArgumentError, "Invalid latent width" unless z_dim.between?(1, MEAN.length)
      raise ArgumentError, "Invalid resampling stages" unless dim_mult.length == temporal_downsample.length + 1

      options = { dim: dim, z_dim: z_dim, dim_mult: dim_mult, num_res_blocks: num_res_blocks,
                  temporal_downsample: temporal_downsample }
      @z_dim = z_dim
      @stride = [2**temporal_downsample.count(true), 2**temporal_downsample.length]
      @mean = MX.array(MEAN.first(z_dim))
      @std = MX.array(STD.first(z_dim))
      self.encoder = VideoCodec.new(decode: false, **options)
      self.conv1 = CausalConv3d.new(2 * z_dim, 2 * z_dim, 1)
      self.decoder = VideoCodec.new(decode: true, **options)
      self.conv2 = CausalConv3d.new(z_dim, z_dim, 1)
    end

    def encode(video)
      frames, height, width, channels = video.shape
      unless channels == 3 && frames.positive? && ((frames - 1) % stride.first).zero? &&
             (height % stride.last).zero? && (width % stride.last).zero?
        raise ArgumentError, "Video shape must match the temporal and spatial compression factors"
      end

      x = process_chunks(MX.expand_dims(video, axis: 0), encoder, stride.first)
      mean, = conv1.call(x).split(2, axis: -1)
      (mean[0] - @mean) / @std
    end

    def decode(latents)
      x = conv2.call(MX.expand_dims(latents * @std + @mean, axis: 0))
      MX.clip(process_chunks(x, decoder, 1)[0], -1.0, 1.0)
    end

    # Convert the flat PyTorch stages, channels-first convolutions and RMS
    # scales to the nested MLX module structure.
    def self.sanitize(weights, num_res_blocks: 2)
      rename = {
        "middle.0" => "middle_res1", "middle.1" => "middle_attn", "middle.2" => "middle_res2",
        "head.0" => "head_norm", "head.2" => "head_conv", "residual.0" => "norm1", "residual.2" => "conv1",
        "residual.3" => "norm2", "residual.6" => "conv2", "resample.1" => "conv"
      }
      weights.each_with_object({}) do |(key, value), result|
        if key.end_with?(".weight")
          value = value.transpose(0, 2, 3, 4, 1) if value.ndim == 5
          value = value.transpose(0, 2, 3, 1) if value.ndim == 4
        end
        name = key.sub(/\.(upsamples|downsamples)\.(\d+)\./) do
          direction, index = Regexp.last_match.captures
          size = num_res_blocks + (direction == "upsamples" ? 2 : 1)
          stage, layer = index.to_i.divmod(size)
          ".#{direction}.#{stage}.#{layer}."
        end
        name = name.gsub(/\.(?:middle|head|residual|resample)\.\d+(?=\.)/) do |part|
          ".#{rename.fetch(part[1..])}"
        end.sub(/\.gamma\z/, ".weight")
        if name.match?(/\.(?:to_qkv|proj)\.weight\z/) && value.shape[1, 2] == [1, 1]
          value = value.reshape(value.shape.first, value.shape.last)
        elsif name.include?("norm") && name.end_with?(".weight")
          value = value.reshape(-1)
        end
        result[name] = value
      end
    end

    private

    def process_chunks(x, network, chunk_size)
      cache = {}
      outputs = []
      position = 0
      while position < x.shape[1]
        finish = position + (position.zero? ? 1 : chunk_size)
        frame = network.call(x[0.., position...finish], cache)
        MX.eval(frame, *cache.values)
        outputs << frame
        position = finish
      end
      MX.concatenate(outputs, axis: 1)
    end
  end
end
