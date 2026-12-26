# frozen_string_literal: true

# Adapted from ml-explore/mlx-examples/flux/flux/autoencoder.py, © 2024 Apple Inc.
require "mlx"

module FluxExample
  # MLX uses NHWC features. A 1x1 projection is a linear layer
  # over the last dimension, including the residual shortcuts.
  module AutoencoderLayers
    NN = MLX::NN
    MX = MLX::Core

    def self.norm(channels)
      NN::GroupNorm.new(32, channels, eps: 1e-6, pytorch_compatible: true)
    end

    class Attention < NN::Module
      def initialize(channels)
        super()
        self.norm = AutoencoderLayers.norm(channels)
        self.q = NN::Linear.new(channels, channels)
        self.k = NN::Linear.new(channels, channels)
        self.v = NN::Linear.new(channels, channels)
        self.proj_out = NN::Linear.new(channels, channels)
      end

      def call(x)
        b, _, _, channels = x.shape
        h = norm.call(x.reshape(b, 1, -1, channels))
        h = MX::Fast.scaled_dot_product_attention(q.call(h), k.call(h), v.call(h), scale: channels**-0.5)
        x + proj_out.call(h).reshape(x.shape)
      end
    end

    class Residual < NN::Module
      def initialize(input, output)
        super()
        self.norm1 = AutoencoderLayers.norm(input)
        self.conv1 = NN::Conv2d.new(input, output, 3, padding: 1)
        self.norm2 = AutoencoderLayers.norm(output)
        self.conv2 = NN::Conv2d.new(output, output, 3, padding: 1)
        self.nin_shortcut = NN::Linear.new(input, output) if input != output
      end

      def call(x)
        h = conv1.call(NN.silu(norm1.call(x)))
        h = conv2.call(NN.silu(norm2.call(h)))
        x = nin_shortcut.call(x) if key?("nin_shortcut")
        x + h
      end
    end

    class Resample < NN::Module
      def initialize(channels, down:)
        super()
        @down = down
        self.conv = NN::Conv2d.new(channels, channels, 3, stride: down ? 2 : 1, padding: down ? 0 : 1)
      end

      def call(x)
        if @down
          conv.call(MX.pad(x, [[0, 0], [0, 1], [0, 1], [0, 0]]))
        else
          conv.call(NN.upsample_nearest(x, [2, 2]))
        end
      end
    end

    class Middle < NN::Module
      def initialize(channels)
        super()
        self.block_1 = Residual.new(channels, channels)
        self.attn_1 = Attention.new(channels)
        self.block_2 = Residual.new(channels, channels)
      end

      def call(x)
        block_2.call(attn_1.call(block_1.call(x)))
      end
    end

    class Level < NN::Module
      def initialize(input, output, count, resample: nil)
        super()
        self.block = Array.new(count) { |i| Residual.new(i.zero? ? input : output, output) }
        self.downsample = Resample.new(output, down: true) if resample == :down
        self.upsample = Resample.new(output, down: false) if resample == :up
      end

      def call(x)
        block.each { |layer| x = layer.call(x) }
        x = downsample.call(x) if key?("downsample")
        x = upsample.call(x) if key?("upsample")
        x
      end
    end

    class Encoder < NN::Module
      def initialize(params)
        super()
        widths = params.ch_mult.map { |multiplier| params.ch * multiplier }
        self.conv_in = NN::Conv2d.new(params.in_channels, params.ch, 3, padding: 1)
        self.down = widths.each_with_index.map do |output, i|
          input = i.zero? ? params.ch : widths[i - 1]
          resample = :down if i < widths.length - 1
          Level.new(input, output, params.num_res_blocks, resample: resample)
        end
        self.mid = Middle.new(widths.last)
        self.norm_out = AutoencoderLayers.norm(widths.last)
        self.conv_out = NN::Conv2d.new(widths.last, 2 * params.z_channels, 3, padding: 1)
      end

      def call(x)
        x = conv_in.call(x)
        down.each { |level| x = level.call(x) }
        conv_out.call(NN.silu(norm_out.call(mid.call(x))))
      end
    end

    class Decoder < NN::Module
      def initialize(params)
        super()
        widths = params.ch_mult.map { |multiplier| params.ch * multiplier }
        self.conv_in = NN::Conv2d.new(params.z_channels, widths.last, 3, padding: 1)
        self.mid = Middle.new(widths.last)
        # Store levels in checkpoint order. Decoding traverses them backwards.
        self.up = widths.each_with_index.map do |output, i|
          input = widths.fetch(i + 1, widths.last)
          resample = :up unless i.zero?
          Level.new(input, output, params.num_res_blocks + 1, resample: resample)
        end
        self.norm_out = AutoencoderLayers.norm(widths.first)
        self.conv_out = NN::Conv2d.new(widths.first, params.out_ch, 3, padding: 1)
      end

      def call(x)
        x = mid.call(conv_in.call(x))
        up.reverse_each { |level| x = level.call(x) }
        conv_out.call(NN.silu(norm_out.call(x)))
      end
    end
  end

  class AutoEncoder < MLX::NN::Module
    attr_reader :scale_factor, :shift_factor

    def initialize(params)
      super()
      self.encoder = AutoencoderLayers::Encoder.new(params)
      self.decoder = AutoencoderLayers::Decoder.new(params)
      @scale_factor = params.scale_factor
      @shift_factor = params.shift_factor
    end

    def sanitize(weights)
      weights.transform_values do |weight|
        next weight unless weight.ndim == 4

        weight = weight.transpose(0, 2, 3, 1)
        weight.shape[1, 2] == [1, 1] ? weight.reshape(weight.shape.first, -1) : weight
      end
    end

    def encode(x, sample: training, key: nil)
      mean, logvar = MLX::Core.split(encoder.call(x), 2, axis: -1)
      if sample
        noise = MLX::Core::Random.normal(shape: mean.shape, dtype: mean.dtype, key: key)
        mean = mean + MLX::Core.exp(logvar * 0.5) * noise
      end
      (mean - shift_factor) * scale_factor
    end

    def decode(z)
      decoder.call(z / scale_factor + shift_factor)
    end

    def call(x)
      decode(encode(x))
    end
  end
end
