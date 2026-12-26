# frozen_string_literal: true

require "mlx"

module EncodecExample
  # The MLX layer carries the same Wx, Wh and bias tensors as the upstream
  # custom Metal kernel. Only its sequence of hidden states feeds the codec.
  class LSTM < MLX::NN::LSTM
    attr_reader :hidden_size

    def call(...)
      super.first
    end
  end

  class EncodecConv1d < MLX::NN::Module
    def initialize(config, in_channels, out_channels, kernel_size, stride: 1, dilation: 1)
      super()
      @stride = stride
      @pad_mode = config.pad_mode
      total = (kernel_size - 1) * dilation + 1 - stride
      @right = config.use_causal_conv ? 0 : total / 2
      @left = total - @right
      self.conv = MLX::NN::Conv1d.new(in_channels, out_channels, kernel_size, stride: stride, dilation: dilation)
      self.norm = MLX::NN::GroupNorm.new(1, out_channels, pytorch_compatible: true) if config.norm_type == "time_group_norm"
    end

    def call(input)
      right = @right + (-input.shape[1]) % @stride
      output = conv.call(pad(input, @left, right))
      respond_to?(:norm) ? norm.call(output) : output
    end

    private

    def pad(input, left, right)
      return input if left.zero? && right.zero?
      return MLX::Core.pad(input, [[0, 0], [left, right], [0, 0]]) unless @pad_mode == "reflect"

      # Tiny audio clips may be shorter than one reflection. Extend them
      # before reflection and then remove the extension, as in Transformers.
      extra = [[left, right].max + 1 - input.shape[1], 0].max
      input = MLX::Core.pad(input, [[0, 0], [0, extra], [0, 0]]) if extra.positive?
      parts = []
      if left.positive?
        idx = MLX::Core.arange(left, 0, -1, MLX::Core.int32)
        parts << MLX::Core.take(input, idx, 1)
      end
      parts << input
      if right.positive?
        finish = input.shape[1] - 1
        idx = MLX::Core.arange(finish - 1, finish - right - 1, -1, MLX::Core.int32)
        parts << MLX::Core.take(input, idx, 1)
      end
      output = MLX::Core.concatenate(parts, 1)
      extra.positive? ? Ops.slice_time_3d(output, 0, output.shape[1] - extra) : output
    end
  end

  class EncodecConvTranspose1d < MLX::NN::Module
    def initialize(config, in_channels, out_channels, kernel_size, stride: 1)
      super()
      total = kernel_size - stride
      @right = config.use_causal_conv ? (total * config.trim_right_ratio).ceil : total / 2
      @left = total - @right
      self.conv = MLX::NN::ConvTranspose1d.new(in_channels, out_channels, kernel_size, stride: stride)
      self.norm = MLX::NN::GroupNorm.new(1, out_channels, pytorch_compatible: true) if config.norm_type == "time_group_norm"
    end

    def call(input)
      output = conv.call(input)
      output = norm.call(output) if respond_to?(:norm)
      Ops.slice_time_3d(output, @left, output.shape[1] - @left - @right)
    end
  end
end
