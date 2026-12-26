# frozen_string_literal: true

require "mlx"

module ExampleDevice
  def self.add_options(parser, options)
    parser.on("--cpu", "Use the CPU") { options.merge!(cpu: true, gpu: false) }
    parser.on("--gpu", "Use a Metal or CUDA GPU") { options.merge!(cpu: false, gpu: true) }
  end

  def self.apply!(options)
    # Preserve MLX_DEFAULT_DEVICE (including the Ruby CPU default) unless a
    # device is explicitly requested on the command line.
    return MLX::Core.default_device unless options[:cpu] || options[:gpu]

    device = options[:gpu] ? MLX::Core.gpu : MLX::Core.cpu
    unless MLX::Core.is_available(device)
      raise ArgumentError, "#{device.type.upcase} unavailable in this MLX installation"
    end

    MLX::Core.set_default_device(device)
    device
  end
end
