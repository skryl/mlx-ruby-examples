# frozen_string_literal: true

require "json"
require "open3"
require "pathname"

require "mlx"
require_relative "layers"

module EncodecExample
  SNAPSHOT_SCRIPT = Pathname.new(__dir__).join("python", "snapshot_download.py").to_s

  module Ops
    module_function

    def slice_time_3d(x, offset, length)
      MLX::Core.slice(x, [0, offset, 0], [x.shape[0], offset + length, x.shape[2]])
    end

    def slice_time_2d(x, offset, length)
      MLX::Core.slice(x, [0, offset], [x.shape[0], offset + length])
    end

    def as_array(x, dtype: MLX::Core.float32)
      return x if x.respond_to?(:shape)

      MLX::Core.array(x, dtype)
    end
  end

  class EncodecConfig
    attr_reader :use_causal_conv,
                :pad_mode,
                :norm_type,
                :trim_right_ratio,
                :num_lstm_layers,
                :residual_kernel_size,
                :compress,
                :use_conv_shortcut,
                :audio_channels,
                :num_filters,
                :kernel_size,
                :upsampling_ratios,
                :num_residual_layers,
                :dilation_growth_rate,
                :hidden_size,
                :last_kernel_size,
                :codebook_size,
                :codebook_dim,
                :sampling_rate,
                :target_bandwidths,
                :chunk_length_s,
                :overlap,
                :normalize

    def initialize(
      use_causal_conv: true,
      pad_mode: "reflect",
      norm_type: "weight_norm",
      trim_right_ratio: 1.0,
      num_lstm_layers: 2,
      residual_kernel_size: 3,
      compress: 2,
      use_conv_shortcut: true,
      audio_channels: 2,
      num_filters: 32,
      kernel_size: 7,
      upsampling_ratios: [8, 5, 4, 2],
      num_residual_layers: 1,
      dilation_growth_rate: 2,
      hidden_size: 128,
      last_kernel_size: 7,
      codebook_size: 1024,
      codebook_dim: 128,
      sampling_rate: 48_000,
      target_bandwidths: [1.5, 3.0, 6.0, 12.0],
      chunk_length_s: nil,
      overlap: nil,
      normalize: true
    )
      @use_causal_conv = use_causal_conv
      @pad_mode = pad_mode
      @norm_type = norm_type
      @trim_right_ratio = trim_right_ratio
      @num_lstm_layers = num_lstm_layers
      @residual_kernel_size = residual_kernel_size
      @compress = compress
      @use_conv_shortcut = use_conv_shortcut
      @audio_channels = audio_channels
      @num_filters = num_filters
      @kernel_size = kernel_size
      @upsampling_ratios = upsampling_ratios
      @num_residual_layers = num_residual_layers
      @dilation_growth_rate = dilation_growth_rate
      @hidden_size = hidden_size
      @last_kernel_size = last_kernel_size
      @codebook_size = codebook_size
      @codebook_dim = codebook_dim
      @sampling_rate = sampling_rate
      @target_bandwidths = target_bandwidths
      @chunk_length_s = chunk_length_s
      @overlap = overlap
      @normalize = normalize
    end

    def self.from_hash(raw)
      data = raw.transform_keys(&:to_s)
      new(
        use_causal_conv: data.fetch("use_causal_conv", true),
        pad_mode: data.fetch("pad_mode", "reflect"),
        norm_type: data.fetch("norm_type", "weight_norm"),
        trim_right_ratio: data.fetch("trim_right_ratio", 1.0),
        num_lstm_layers: data.fetch("num_lstm_layers", 2),
        residual_kernel_size: data.fetch("residual_kernel_size", 3),
        compress: data.fetch("compress", 2),
        use_conv_shortcut: data.fetch("use_conv_shortcut", true),
        audio_channels: data.fetch("audio_channels", 2),
        num_filters: data.fetch("num_filters", 32),
        kernel_size: data.fetch("kernel_size", 7),
        upsampling_ratios: data.fetch("upsampling_ratios", [8, 5, 4, 2]),
        num_residual_layers: data.fetch("num_residual_layers", 1),
        dilation_growth_rate: data.fetch("dilation_growth_rate", 2),
        hidden_size: data.fetch("hidden_size", 128),
        last_kernel_size: data.fetch("last_kernel_size", 7),
        codebook_size: data.fetch("codebook_size", 1024),
        codebook_dim: data.fetch("codebook_dim", data.fetch("hidden_size", 128)),
        sampling_rate: data.fetch("sampling_rate", 48_000),
        target_bandwidths: data.fetch("target_bandwidths", [1.5, 3.0, 6.0, 12.0]),
        chunk_length_s: data["chunk_length_s"],
        overlap: data["overlap"],
        normalize: data.fetch("normalize", true)
      )
    end

    def to_h
      {
        "use_causal_conv" => use_causal_conv,
        "pad_mode" => pad_mode,
        "norm_type" => norm_type,
        "trim_right_ratio" => trim_right_ratio,
        "num_lstm_layers" => num_lstm_layers,
        "residual_kernel_size" => residual_kernel_size,
        "compress" => compress,
        "use_conv_shortcut" => use_conv_shortcut,
        "audio_channels" => audio_channels,
        "num_filters" => num_filters,
        "kernel_size" => kernel_size,
        "upsampling_ratios" => upsampling_ratios,
        "num_residual_layers" => num_residual_layers,
        "dilation_growth_rate" => dilation_growth_rate,
        "hidden_size" => hidden_size,
        "last_kernel_size" => last_kernel_size,
        "codebook_size" => codebook_size,
        "codebook_dim" => codebook_dim,
        "sampling_rate" => sampling_rate,
        "target_bandwidths" => target_bandwidths,
        "chunk_length_s" => chunk_length_s,
        "overlap" => overlap,
        "normalize" => normalize
      }
    end
  end

  class EncodecLSTM < MLX::NN::Module
    def initialize(config, dimension)
      super()
      self.lstm = Array.new(config.num_lstm_layers) { LSTM.new(dimension, dimension) }
    end

    def call(hidden_states)
      hidden_states + lstm.reduce(hidden_states) { |x, layer| layer.call(x) }
    end
  end

  class EncodecResnetBlock < MLX::NN::Module
    def initialize(config, dim, dilations)
      super()
      hidden = [dim / config.compress, 1].max
      self.block = [
        MLX::NN::ELU.new,
        EncodecConv1d.new(config, dim, hidden, config.residual_kernel_size, dilation: dilations.fetch(0)),
        MLX::NN::ELU.new,
        EncodecConv1d.new(config, hidden, dim, 1, dilation: dilations.fetch(1))
      ]
      self.shortcut = config.use_conv_shortcut ? EncodecConv1d.new(config, dim, dim, 1) : MLX::NN::Identity.new
    end

    def call(hidden_states)
      shortcut.call(hidden_states) + block.reduce(hidden_states) { |x, layer| layer.call(x) }
    end
  end

  class EncodecEncoder < MLX::NN::Module
    def initialize(config)
      super()
      model = [EncodecConv1d.new(config, config.audio_channels, config.num_filters, config.kernel_size)]
      scaling = 1

      config.upsampling_ratios.reverse.each do |ratio|
        current_scale = scaling * config.num_filters
        config.num_residual_layers.times do |j|
          model << EncodecResnetBlock.new(config, current_scale, [config.dilation_growth_rate**j, 1])
        end
        model << MLX::NN::ELU.new
        model << EncodecConv1d.new(config, current_scale, current_scale * 2, ratio * 2, stride: ratio)
        scaling *= 2
      end

      model << EncodecLSTM.new(config, scaling * config.num_filters)
      model << MLX::NN::ELU.new
      model << EncodecConv1d.new(config, scaling * config.num_filters, config.hidden_size, config.last_kernel_size)
      self.layers = model
    end

    def call(hidden_states)
      x = hidden_states
      layers.each { |layer| x = layer.call(x) }
      x
    end
  end

  class EncodecDecoder < MLX::NN::Module
    def initialize(config)
      super()
      scaling = 2**config.upsampling_ratios.length
      model = [
        EncodecConv1d.new(config, config.hidden_size, scaling * config.num_filters, config.kernel_size),
        EncodecLSTM.new(config, scaling * config.num_filters)
      ]

      config.upsampling_ratios.each do |ratio|
        current_scale = scaling * config.num_filters
        model << MLX::NN::ELU.new
        model << EncodecConvTranspose1d.new(
          config,
          current_scale,
          current_scale / 2,
          ratio * 2,
          stride: ratio
        )
        config.num_residual_layers.times do |j|
          model << EncodecResnetBlock.new(config, current_scale / 2, [config.dilation_growth_rate**j, 1])
        end
        scaling /= 2
      end

      model << MLX::NN::ELU.new
      model << EncodecConv1d.new(config, config.num_filters, config.audio_channels, config.last_kernel_size)
      self.layers = model
    end

    def call(hidden_states)
      x = hidden_states
      layers.each { |layer| x = layer.call(x) }
      x
    end
  end

  class EncodecEuclideanCodebook < MLX::NN::Module
    def initialize(config)
      super()
      self.embed = MLX::Core.zeros([config.codebook_size, config.codebook_dim], MLX::Core.float32)
    end

    def quantize(hidden_states)
      embed_t = MLX::Core.transpose(embed, [1, 0])
      state_norm = MLX::Core.expand_dims(MLX::Core.sum(MLX::Core.square(hidden_states), -1), -1)
      dot = MLX::Core.matmul(hidden_states, embed_t)
      embed_norm = MLX::Core.expand_dims(MLX::Core.sum(MLX::Core.square(embed), -1), 0)
      dist = MLX::Core.multiply(-1.0, MLX::Core.add(MLX::Core.subtract(state_norm, MLX::Core.multiply(2.0, dot)), embed_norm))
      MLX::Core.argmax(dist, -1)
    end

    def encode(hidden_states)
      shape = hidden_states.shape
      rows = shape[0...-1].reduce(1, :*)
      flat = MLX::Core.reshape(hidden_states, [rows, shape[-1]])
      indices = quantize(flat)
      MLX::Core.reshape(indices, shape[0...-1])
    end

    def decode(embed_ind)
      rows = embed_ind.shape.reduce(1, :*)
      flat = MLX::Core.reshape(embed_ind, [rows])
      gathered = MLX::Core.take(embed, flat, 0)
      MLX::Core.reshape(gathered, embed_ind.shape + [embed.shape[1]])
    end
  end

  class EncodecVectorQuantization < MLX::NN::Module
    def initialize(config)
      super()
      self.codebook = EncodecEuclideanCodebook.new(config)
    end

    def encode(hidden_states)
      codebook.encode(hidden_states)
    end

    def decode(embed_ind)
      codebook.decode(embed_ind)
    end
  end

  class EncodecResidualVectorQuantizer < MLX::NN::Module
    attr_reader :codebook_size, :frame_rate, :num_quantizers

    def initialize(config)
      super()
      @codebook_size = config.codebook_size
      hop_length = config.upsampling_ratios.reduce(1, :*)
      @frame_rate = (config.sampling_rate.to_f / hop_length).ceil
      @num_quantizers = ((1000 * config.target_bandwidths[-1]) / (frame_rate * 10.0)).floor
      @num_quantizers = [@num_quantizers, 1].max
      self.layers = Array.new(@num_quantizers) { EncodecVectorQuantization.new(config) }
    end

    def get_num_quantizers_for_bandwidth(bandwidth = nil)
      bw_per_q = Math.log2(codebook_size) * frame_rate
      out = num_quantizers
      if !bandwidth.nil? && bandwidth.positive?
        out = [(bandwidth * 1000 / bw_per_q).floor, 1].max
      end
      [out, num_quantizers].min
    end

    def encode(embeddings, bandwidth = nil)
      num_q = get_num_quantizers_for_bandwidth(bandwidth)
      residual = embeddings
      all_indices = []

      layers.first(num_q).each do |layer|
        indices = layer.encode(residual)
        quantized = layer.decode(indices)
        residual = MLX::Core.subtract(residual, quantized)
        all_indices << indices
      end

      MLX::Core.stack(all_indices, 1)
    end

    def decode(codes)
      quantized_out = nil
      codes.shape[1].times do |i|
        idx = MLX::Core.array([i], MLX::Core.int32)
        indices = MLX::Core.squeeze(MLX::Core.take(codes, idx, 1), 1)
        quantized = layers[i].decode(indices)
        quantized_out = quantized_out.nil? ? quantized : MLX::Core.add(quantized_out, quantized)
      end
      quantized_out
    end
  end

  class EncodecModel < MLX::NN::Module
    attr_reader :config

    def initialize(config)
      super()
      @config = config.is_a?(EncodecConfig) ? config : EncodecConfig.from_hash(config)
      self.encoder = EncodecEncoder.new(@config)
      self.decoder = EncodecDecoder.new(@config)
      self.quantizer = EncodecResidualVectorQuantizer.new(@config)
    end

    def _encode_frame(input_values, bandwidth, padding_mask)
      length = input_values.shape[1]
      duration = length.to_f / config.sampling_rate

      if !config.chunk_length_s.nil? && duration > (1e-5 + config.chunk_length_s)
        raise "Duration of frame (#{duration}) is longer than chunk #{config.chunk_length_s}"
      end

      scale = nil
      x = input_values
      if config.normalize
        x = MLX::Core.multiply(x, MLX::Core.expand_dims(padding_mask, -1))
        mono = MLX::Core.divide(MLX::Core.expand_dims(MLX::Core.sum(x, -1), -1), x.shape[2].to_f)
        scale = MLX::Core.add(
          MLX::Core.sqrt(MLX::Core.expand_dims(MLX::Core.mean(MLX::Core.square(mono), 1), 1)),
          1e-8
        )
        x = MLX::Core.divide(x, scale)
      end

      embeddings = encoder.call(x)
      codes = quantizer.encode(embeddings, bandwidth)
      [codes, scale]
    end

    def encode(input_values, padding_mask = nil, bandwidth: nil)
      bandwidth = config.target_bandwidths[0] if bandwidth.nil?
      unless config.target_bandwidths.include?(bandwidth)
        raise ArgumentError,
              "This model does not support bandwidth #{bandwidth}. Select one of #{config.target_bandwidths.inspect}."
      end

      input_length = input_values.shape[1]
      channels = input_values.shape[2]
      unless channels.between?(1, 2)
        raise ArgumentError, "Number of audio channels must be 1 or 2, but got #{channels}"
      end

      chunk_len = chunk_length || input_length
      stride = chunk_stride || input_length

      padding_mask = MLX::Core.ones(input_values.shape[0...2], MLX::Core.bool_) if padding_mask.nil?

      step = chunk_len - stride
      if (input_length % stride) != step
        raise ArgumentError,
              "Input length is not properly padded for batched chunked encoding. Pad inputs before calling encode."
      end

      encoded_frames = []
      scales = []
      offset = 0
      while offset < (input_length - step)
        mask = Ops.slice_time_2d(padding_mask, offset, chunk_len)
        frame = Ops.slice_time_3d(input_values, offset, chunk_len)
        encoded_frame, scale = _encode_frame(frame, bandwidth, mask)
        encoded_frames << encoded_frame
        scales << scale
        offset += stride
      end

      [MLX::Core.stack(encoded_frames, 0), scales]
    end

    def self.linear_overlap_add(frames, stride)
      raise ArgumentError, "frames cannot be empty" if frames.empty?

      n = frames[0].shape[0]
      c = frames[0].shape[2]
      first_frame_len = frames[0].shape[1]
      total_size = stride * (frames.length - 1) + frames[-1].shape[1]

      weight = Array.new(first_frame_len) do |i|
        t = (i + 1).to_f / (first_frame_len + 1)
        0.5 - (t - 0.5).abs
      end

      out = Array.new(n) { Array.new(total_size) { Array.new(c, 0.0) } }
      sum_weight = Array.new(total_size, 0.0)

      offset = 0
      frames.each do |frame|
        frame_array = frame.to_a
        frame_len = frame.shape[1]

        n.times do |bi|
          frame_len.times do |ti|
            w = weight[ti]
            c.times do |ci|
              out[bi][offset + ti][ci] += frame_array[bi][ti][ci] * w
            end
          end
        end

        frame_len.times do |ti|
          sum_weight[offset + ti] += weight[ti]
        end

        offset += stride
      end

      n.times do |bi|
        total_size.times do |ti|
          denom = sum_weight[ti].zero? ? 1.0 : sum_weight[ti]
          c.times do |ci|
            out[bi][ti][ci] /= denom
          end
        end
      end

      MLX::Core.array(out, frames[0].dtype)
    end

    def _decode_frame(codes, scale = nil)
      embeddings = quantizer.decode(codes)
      outputs = decoder.call(embeddings)
      outputs = MLX::Core.multiply(outputs, scale) unless scale.nil?
      outputs
    end

    def channels
      config.audio_channels
    end

    def sampling_rate
      config.sampling_rate
    end

    def chunk_length
      return nil if config.chunk_length_s.nil?

      (config.chunk_length_s * config.sampling_rate).to_i
    end

    def chunk_stride
      return nil if config.chunk_length_s.nil? || config.overlap.nil?

      [1, ((1.0 - config.overlap) * chunk_length).to_i].max
    end

    def decode(audio_codes, audio_scales, padding_mask = nil)
      chunk_len = chunk_length

      if chunk_len.nil?
        if audio_codes.shape.length == 4
          if audio_codes.shape[0] != 1
            raise ArgumentError, "Expected one frame for non-chunked decode, got #{audio_codes.shape[0]}"
          end
          frame_codes = MLX::Core.squeeze(MLX::Core.take(audio_codes, MLX::Core.array([0], MLX::Core.int32), 0), 0)
        else
          frame_codes = audio_codes
        end

        scale = audio_scales.is_a?(Array) ? audio_scales[0] : audio_scales
        audio_values = _decode_frame(frame_codes, scale)
      else
        decoded_frames = []
        audio_codes.shape[0].times do |i|
          frame = MLX::Core.squeeze(MLX::Core.take(audio_codes, MLX::Core.array([i], MLX::Core.int32), 0), 0)
          scale = audio_scales[i]
          decoded_frames << _decode_frame(frame, scale)
        end

        audio_values = self.class.linear_overlap_add(decoded_frames, chunk_stride || 1)
      end

      if !padding_mask.nil? && padding_mask.shape[1] < audio_values.shape[1]
        audio_values = MLX::Core.slice(
          audio_values,
          [0, 0, 0],
          [audio_values.shape[0], padding_mask.shape[1], audio_values.shape[2]]
        )
      end

      audio_values
    end

    def self.sanitize(weights)
      weights.each_with_object({}) do |(k, v), out|
        out[k.to_s] = v
      end
    end

    def self.from_pretrained(path_or_repo, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
      path = Pathname.new(path_or_repo.to_s)
      path = EncodecExample.snapshot_download(path_or_repo.to_s, python_bin: python_bin) unless path.exist?

      config_path = path.join("config.json")
      raise Errno::ENOENT, "Could not find #{config_path}" unless config_path.exist?

      raw_config = JSON.parse(File.binread(config_path))
      model = EncodecModel.new(EncodecConfig.from_hash(raw_config))

      file = %w[model.safetensors weights.safetensors weights.npz].map { |name| path.join(name) }.find(&:file?)
      raise Errno::ENOENT, "No EnCodec weights found in #{path}" unless file

      model.load_weights(sanitize(MLX::Core.load(file.to_s)))
      model.eval
      MLX::Core.eval(model.parameters)

      processor = lambda do |raw_audio|
        EncodecExample.preprocess_audio(
          raw_audio,
          sampling_rate: model.sampling_rate,
          chunk_length: model.chunk_length,
          chunk_stride: model.chunk_stride
        )
      end

      [model, processor]
    end
  end

  module_function

  def snapshot_download(repo_id, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
    stdout, stderr, status = Open3.capture3(python_bin, SNAPSHOT_SCRIPT, repo_id.to_s)
    unless status.success?
      raise "Failed to download snapshot for #{repo_id}: #{stderr}"
    end

    Pathname.new(stdout.strip)
  end

  def preprocess_audio(raw_audio, sampling_rate: 24_000, chunk_length: nil, chunk_stride: nil)
    _ = sampling_rate

    sequences = raw_audio.is_a?(Array) ? raw_audio : [raw_audio]
    sequences = sequences.map do |audio|
      arr = Ops.as_array(audio)
      arr.shape.length == 1 ? MLX::Core.expand_dims(arr, 1) : arr
    end

    max_length = sequences.map { |seq| seq.shape[0] }.max
    if !chunk_length.nil?
      stride = chunk_stride || chunk_length
      max_length += chunk_length - (max_length % stride)
    end

    inputs = []
    masks = []
    sequences.each do |seq|
      length = seq.shape[0]
      mask = MLX::Core.ones([length], MLX::Core.bool_)
      diff = max_length - length
      if diff.positive?
        mask = MLX::Core.pad(mask, [[0, diff]])
        seq = MLX::Core.pad(seq, [[0, diff], [0, 0]])
      end
      inputs << seq
      masks << mask
    end

    [MLX::Core.stack(inputs, 0), MLX::Core.stack(masks, 0)]
  end
end
