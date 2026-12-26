# frozen_string_literal: true

require "optparse"
require "tmpdir"

require_relative "encodec"
require_relative "convert"
require_relative "utils"
require_relative "../../benchmark/parity"

if $PROGRAM_NAME == __FILE__
  options = { seed: 0 }

  parser = OptionParser.new do |opts|
    opts.banner = "Usage: ruby encodec/test.rb [options]"
    opts.on("--seed N", Integer, "PRNG seed") { |v| options[:seed] = v }
  end
  parser.parse!

  benchmark_started_at = BenchmarkParity.start
  benchmark_device = BenchmarkParity.normalized_device(ENV["MLX_BENCHMARK_DEVICE"])
  # The Python EnCodec LSTM uses a custom Metal kernel.
  benchmark_num_lstm_layers = benchmark_started_at && (benchmark_device == "cpu" || !MLX::Core::Metal.is_available) ? 0 : 1

  MLX::Core.random_seed(options[:seed])

  config = EncodecExample::EncodecConfig.new(
    audio_channels: 2,
    sampling_rate: 24_000,
    num_filters: 16,
    hidden_size: 32,
    codebook_size: 64,
    codebook_dim: 32,
    upsampling_ratios: [2, 2],
    target_bandwidths: [1.5, 3.0, 60.0],
    num_lstm_layers: benchmark_num_lstm_layers,
    num_residual_layers: 1,
    chunk_length_s: nil,
    overlap: nil,
    normalize: true
  )

  model = EncodecExample::EncodecModel.new(config)
  BenchmarkDeterministic.reinitialize_module!(model, low: -0.04, high: 0.04) if benchmark_started_at

  audio = MLX::Core.random_uniform([1, 96, 2], -1.0, 1.0, MLX::Core.float32)
  mask = MLX::Core.ones([1, 96], MLX::Core.bool_)

  codes, scales = model.encode(audio, mask, bandwidth: 3.0)
  MLX::Core.eval(codes)
  scales.each { |s| MLX::Core.eval(s) unless s.nil? }

  raise "Expected one encoded frame" unless codes.shape[0] == 1
  raise "Encoded batch size mismatch" unless codes.shape[1] == 1
  raise "Encoded codebook axis must be positive" unless codes.shape[2] > 0
  raise "Encoded frame axis must be positive" unless codes.shape[3] > 0
  raise "Expected scales for each frame" unless scales.length == 1

  decoded = model.decode(codes, scales, mask)
  MLX::Core.eval(decoded)

  if benchmark_started_at
    BenchmarkParity.report!(
      benchmark_started_at,
      model_id: "encodec",
      inputs: { audio: audio, mask: mask },
      outputs: { codes: codes, scales: scales, decoded: decoded }
    )
    exit 0
  end

  raise "Decoded batch mismatch" unless decoded.shape[0] == 1
  raise "Decoded channel mismatch" unless decoded.shape[2] == 2
  raise "Decoding changed the waveform length" unless decoded.shape == audio.shape

  begin
    model.encode(audio, mask, bandwidth: 99.0)
    raise "Expected unsupported bandwidth to raise"
  rescue ArgumentError
    nil
  end

  raw1 = MLX::Core.random_uniform([21, 2], -1.0, 1.0, MLX::Core.float32)
  raw2 = MLX::Core.random_uniform([13, 2], -1.0, 1.0, MLX::Core.float32)
  feats, padding = EncodecExample.preprocess_audio(
    [raw1, raw2],
    sampling_rate: config.sampling_rate,
    chunk_length: 16,
    chunk_stride: 8
  )
  MLX::Core.eval(feats, padding)

  raise "Preprocess batch mismatch" unless feats.shape[0] == 2
  raise "Preprocess channel mismatch" unless feats.shape[2] == 2
  raise "Preprocess padded length mismatch: #{feats.shape[1]}" unless feats.shape[1] == 32

  idx0 = MLX::Core.array([0], MLX::Core.int32)
  idx1 = MLX::Core.array([1], MLX::Core.int32)
  mask0 = MLX::Core.squeeze(MLX::Core.take(padding, idx0, 0), 0)
  mask1 = MLX::Core.squeeze(MLX::Core.take(padding, idx1, 0), 0)
  MLX::Core.eval(mask0, mask1)

  raise "Padding mask length mismatch for sample 0" unless MLX::Core.sum(mask0).item == 21
  raise "Padding mask length mismatch for sample 1" unless MLX::Core.sum(mask1).item == 13

  indices = model.quantizer.layers[0].encode(MLX::Core.random_uniform([1, 8, config.codebook_dim], -1.0, 1.0, MLX::Core.float32))
  restored = model.quantizer.layers[0].decode(indices)
  MLX::Core.eval(indices, restored)
  raise "Codebook index shape mismatch" unless indices.shape == [1, 8]
  raise "Codebook decode shape mismatch" unless restored.shape == [1, 8, config.codebook_dim]

  # Check both generations of PyTorch weight normalization and the
  # decoder transpose layout with a non-square convolution.
  raw = {
    "encoder.layers.0.conv.parametrizations.weight.original0" => MLX::Core.ones([2, 1, 1]),
    "encoder.layers.0.conv.parametrizations.weight.original1" => MLX::Core.ones([2, 3, 4]),
    "decoder.layers.3.conv.weight" => MLX::Core.ones([2, 3, 4]),
    "decoder.layers.1.lstm.bias_ih_l0" => MLX::Core.ones([8]),
    "decoder.layers.1.lstm.bias_hh_l0" => MLX::Core.ones([8])
  }
  converted = EncodecExample::Convert.convert_weights(model, raw)
  conv = converted.fetch("encoder.layers.0.conv.weight")
  raise "Invalid normalized kernel" unless conv.shape == [2, 4, 3] && (conv.max.item - 1 / Math.sqrt(12)).abs < 1e-5
  raise "Invalid transpose kernel" unless converted.fetch("decoder.layers.3.conv.weight").shape == [3, 4, 2]
  raise "Missing LSTM bias" unless converted.fetch("decoder.layers.1.lstm.0.bias").min.item == 2

  Dir.mktmpdir("encodec-test-") do |dir|
    File.write(File.join(dir, "config.json"), JSON.generate(config.to_h.merge("model_type" => "encodec")))
    model.save_weights(File.join(dir, "model.safetensors"))
    loaded, processor = EncodecExample::EncodecModel.from_pretrained(dir)
    raw, mask = processor.call([audio[0], audio[0]])
    indices, scaling = loaded.encode(raw, mask, bandwidth: 3.0)
    reconstruction = loaded.decode(indices, scaling, mask)
    raise "Batch reconstruction failed" unless reconstruction.shape == [2, 96, 2]
    raise "Weights did not round-trip" unless MLX::Core.allclose(model.encoder.call(audio), loaded.encoder.call(audio))

    wav_path = File.join(dir, "sample.wav")
    clip = MLX::Core.random_uniform([128, 2], -0.5, 0.5, MLX::Core.float32)
    EncodecExample::Utils.save_audio(wav_path, clip, config.sampling_rate)
    raise "Wave file not written" unless File.exist?(wav_path)

    header = File.binread(wav_path, 12)
    raise "Invalid wave RIFF header" unless header.start_with?("RIFF") && header[8, 4] == "WAVE"

    if EncodecExample::Utils.ffmpeg_available?
      loaded = EncodecExample::Utils.load_audio(wav_path, config.sampling_rate, 2)
      MLX::Core.eval(loaded)
      raise "Loaded audio channel mismatch" unless loaded.shape[1] == 2
      raise "Loaded audio empty" unless loaded.shape[0] > 0
    end
  end

  puts "Tests pass :)"
end
