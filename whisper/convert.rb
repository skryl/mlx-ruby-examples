# frozen_string_literal: true

require "json"
require "optparse"
require "open3"
require "pathname"
require "tmpdir"

require File.expand_path("load_models", File.dirname(__FILE__))

module WhisperExample
  module Convert
    module_function

    MODELS = {
      "tiny" => "openai/whisper-tiny",
      "tiny.en" => "openai/whisper-tiny.en",
      "base" => "openai/whisper-base",
      "base.en" => "openai/whisper-base.en",
      "small" => "openai/whisper-small",
      "small.en" => "openai/whisper-small.en",
      "medium" => "openai/whisper-medium",
      "medium.en" => "openai/whisper-medium.en",
      "large-v3" => "openai/whisper-large-v3",
      "turbo" => "openai/whisper-large-v3-turbo"
    }.freeze

    EXTRACT_SCRIPT = Pathname.new(__dir__).join("python", "extract_torch_weights.py").to_s

    def available_models
      MODELS.keys
    end

    def normalize_repo(name_or_path)
      MODELS.fetch(name_or_path.to_s, name_or_path.to_s)
    end

    def hf_to_dims_config(config)
      data = config.transform_keys(&:to_s)
      if data.key?("n_mels")
        {
          "n_mels" => data.fetch("n_mels"),
          "n_audio_ctx" => data.fetch("n_audio_ctx"),
          "n_audio_state" => data.fetch("n_audio_state"),
          "n_audio_head" => data.fetch("n_audio_head"),
          "n_audio_layer" => data.fetch("n_audio_layer"),
          "n_vocab" => data.fetch("n_vocab"),
          "n_text_ctx" => data.fetch("n_text_ctx"),
          "n_text_state" => data.fetch("n_text_state"),
          "n_text_head" => data.fetch("n_text_head"),
          "n_text_layer" => data.fetch("n_text_layer")
        }
      else
        {
          "n_mels" => data.fetch("num_mel_bins", 80),
          "n_audio_ctx" => data.fetch("max_source_positions", 1500),
          "n_audio_state" => data.fetch("d_model", 384),
          "n_audio_head" => data.fetch("encoder_attention_heads", 6),
          "n_audio_layer" => data.fetch("encoder_layers", 4),
          "n_vocab" => data.fetch("vocab_size", 51_865),
          "n_text_ctx" => data.fetch("max_target_positions", 448),
          "n_text_state" => data.fetch("d_model", 384),
          "n_text_head" => data.fetch("decoder_attention_heads", 6),
          "n_text_layer" => data.fetch("decoder_layers", 4)
        }
      end
    end

    HF_LAYERS = {
      "layers" => "blocks", "self_attn" => "attn", "self_attn_layer_norm" => "attn_ln",
      "encoder_attn" => "cross_attn", "encoder_attn_layer_norm" => "cross_attn_ln",
      "final_layer_norm" => "mlp_ln", "fc1" => "mlp1", "fc2" => "mlp2",
      "q_proj" => "query", "k_proj" => "key", "v_proj" => "value", "out_proj" => "out",
      "embed_tokens" => "token_embedding"
    }.freeze

    def convert_weights(weights, type, torch_layout:)
      weights.each_with_object({}) do |(key, value), converted|
        key = key.to_s.delete_prefix("model.")
        next if %w[proj_out.weight encoder.embed_positions.weight encoder.positional_embedding].include?(key)

        key = key.split(".").map { |part| HF_LAYERS.fetch(part, part) }.join(".")
        key = key.sub("decoder.embed_positions.weight", "decoder.positional_embedding")
                 .sub("encoder.layer_norm.", "encoder.ln_post.")
                 .sub("decoder.layer_norm.", "decoder.ln.")
                 .sub(".mlp.0.", ".mlp1.").sub(".mlp.2.", ".mlp2.")
        if torch_layout && key.match?(/\Aencoder\.conv[12]\.weight\z/)
          value = MLX::Core.transpose(value, [0, 2, 1])
        end
        converted[key] = value.astype(key == "alignment_heads" ? MLX::Core.int32 : type)
      end
    end

    def extract_torch_bin(bin_path, out_npz, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
      stdout, stderr, status = Open3.capture3(python_bin, EXTRACT_SCRIPT, bin_path.to_s, out_npz.to_s)
      raise "Failed to extract torch weights: #{stderr}" unless status.success?

      Pathname.new(stdout.strip)
    end

    def read_source(source_path, python_bin)
      if source_path.file? && source_path.extname == ".pt"
        return Dir.mktmpdir("whisper-pt") do |tmp|
          weights = extract_torch_bin(source_path, File.join(tmp, "model.npz"), python_bin: python_bin)
          [JSON.parse(File.read(File.join(tmp, "config.json"))), MLX::Core.load(weights.to_s), true]
        end
      end

      config = JSON.parse(source_path.join("config.json").binread)
      names = %w[model.safetensors weights.safetensors weights.npz pytorch_model.bin]
      file = names.map { |name| source_path.join(name) }.find(&:file?)
      raise Errno::ENOENT, "No weights found in #{source_path}" unless file

      if file.extname == ".bin"
        return Dir.mktmpdir("whisper-bin") do |tmp|
          weights = extract_torch_bin(file, File.join(tmp, "model.npz"), python_bin: python_bin)
          [config, MLX::Core.load(weights.to_s), true]
        end
      end
      [config, MLX::Core.load(file.to_s), config.key?("num_mel_bins")]
    end

    def convert(name_or_path, mlx_path:, dtype: "float16", python_bin: ENV.fetch("PYTHON_BIN", "python3"),
                quantize: false, group_size: 64, bits: 4)
      type = { "float16" => MLX::Core.float16, "float32" => MLX::Core.float32 }.fetch(dtype)
      source = normalize_repo(name_or_path)
      source_path = Pathname.new(source)
      source_path = LoadModels.snapshot_download(source, python_bin: python_bin) unless source_path.exist?

      config, weights, torch_layout = read_source(source_path, python_bin)
      raise ArgumentError, "The source is already quantized" if config["quantization"]

      dims = hf_to_dims_config(config)
      model = Whisper.new(ModelDimensions.from_hash(dims), dtype: type)
      converted = convert_weights(weights, type, torch_layout: torch_layout)
      heads = converted.delete("alignment_heads")
      model.set_alignment_heads(heads) if heads
      model.load_weights(converted)
      if quantize
        MLX::NN.quantize(model, group_size: group_size, bits: bits)
        dims["quantization"] = { group_size: group_size, bits: bits }
      end

      out_dir = Pathname.new(mlx_path)
      out_dir.mkpath
      result = MLX::Utils.tree_flatten(model.parameters, destination: {})
      result["alignment_heads"] = model.alignment_heads
      MLX::Core.savez(out_dir.join("weights.npz").to_s, **result)
      dims["model_type"] = "whisper"
      File.binwrite(out_dir.join("config.json"), JSON.pretty_generate(dims) + "\n")
      puts "Saved config and weights to #{out_dir} (weights.npz)"
      out_dir
    end
  end
end

if $PROGRAM_NAME == __FILE__
  options = {
    torch_name_or_path: "tiny",
    mlx_path: "mlx_models/tiny",
    dtype: "float16",
    python_bin: ENV.fetch("PYTHON_BIN", "python3")
  }

  parser = OptionParser.new do |opts|
    opts.banner = "Usage: ruby whisper/convert.rb [options]"
    opts.on("--torch-name-or-path NAME", String, "Model alias, HF repo, or local path") { |v| options[:torch_name_or_path] = v }
    opts.on("--mlx-path DIR", String, "Output directory") { |v| options[:mlx_path] = v }
    opts.on("--dtype TYPE", String, "float16|float32") { |v| options[:dtype] = v }
    opts.on("--python-bin BIN", String, "Python executable for bridge scripts") { |v| options[:python_bin] = v }
    opts.on("-q", "--quantize", "Quantize linear and embedding weights") { options[:quantize] = true }
    opts.on("--q-group-size N", Integer, "Quantization group size") { |v| options[:group_size] = v }
    opts.on("--q-bits N", Integer, "Quantization bit width") { |v| options[:bits] = v }
    opts.on("--list-models", "Print supported aliases") do
      puts WhisperExample::Convert.available_models.join("\n")
      exit 0
    end
  end
  parser.parse!

  source = options.delete(:torch_name_or_path)
  WhisperExample::Convert.convert(source, **options)
end
