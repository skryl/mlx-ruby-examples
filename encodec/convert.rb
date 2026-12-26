# frozen_string_literal: true

require "json"
require "optparse"
require "open3"
require "pathname"

require File.expand_path("encodec", File.dirname(__FILE__))

module EncodecExample
  UPLOAD_SCRIPT = Pathname.new(__dir__).join("python", "upload_to_hub.py").to_s

  module Convert
    module_function

    def fetch_from_hub(repo_id, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
      EncodecExample.snapshot_download(repo_id, python_bin: python_bin)
    end

    def cast_dtype(weights, dtype)
      return weights if dtype.nil?

      type = case dtype
             when "float32" then MLX::Core.float32
             when "float16" then MLX::Core.float16
             when "bfloat16" then MLX::Core.bfloat16
             else
               raise ArgumentError, "Unsupported dtype '#{dtype}'"
             end

      weights.transform_values { |v| v.astype(type) }
    end

    def convert_weights(model, weights)
      weights = weights.transform_keys do |key|
        key.to_s.sub(".parametrizations.weight.original0", ".weight_g")
           .sub(".parametrizations.weight.original1", ".weight_v")
      end
      weights.each_with_object({}) do |(key, value), result|
        next if key.end_with?(".weight_g", ".embed_avg", ".cluster_size", ".inited")

        if key.end_with?(".weight_v")
          scale = weights.fetch(key.sub(/weight_v\z/, "weight_g"))
          norm = MLX::Core.sqrt(MLX::Core.sum(value.square, [1, 2], true))
          value = scale * (value / norm)
          key = key.sub(/weight_v\z/, "weight")
        elsif (match = key.match(/\A(.+\.lstm)\.(weight|bias)_(ih|hh)_l(\d+)\z/))
          prefix, kind, source, layer = match.captures
          if kind == "bias"
            next if source == "ih"

            value += weights.fetch("#{prefix}.bias_ih_l#{layer}")
            name = "bias"
          else
            name = source == "ih" ? "Wx" : "Wh"
          end
          key = "#{prefix}.#{layer}.#{name}"
        end

        if key.end_with?(".conv.weight")
          decoder = key.match(/\Adecoder\.layers\.(\d+)\.conv\.weight\z/)
          transposed = decoder && model.decoder.layers.fetch(decoder[1].to_i).is_a?(EncodecConvTranspose1d)
          value = MLX::Core.transpose(value, transposed ? [1, 2, 0] : [0, 2, 1])
        end
        result[key] = value
      end
    end

    def save_weights(save_dir, weights)
      save_dir = Pathname.new(save_dir)
      save_dir.mkpath
      MLX::Core.save_safetensors(save_dir.join("model.safetensors").to_s, weights, metadata: { "format" => "mlx" })
    end

    def save_config(config, path)
      clean = config.reject { |k, _| k == "_name_or_path" }
      sorted = clean.keys.sort.each_with_object({}) { |k, out| out[k] = clean[k] }
      File.binwrite(path, JSON.pretty_generate(sorted) + "\n")
    end

    def upload_to_hub(path, repo_id, source_repo, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
      stdout, stderr, status = Open3.capture3(
        python_bin,
        UPLOAD_SCRIPT,
        path.to_s,
        repo_id.to_s,
        source_repo.to_s
      )
      raise "Upload failed: #{stderr}" unless status.success?

      puts stdout
    end

    def convert(model:, dtype:, output:, upload:, upload_repo:, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
      hf_repo = %w[24khz 32khz 48khz].include?(model) ? "facebook/encodec_#{model}" : model
      path = Pathname.new(hf_repo)
      path = fetch_from_hub(hf_repo, python_bin: python_bin) unless path.directory?

      config = JSON.parse(path.join("config.json").binread)
      codec = EncodecModel.new(EncodecConfig.from_hash(config))
      weights = MLX::Core.load(path.join("model.safetensors").to_s)
      converted = cast_dtype(convert_weights(codec, weights), dtype)
      codec.load_weights(converted)
      out_dir = Pathname.new(output)
      save_weights(out_dir, converted)
      save_config(config, out_dir.join("config.json"))

      if upload
        target_repo = upload_repo || "mlx-community/encodec-#{model}-#{dtype || 'float32'}"
        upload_to_hub(out_dir, target_repo, hf_repo, python_bin: python_bin)
      end

      puts "Saved converted checkpoint to #{out_dir}"
      out_dir
    end
  end
end

if $PROGRAM_NAME == __FILE__
  options = {
    model: "48khz",
    dtype: "float32",
    output: "mlx_models/encodec",
    upload: false,
    upload_repo: nil,
    python_bin: ENV.fetch("PYTHON_BIN", "python3")
  }

  parser = OptionParser.new do |opts|
    opts.banner = "Usage: ruby encodec/convert.rb [options]"
    opts.on("--model NAME", String, "Model variant, Transformers directory or Hugging Face repo") { |v| options[:model] = v }
    opts.on("--dtype TYPE", String, "Output dtype: float32, float16, bfloat16") { |v| options[:dtype] = v }
    opts.on("--output DIR", String, "Output directory") { |v| options[:output] = v }
    opts.on("--upload", "Upload converted files to Hugging Face") { options[:upload] = true }
    opts.on("--upload-repo REPO", String, "Target upload repo id") { |v| options[:upload_repo] = v }
    opts.on("--python-bin BIN", String, "Python executable for bridge scripts") { |v| options[:python_bin] = v }
  end
  parser.parse!

  EncodecExample::Convert.convert(
    model: options[:model],
    dtype: options[:dtype],
    output: options[:output],
    upload: options[:upload],
    upload_repo: options[:upload_repo],
    python_bin: options[:python_bin]
  )
end
