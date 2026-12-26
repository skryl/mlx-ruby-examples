# frozen_string_literal: true

require "json"
require "open3"
require "pathname"

require File.expand_path("whisper", File.dirname(__FILE__))

module WhisperExample
  module LoadModels
    module_function

    SNAPSHOT_SCRIPT = Pathname.new(__dir__).join("python", "snapshot_download.py").to_s

    def load_model(path_or_hf_repo, dtype: MLX::Core.float32, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
      model_path = Pathname.new(path_or_hf_repo.to_s)
      model_path = snapshot_download(path_or_hf_repo.to_s, python_bin: python_bin) unless model_path.exist?

      config = JSON.parse(model_path.join("config.json").binread)
      config.delete("model_type")
      quantization = config.delete("quantization")
      raise ArgumentError, "Convert Hugging Face weights with whisper/convert.rb first" if config.key?("num_mel_bins")

      file = %w[model.safetensors weights.safetensors weights.npz].map { |name| model_path.join(name) }.find(&:file?)
      raise Errno::ENOENT, "No Whisper weights found in #{model_path}" unless file

      model = Whisper.new(ModelDimensions.from_hash(config), dtype: dtype)
      weights = MLX::Core.load(file.to_s).to_h.transform_keys(&:to_s)
      heads = weights.delete("alignment_heads")
      model.set_alignment_heads(heads) if heads
      if quantization
        predicate = lambda do |name, layer|
          (layer.is_a?(MLX::NN::Linear) || layer.is_a?(MLX::NN::Embedding)) && weights.key?("#{name}.scales")
        end
        MLX::NN.quantize(model, **quantization.transform_keys(&:to_sym), class_predicate: predicate)
      end

      model.load_weights(weights)
      model.eval
      MLX::Core.eval(model.parameters)
      model
    end

    def snapshot_download(repo_id, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
      stdout, stderr, status = Open3.capture3(python_bin, SNAPSHOT_SCRIPT, repo_id.to_s)
      raise "Failed to download model snapshot for #{repo_id}: #{stderr}" unless status.success?

      Pathname.new(stdout.strip)
    end
  end
end
