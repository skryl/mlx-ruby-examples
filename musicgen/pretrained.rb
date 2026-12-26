# frozen_string_literal: true

require "tmpdir"

module MusicGenExample
  module Pretrained
    def from_pretrained(path_or_repo, text_model: nil, text_weights: nil, audio_model: nil,
                        python_bin: ENV.fetch("PYTHON_BIN", "python3"))
      path = Pathname.new(path_or_repo.to_s)
      path = MusicGenExample.snapshot_download(path_or_repo.to_s, python_bin: python_bin) unless path.exist?
      config = MusicGenConfig.from_hash(JSON.parse(path.join("config.json").binread))
      file = %w[state_dict.safetensors state_dict.npz state_dict.bin].map { |name| path.join(name) }.find(&:file?)
      raise Errno::ENOENT, "MusicGen requires a state_dict checkpoint in #{path}" unless file

      # T5 and EnCodec are independent pretrained models. Keeping their
      # parameters out of the decoder lets us strictly validate all three.
      text_model ||= config.text_encoder._name_or_path
      audio_model ||= "mlx-community/#{File.basename(config.audio_encoder._name_or_path).tr('_', '-')}-float32"
      encoder = load_text_encoder(text_model, text_weights, python_bin)
      codec, = EncodecExample::EncodecModel.from_pretrained(audio_model, python_bin: python_bin)
      unless codec.config.codebook_size == config.audio_encoder.codebook_size &&
             codec.quantizer.num_quantizers >= config.decoder.num_codebooks
        raise ArgumentError, "EnCodec codebooks are incompatible with the MusicGen decoder"
      end

      model = new(config, text_encoder: encoder, audio_decoder: codec)
      if file.extname == ".bin"
        Dir.mktmpdir("musicgen-") do |tmp|
          weights = MusicGenExample.extract_state_dict(file, File.join(tmp, "state_dict.npz"), python_bin: python_bin)
          model.load_weights(sanitize(MLX::Core.load(weights.to_s)))
        end
      else
        model.load_weights(sanitize(MLX::Core.load(file.to_s)))
      end
      model.eval
      MLX::Core.eval(model.parameters)
      model
    end

    private

    def load_text_encoder(name, weights, python_bin)
      return T5Example.load_model(name, weights_path: weights, python_bin: python_bin) if weights

      # Reuse local conversions when present. Otherwise convert into an
      # isolated temporary directory without modifying a downloaded snapshot.
      local = "#{name.tr('/', '-')}.npz"
      return T5Example.load_model(name, weights_path: local, python_bin: python_bin) if File.file?(local)

      Dir.mktmpdir("musicgen-t5-") do |tmp|
        file = File.join(tmp, "weights.npz")
        script = T5Example::SCRIPT_DIR.join("convert.py").to_s
        _, err, status = Open3.capture3(python_bin, script, "--model", name, "--output", file)
        raise "T5 conversion failed: #{err}" unless status.success?

        T5Example.load_model(name, weights_path: file, python_bin: python_bin)
      end
    end
  end
end
