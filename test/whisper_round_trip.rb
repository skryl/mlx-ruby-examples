# frozen_string_literal: true

# Run separately with the Python submodule and benchmark/requirements.txt.
require "tmpdir"
require_relative "test_helper"

class WhisperRoundTripTest < Minitest::Test
  def test_reference_audio_tokenizers_and_checkpoints
    Dir.mktmpdir("whisper-") do |directory|
      python = ENV.fetch("PYTHON_BIN", "python3")
      _, err, status = Open3.capture3(python, File.join(__dir__, "whisper_reference.py"), directory)
      assert status.success?, err
      %w[whisper no_dsl/whisper].each do |tree|
        source = File.expand_path("../#{tree}/mlx_whisper", __dir__)
        out, err, status = Open3.capture3(RbConfig.ruby, "-e", compare_script, source, directory)
        assert status.success?, "#{tree}\n#{out}\n#{err}"
      end
    end
  end

  private

  def compare_script
    <<~'RUBY'
      require ARGV.shift
      root = ARGV.fetch(0)
      data = MLX::Core.load(File.join(root, "expected.safetensors"))
      expected = JSON.parse(File.read(File.join(root, "expected.json")))
      def compare(actual, expected)
        raise "Shape mismatch" unless actual.shape == expected.shape
        error = (actual - expected).abs.max.item
        puts "max error #{error}"
        raise "Reference mismatch" unless error < 1e-4
      end
      [80, 128].each do |bins|
        mel = WhisperExample::Audio.log_mel_spectrogram(data.fetch("samples"), n_mels: bins)
        compare(mel, data.fetch("mel#{bins}"))
      end
      %w[english multilingual].each do |name|
        tokenizer = WhisperExample::TokenizerModule.get_tokenizer(name == "multilingual")
        target = expected.fetch(name)
        ids = tokenizer.encode(expected.fetch("text"))
        raise "Tokenization mismatch" unless ids == target.fetch("ids")
        raise "Decode mismatch" unless tokenizer.decode(ids) == expected.fetch("text")
        raise "Suppression mismatch" unless tokenizer.non_speech_tokens == target.fetch("suppress")
        raise "Special token mismatch" unless tokenizer.sot_sequence_including_notimestamps == target.fetch("sequence")
      end
      mel = data.fetch("mel80")
      model = WhisperExample::LoadModels.load_model(root)
      compare(model.call(MLX::Core.expand_dims(mel, 0), data.fetch("tokens")), data.fetch("logits"))
      detected, scores = model.detect_language(mel)
      raise "Language mismatch" unless detected.item == expected.fetch("language")
      expected.fetch("language_probs").each do |language, probability|
        raise "Probability mismatch" unless (scores.fetch(language) - probability).abs < 1e-5
      end
      result = model.decode(mel, language: "en", fp16: false, without_timestamps: true, sample_len: 4)
      raise "Greedy token mismatch" unless result.tokens == expected.fetch("tokens")
      raise "No-speech score mismatch" unless (result.no_speech_prob - expected.fetch("no_speech_prob")).abs < 1e-5
      quantized = WhisperExample::LoadModels.load_model(File.join(root, "quantized"))
      compare(quantized.call(MLX::Core.expand_dims(mel, 0), data.fetch("tokens")), data.fetch("quantized"))
    RUBY
  end
end
