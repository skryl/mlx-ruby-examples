# frozen_string_literal: true

# Run separately with the Python submodule and benchmark/requirements.txt.
require "tmpdir"
require_relative "test_helper"

class FluxRoundTripTest < Minitest::Test
  def test_external_checkpoint_and_reference_predictions
    Dir.mktmpdir("flux-checkpoint-") do |directory|
      python = ENV.fetch("PYTHON_BIN", "python3")
      _, err, status = Open3.capture3(python, File.join(__dir__, "flux_reference.py"), directory)
      assert status.success?, err
      %w[flux no_dsl/flux].each do |tree|
        source = File.expand_path("../#{tree}/flux", __dir__)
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
      params = JSON.parse(File.read(File.join(root, "params.json")), symbolize_names: true)
      expected = MLX::Core.load(File.join(root, "expected.safetensors"))
      pipeline = FluxExample::FluxPipeline.new(
        "dev", model_dir: root, hf_download: false, t5_padding: false,
        params: FluxExample::FluxParams.new(**params.fetch(:flow)),
        ae_params: FluxExample::AutoEncoderParams.new(**params.fetch(:ae))
      )
      t5_tokens, clip_tokens = pipeline.tokenize("cat cat")
      text = pipeline.t5.call(t5_tokens)
      pooled = pipeline.clip.call(clip_tokens).pooled_output
      latent = pipeline.ae.encode(expected.fetch("image"))
      decoded = pipeline.ae.decode(latent)
      packed, ids = pipeline.prepare_latent_images(latent)
      prediction = pipeline.flow.call(
        img: packed, img_ids: ids, txt: text, txt_ids: MLX::Core.zeros([1, text.shape[1], 3]),
        timesteps: MLX::Core.array([0.3]), y: pooled, guidance: MLX::Core.array([4.0])
      )
      { t5_tokens:, clip_tokens:, text:, pooled:, latent:, decoded:, prediction: }.each do |key, value|
        target = expected.fetch(key.to_s)
        raise "#{key} shape mismatch" unless value.shape == target.shape
        error = (target.astype(MLX::Core.float32) - value).abs.max.item
        puts "#{key} max error #{error}"
        raise "#{key} content mismatch" unless error < 1e-4
      end
    RUBY
  end
end
