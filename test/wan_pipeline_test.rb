# frozen_string_literal: true

require_relative "test_helper"
require_relative "../video/wan2.1/checks"
require_relative "../video/wan2.1/wan/cli"
require_relative "../video/wan2.1/wan/dsl"

class WanPipelineTest < Minitest::Test
  MX = MLX::Core

  def setup
    MX::Random.seed(92)
  end

  def test_text_to_video_with_guidance_and_residual_reuse
    model = pipeline(Wan::DSLModel.new(**Wan::Checks::SMALL))
    model.ensure_models_are_loaded
    args = { size: [16, 16], frame_num: 5, num_steps: 7, seed: 7, teacache: 1e9 }
    states = nil
    _, log = capture_io { states = model.generate_latents("text", **args, verbose: true).to_a }
    assert_includes log, "Step 6/7 cached"
    assert_equal 8, states.length
    initial, positive, negative, image, frame = states.first
    assert_equal [2, 2, 2, 4], initial.shape
    assert_equal [4, 12], positive.shape
    refute MX.allclose(positive, negative)
    assert_equal 0.0, positive[2..].abs.max.item
    assert_nil image
    assert_nil frame
    assert states.last.mean.item.finite?
    assert MX.allclose(states.last, model.generate_latents("text", **args).to_a.last)
    decoded = model.decode(states.last)
    assert_equal [5, 16, 16, 3], decoded.shape
    assert decoded.mean.item.finite?
  end

  def test_image_to_video_with_distilled_schedule
    flow = Wan::WanModel.new(**Wan::Checks::SMALL, model_type: "i2v", in_dim: 12, clip_dim: 16)
    clip = Wan::CLIPVisionEncoder.new(image_size: 8, patch_size: 2, dim: 16, num_heads: 2, num_layers: 2)
    pictures = Object.new
    def pictures.image(_path, size:, clip_size:)
      [MX.ones([*size.reverse, 3]), MX.ones([1, clip_size, clip_size, 3])]
    end
    model = pipeline(flow, clip: clip, assets: pictures)
    args = { size: [32, 16], frame_num: 5, seed: 1, denoising_step_list: [1000, 500], guidance: 1.0 }
    assert_raises(ArgumentError) { model.generate_latents("text", **args) }
    states = model.generate_latents("text", image_path: "fixture", **args).to_a
    assert_equal 3, states.length
    _, _, _, features, first = states.first
    assert_equal [1, 17, 16], features.shape
    assert_equal [2, 2, 4, 8], first.shape
    assert_equal [1, 1, 1, 1], first[0, 0, 0, 0...4].to_a
    assert_equal [0, 0, 0, 0], first[1, 0, 0, 0...4].to_a
    assert states.last.mean.item.finite?
  end

  def test_quantized_single_use_pipeline
    dimensions = Wan::Checks::SMALL.merge(dim: 64, ffn_dim: 128, freq_dim: 64, num_heads: 4, text_dim: 64)
    model = pipeline(Wan::WanModel.new(**dimensions), text_dim: 64)
    model.quantize(bits: 4)
    assert_instance_of MLX::NN::QuantizedLinear, model.flow.head.linear
    video = model.generate_video("text", size: [16, 16], frame_num: 1, num_steps: 2, release_models: true)
    assert video.mean.item.finite?
    assert_equal [1, 16, 16, 3], video.shape
    assert_nil model.flow
    assert_nil model.t5
  end

  def test_cli_validates_settings_before_loading_weights
    input = %w[test --steps 4 --sampler euler --quantize --size 256x144 --frames 5 --no-compile]
    options, generation, prompt = Wan::CLI.parse(input, image: false)
    assert_equal "test", prompt
    assert_equal 8, options[:bits]
    refute options[:compile]
    assert_equal [256, 144], generation[:size]
    assert_equal [1000, 750, 500, 250], generation[:denoising_step_list]
    assert_raises(OptionParser::MissingArgument) { Wan::CLI.parse(["text"], image: true) }
    %w[--size=35x16 --steps=0 --frames=6 --quantize=3].each do |arg|
      assert_raises(OptionParser::InvalidArgument) { Wan::CLI.parse(["text", arg], image: false) }
    end
  end

  private

  def pipeline(flow, text_dim: 12, **options)
    vae = Wan::WanVAE.new(dim: 4, z_dim: 4, num_res_blocks: 1)
    t5 = Wan::T5Encoder.new(vocab_size: 24, dim: text_dim, dim_attn: 12, dim_ffn: 24, num_heads: 2,
                             num_layers: 1, num_buckets: 8)
    tokenizer = lambda do |text, max_length:|
      ids = [1, text.empty? ? 0 : 2] + [0] * (max_length - 2)
      { input_ids: MX.array([ids]), attention_mask: MX.array([[1, 1, 0, 0]]) }
    end
    Wan::WanPipeline.new(name: "t2v-1.3B", flow: flow, vae: vae, t5: t5, tokenizer: tokenizer,
                         compile: false, **options)
  end
end
