# frozen_string_literal: true

require_relative "test_helper"
require_relative "../flux/flux"

class FluxModelTest < Minitest::Test
  include ModelScriptTestHelper

  MX = MLX::Core

  def test_model_script
    assert_model_script_passes("flux/test.rb")
  end

  def setup
    MX::Random.seed(91)
    params = FluxExample::FluxParams.new(
      in_channels: 8, vec_in_dim: 8, context_in_dim: 12, hidden_size: 32, mlp_ratio: 2.0,
      num_heads: 2, depth: 1, depth_single_blocks: 0, axes_dim: [4, 6, 6], theta: 10_000,
      qkv_bias: true, guidance_embed: false
    )
    @model = FluxExample::Flux.new(params)
  end

  def test_double_stream_attention_uses_text_and_positions
    inputs = {
      img: MX::Random.normal([1, 4, 8]), img_ids: MX.arange(12).reshape(1, 4, 3),
      txt: MX::Random.normal([1, 6, 12]), txt_ids: MX.zeros([1, 6, 3], MX.int32),
      timesteps: MX.array([0.4]), y: MX.ones([1, 8])
    }
    result = @model.call(**inputs)
    assert_equal [1, 4, 8], result.shape
    refute MX.allclose(result, @model.call(**inputs, txt: MX.zeros_like(inputs[:txt])))
    refute MX.allclose(result, @model.call(**inputs, img_ids: MX.zeros_like(inputs[:img_ids])))
  end

  def test_sampler_respects_explicit_keys
    key = MX::Random.key(19)
    %w[flux-schnell flux-dev].each do |name|
      sampler = FluxExample::FluxSampler.new(name)
      t = sampler.random_timesteps(8, 512, key: key)
      assert MX.allclose(t, sampler.random_timesteps(8, 512, key: key))
      x = MX.zeros([8, 2, 2])
      noisy = sampler.add_noise(x, t, key: key)
      assert MX.allclose(noisy, sampler.add_noise(x, t, key: key))
      refute MX.allclose(noisy, sampler.add_noise(x, t, key: MX::Random.key(20)))
    end
  end

  def test_lora_fusion_preserves_bias_and_output
    [true, false].each do |bias|
      layer = MLX::NN::Linear.new(8, 16, bias: bias)
      lora = FluxExample::LoRALinear.from_base(layer, r: 2, scale: 0.5)
      lora.lora_b = MX::Random.normal([2, 16])
      x = MX::Random.normal([1, 8])
      fused = lora.fuse
      assert_equal bias, fused.key?("bias")
      assert MX.allclose(lora.call(x), fused.call(x), atol: 1e-6)
    end
  end

  def test_incompatible_sharding_fails_before_replacing_layers
    group = Struct.new(:size)
    original = @model.double_blocks.first.img_attn.qkv
    assert_raises(ArgumentError) { @model.shard(group.new(3)) }
    assert_same original, @model.double_blocks.first.img_attn.qkv
    assert_same @model, @model.shard(group.new(1))
  end
end
