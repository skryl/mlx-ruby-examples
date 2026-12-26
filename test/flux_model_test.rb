# frozen_string_literal: true

require_relative "test_helper"
require "tmpdir"
require_relative "../flux/dreambooth"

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

  def test_local_checkpoint_errors_do_not_fall_back_to_random_weights
    Dir.mktmpdir do |directory|
      assert_raises(Errno::ENOENT) do
        FluxExample::FluxPipeline.new("dev", model_dir: directory)
      end
      File.write(File.join(directory, "train.jsonl"), JSON.generate(image: "missing.ppm", prompt: "sample"))
      dataset = FluxExample.load_dataset(directory)
      assert_raises(Errno::ENOENT) { dataset[0] }
    end
  end

  def test_augmentation_shuffle_keeps_each_prompt_with_its_source
    trainer = FluxExample::Trainer.new(nil, nil, OpenStruct.new(num_augmentations: 2))
    4.times { |i| trainer.latents << MX.array([i]) }
    2.times do |i|
      trainer.t5_features << MX.array([i])
      trainer.clip_features << MX.array([i])
    end
    def trainer.rand_perm(_n) = [2, 0, 3, 1]

    images, t5, clip = trainer.iterate(4).next
    assert_equal [2, 0, 3, 1], images.to_a
    assert_equal [1, 0, 1, 0], t5.to_a
    assert_equal t5.to_a, clip.to_a
  end

  def test_dreambooth_round_trip_saves_only_trainable_adapters
    pipeline = FluxExample::FluxPipeline.new("dev", hf_download: false, params: @model.params)
    pipeline.flow.freeze
    pipeline.linear_to_lora_layers(rank: 2, num_blocks: 1)
    qkv = pipeline.flow.double_blocks.first.img_attn.qkv
    qkv.lora_b = MX::Random.normal(qkv.lora_b.shape)
    Dir.mktmpdir do |directory|
      options = { output_dir: directory, lora_rank: 2, lora_blocks: 1 }
      name = "test.safetensors"
      path = File.join(directory, name)
      FluxExample::Dreambooth.save_adapters(name, pipeline, options)
      weights, metadata = MX.load(path, return_metadata: true)
      refute_empty weights
      assert weights.keys.all? { |key| key.end_with?(".lora_a", ".lora_b") }
      assert_equal({ "lora_rank" => "2", "lora_blocks" => "1" }, metadata)

      restored = FluxExample::FluxPipeline.new("dev", hf_download: false, params: @model.params)
      FluxExample::CLI.load_adapter(restored, path)
      assert MX.array_equal(qkv.lora_b, restored.flow.double_blocks.first.img_attn.qkv.lora_b)
      restored.fuse_lora_layers
      assert_instance_of MLX::NN::Linear, restored.flow.double_blocks.first.img_attn.qkv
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
