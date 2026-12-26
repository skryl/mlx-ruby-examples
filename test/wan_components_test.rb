# frozen_string_literal: true

require_relative "test_helper"
require_relative "../video/wan2.1/wan/t5"
require_relative "../video/wan2.1/wan/clip"
require_relative "../video/wan2.1/wan/vae"

class WanComponentsTest < Minitest::Test
  MX = MLX::Core

  def setup
    MX::Random.seed(19)
  end

  def test_t5_mask_blocks_padded_tokens
    encoder = Wan::T5Encoder.new(vocab_size: 32, dim: 12, dim_attn: 12, dim_ffn: 24, num_heads: 2,
                                  num_layers: 2, num_buckets: 8)
    mask = MX.array([[1, 1, 1, 0]])
    x = encoder.call(MX.array([[1, 2, 3, 0]]), mask: mask)
    y = encoder.call(MX.array([[1, 2, 3, 6]]), mask: mask)
    assert_equal [1, 4, 12], x.shape
    assert MX.allclose(x[0, 0...3], y[0, 0...3])
    refute MX.allclose(x[0, 3], y[0, 3])
    assert_equal ["blocks.0.ffn.gate.weight"], Wan::T5Encoder.sanitize(
      "model.blocks.0.ffn.gate.0.weight" => MX.ones([24, 12]),
      "model.blocks.0.ffn.gate.1.weight" => MX.ones([1])
    ).keys
  end

  def test_clip_checkpoint_projections_and_penultimate_class_token
    clip = Wan::CLIPVisionEncoder.new(image_size: 8, patch_size: 2, dim: 16, num_heads: 2, num_layers: 2)
    params = Wan::CLIPVisionEncoder.sanitize(
      "visual.conv1.weight" => MX.ones([16, 3, 2, 2]),
      "visual.class_embedding" => MX.zeros([16]),
      "visual.transformer.resblocks.0.attn.in_proj_weight" => MX.ones([48, 16]),
      "visual.transformer.0.mlp.2.weight" => MX.ones([16, 64]),
      "visual.transformer.0.ln_1.weight" => MX.ones([16]),
      "visual.head" => MX.ones([16])
    )
    assert_equal [16, 2, 2, 3], params.fetch("patch_embedding.weight").shape
    assert_equal [1, 1, 16], params.fetch("cls_embedding").shape
    assert_equal [16, 16], params.fetch("blocks.0.self_attn.key_proj.weight").shape
    assert_equal [16, 64], params.fetch("blocks.0.mlp.layers.2.weight").shape
    assert_equal [16], params.fetch("blocks.0.norm1.weight").shape
    refute params.key?("visual.head")
    image = MX::Random.normal([1, 8, 8, 3])
    x = clip.call(image)
    clip.blocks.last.mlp.layers.last.bias = MX.ones([16])
    assert_equal [1, 17, 16], x.shape
    assert MX.allclose(x, clip.call(image))
  end

  def test_vae_preserves_frame_causality_across_chunks_and_clips
    vae = Wan::WanVAE.new(dim: 4, z_dim: 4, num_res_blocks: 1)
    source = MX::Random.normal([9, 16, 16, 3])
    latents = vae.encode(source)
    assert_equal [3, 2, 2, 4], latents.shape
    assert MX.allclose(vae.encode(source[0...5]), latents[0...2], atol: 1e-5)

    decoded = vae.decode(latents)
    assert_equal source.shape, decoded.shape
    assert MX.allclose(vae.decode(latents[0...2]), decoded[0...5], atol: 1e-5)
    assert_operator decoded.abs.max.item, :<=, 1.0
    assert_raises(ArgumentError) { vae.encode(source[0...2]) }
  end

  def test_vae_stage_and_convolution_keys
    params = Wan::WanVAE.sanitize({
      "decoder.middle.0.residual.0.gamma" => MX.ones([8, 1, 1, 1]),
      "encoder.middle.1.to_qkv.weight" => MX.ones([24, 8, 1, 1]),
      "encoder.downsamples.4.residual.2.weight" => MX.ones([8, 4, 3, 3, 3]),
      "decoder.upsamples.7.resample.1.weight" => MX.ones([4, 8, 3, 3])
    })
    assert_equal [8], params.fetch("decoder.middle_res1.norm1.weight").shape
    assert_equal [24, 8], params.fetch("encoder.middle_attn.to_qkv.weight").shape
    assert_equal [8, 3, 3, 3, 4], params.fetch("encoder.downsamples.1.1.conv1.weight").shape
    assert_equal [4, 3, 3, 8], params.fetch("decoder.upsamples.1.3.conv.weight").shape
  end
end
