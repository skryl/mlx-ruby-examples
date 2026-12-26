# frozen_string_literal: true

require "tmpdir"
require_relative "test_helper"
require_relative "../video/wan2.1/checks"
require_relative "../video/wan2.1/wan/dsl"

class WanModelTest < Minitest::Test
  include ModelScriptTestHelper

  def test_model_script
    assert_model_script_passes("video/wan2.1/test.rb")
  end

  def test_standalone_onnx_export
    Dir.mktmpdir do |directory|
      path = File.join(directory, "wan.onnx")
      script = File.expand_path("../video/wan2.1/export.rb", __dir__)
      _, error, status = Open3.capture3(RbConfig.ruby, script, path)
      assert status.success?, error
      assert File.size?(path)
    end
  end

  def test_checkpoint_key_translation_and_projection_packing
    mx = MLX::Core
    weights = {
      "model.patch_embedding.weight" => mx.ones([24, 4, 1, 2, 2]),
      "model.blocks.0.modulation" => mx.zeros([1, 6, 24]),
      "model.head.modulation" => mx.zeros([1, 2, 24]),
      "model.blocks.0.ffn.2.weight" => mx.ones([24, 48]),
      "model.blocks.0.ffn.2.weight_scale" => mx.ones([1]),
      "model.head.head.bias" => mx.ones([16]),
      "model.img_emb.proj.3.weight" => mx.ones([24, 16])
    }
    %w[q k v].each_with_index do |name, i|
      weights["model.blocks.0.self_attn.#{name}.bias"] = mx.full([24], i)
      weights["model.blocks.0.cross_attn.#{name}.weight"] = mx.full([24, 24], i)
    end
    params = Wan::WanModel.sanitize(weights)
    assert_equal [24, 1, 2, 2, 4], params.fetch("patch_embedding.weight").shape
    assert_equal [0, 1, 0, 0, 1, 0], params.fetch("blocks.0.modulation")[0, 0.., 0].to_a
    assert_equal [0, 1], params.fetch("head.modulation")[0, 0.., 0].to_a
    assert_equal [24, 48], params.fetch("blocks.0.ffn.layers.2.weight").shape
    assert_equal [16], params.fetch("head.linear.bias").shape
    assert_equal [24, 16], params.fetch("img_emb_linear2.weight").shape
    assert_equal [0, 1, 2], params.fetch("blocks.0.self_attn.qkv.bias").reshape(3, 24)[0.., 0].to_a
    assert_equal [1, 2], params.fetch("blocks.0.cross_attn.kv.weight").reshape(2, 24, 24)[0.., 0, 0].to_a
    assert_equal [24, 24], params.fetch("blocks.0.cross_attn.q.weight").shape
    refute params.keys.any? { |key| key.include?("weight_scale") }
  end

  def test_dsl_and_plain_models_accept_the_same_weights
    mx = MLX::Core
    plain = Wan::WanModel.new(**Wan::Checks::SMALL)
    dsl = Wan::DSLModel.new(**Wan::Checks::SMALL)
    assert_respond_to dsl, :save_checkpoint
    refute_respond_to plain, :save_checkpoint
    dsl.update(plain.parameters)

    x = mx::Random.normal([3, 6, 4, 4])
    t = mx.array([0.5])
    context = mx::Random.normal([4, 12])
    expected = plain.call(x, t, context)
    output = dsl.call(x, t, context)
    assert_equal x.shape, output.first.shape
    expected.zip(output) { |a, b| assert mx.allclose(a, b) }
    assert_raises(ArgumentError) { dsl.call(mx.ones([1, 3, 4, 4]), t, context) }
  end
end
