# frozen_string_literal: true

require "tmpdir"
require_relative "test_helper"
require_relative "../video/wan2.1/wan/checkpoints"

class WanAssetsTest < Minitest::Test
  def test_local_sharded_weights
    mx = MLX::Core
    assets = Wan::Assets.new
    Dir.mktmpdir("wan-") do |dir|
      index = File.join(dir, "model.safetensors.index.json")
      shards = { "layer.weight" => "part-one.safetensors", "layer.bias" => "part-two.safetensors" }
      File.write(index, JSON.generate(weight_map: shards))
      shards.each do |key, file|
        mx.save_safetensors(File.join(dir, file), { key => mx.ones([2]) })
      end
      weights = assets.weights(index)
      assert_equal shards.keys.sort, weights.keys.sort
      assert_equal [1.0, 1.0], weights.fetch("layer.bias").to_a

      File.write(index, JSON.generate(weight_map: { "missing" => "part-one.safetensors" }))
      assert_raises(ArgumentError) { assets.weights(index) }
      File.write(index, JSON.generate(weight_map: { "missing" => "../another.safetensors" }))
      assert_raises(ArgumentError) { assets.weights(index) }
    end
  end

  def test_missing_local_files_do_not_trigger_downloads_or_large_allocations
    Dir.mktmpdir("wan-") do |dir|
      source = Wan::Checkpoints.new("t2v-1.3B", model_dir: dir, assets: Wan::Assets.new(python: "unused"))
      assert_nil source.load_clip
      assert_raises(Errno::ENOENT) { source.load_t5 }
      assert_raises(Errno::ENOENT) { source.load_vae }
      assert_raises(Errno::ENOENT) { source.load_tokenizer }
    end
  end
end
