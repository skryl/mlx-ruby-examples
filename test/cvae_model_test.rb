# frozen_string_literal: true

require "tmpdir"
require_relative "test_helper"

class CvaeModelTest < Minitest::Test
  include ModelScriptTestHelper

  def test_model_script
    assert_model_script_passes("cvae/test.rb")
  end

  def test_training_accepts_labeled_mnist_batches
    Dir.mktmpdir do |dir|
      script = File.expand_path("../cvae/main.rb", __dir__)
      args = %w[--synthetic --epochs 1 --train-size 4 --test-size 4 --batch-size 2
                --max-filters 8 --latent-dims 4 --img-size 32 --no-save-images]
      out, err, status = Open3.capture3(RbConfig.ruby, script, *args, "--save-dir", dir)
      assert status.success?, "#{out}\n#{err}"
      assert File.size?(File.join(dir, "weights.npz"))
      assert File.size?(File.join(dir, "checkpoints", "epoch-1.npz"))
    end
  end
end
