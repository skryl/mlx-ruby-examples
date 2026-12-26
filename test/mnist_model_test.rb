# frozen_string_literal: true

require_relative "test_helper"

class MnistModelTest < Minitest::Test
  include ModelScriptTestHelper

  def test_model_script
    assert_model_script_passes("mnist/test.rb")
  end

  def test_compiled_training_tracks_weight_changes_and_short_batches
    script = <<~'RUBY'
      require File.expand_path(ARGV.fetch(0))
      options = {
        seed: 42, dataset: "mnist", synthetic: true, train_size: 19,
        test_size: 8, batch_size: 8, epochs: 2, num_layers: 1,
        hidden_dim: 8, learning_rate: 0.05
      }
      eager = MnistExample::Train.run(options)
      if ARGV.first == "mnist/main.rb"
        require "tmpdir"
        Dir.mktmpdir do |directory|
          path = File.join(directory, "run.json")
          MnistExample::Train.run(options.merge(epochs: 1, run_bundle_path: path))
          resumed = MnistExample::Train.run(options.merge(resume_from: path))
          eager.layers.zip(resumed.layers).each do |expected, actual|
            abort "Resume lost checkpoint weights" unless MLX::Core.allclose(expected.weight, actual.weight)
          end
        end
      end
      compiled = MnistExample::Train.run(options.merge(compile: true))
      eager.layers.zip(compiled.layers).each do |expected, actual|
        %i[weight bias].each do |name|
          match = MLX::Core.allclose(expected.public_send(name), actual.public_send(name), atol: 1e-5)
          abort "Compiled training produced a different #{name}" unless match
        end
      end
    RUBY
    %w[mnist/main.rb no_dsl/mnist/main.rb].each do |entry|
      out, err, status = Open3.capture3(RbConfig.ruby, "-e", script, entry, chdir: File.expand_path("..", __dir__))
      assert status.success?, "#{entry}\n#{out}\n#{err}"
    end
  end
end
