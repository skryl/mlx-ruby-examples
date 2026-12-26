# frozen_string_literal: true

require_relative "test_helper"

class PlainEntryPointsTest < Minitest::Test
  # These CLI files are symlinks. Ruby resolves require_relative from the real
  # path, which can silently load the DSL implementation into a no_dsl example.
  ENTRIES = %w[
    bert/convert cifar/main encodec/convert encodec/example
    flux/dreambooth flux/generate_interactive flux/txt2image
    llava/generate llms/gguf_llm/generate llms/speculative_decoding/main
    musicgen/generate segment_anything/main stable_diffusion/image2image
    stable_diffusion/txt2image t5/main whisper/benchmark whisper/cli whisper/convert whisper/mlx_whisper
  ].freeze

  def test_shared_entry_points_load_the_plain_models
    script = <<~'RUBY'
      ARGV.each { |entry| require File.expand_path("no_dsl/#{entry}") }
      model_dirs = ARGV.map { |entry| File.expand_path(entry.split("/").first) + "/" }.uniq
      leaked = $LOADED_FEATURES.select { |path| path.start_with?(*model_dirs) }
      abort "Loaded DSL files: #{leaked.join(', ')}" unless leaked.empty?
    RUBY
    _, stderr, status = Open3.capture3(
      RbConfig.ruby, "-e", script, *ENTRIES, chdir: File.expand_path("..", __dir__)
    )
    assert status.success?, stderr
  end
end
