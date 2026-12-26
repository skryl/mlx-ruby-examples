# frozen_string_literal: true

# Run separately after installing benchmark/requirements.txt for SentencePiece.
require "mlx"
require "tmpdir"
require_relative "test_helper"

class GGUFRoundTripTest < Minitest::Test
  MX = MLX::Core

  def test_load_and_generate_from_a_large_vocabulary
    # A realistic tokenizer exceeds the limit on a single command-line
    # argument. Send it over stdin and verify that both CLIs emit plain text.
    vocabulary = %w[<unk> <s> </s>] + Array.new(256) { |i| format("<0x%02X>", i) }
    vocabulary += %w[▁ a ▁a b] + Array.new(8192) { |i| "token_#{i}" }
    token_types = [2, 3, 3] + [6] * 256 + [1] * (vocabulary.size - 259)
    metadata = {
      "general.file_type" => 0, "llama.context_length" => 128, "llama.embedding_length" => 8,
      "llama.block_count" => 1, "llama.attention.head_count" => 2, "llama.feed_forward_length" => 16,
      "llama.attention.head_count_kv" => 1, "llama.attention.layer_norm_rms_epsilon" => 1e-5,
      "tokenizer.ggml.bos_token_id" => 1, "tokenizer.ggml.eos_token_id" => 2,
      "tokenizer.ggml.unknown_token_id" => 0
    }.transform_values { |value| MX.array(value) }
    metadata["tokenizer.ggml.tokens"] = vocabulary
    metadata["tokenizer.ggml.token_type"] = MX.array(token_types)
    metadata["tokenizer.ggml.scores"] = MX.zeros([vocabulary.size])

    Dir.mktmpdir("gguf-") do |directory|
      path = File.join(directory, "tiny.gguf")
      MX.save_gguf(path, weights(vocabulary), metadata: metadata)
      %w[llms no_dsl/llms].each do |tree|
        script = File.expand_path("../#{tree}/gguf_llm/generate.rb", __dir__)
        out, err, status = Open3.capture3(
          { "TMPDIR" => directory }, RbConfig.ruby, script, "--gguf", path, "--prompt", "a", "--max-tokens", "3"
        )
        assert status.success?, err
        assert_includes out.lines(chomp: true), "aaa"
        assert_empty Dir.glob(File.join(directory, "*.model"))
      end
    end
  end

  private

  def weights(vocabulary)
    # A single nonzero output row forces a predictable greedy token.
    row = MX.equal(MX.arange(vocabulary.size).reshape(-1, 1), vocabulary.index("a"))
    {
      "token_embd.weight" => MX.ones([vocabulary.size, 8]), "output_norm.weight" => MX.ones([8]),
      "output.weight" => row.astype(MX.float32) * MX.ones([vocabulary.size, 8]),
      "blk.0.attn_norm.weight" => MX.ones([8]), "blk.0.ffn_norm.weight" => MX.ones([8]),
      "blk.0.attn_q.weight" => MX.zeros([8, 8]), "blk.0.attn_k.weight" => MX.zeros([4, 8]),
      "blk.0.attn_v.weight" => MX.zeros([4, 8]), "blk.0.attn_output.weight" => MX.zeros([8, 8]),
      "blk.0.ffn_gate.weight" => MX.zeros([16, 8]), "blk.0.ffn_down.weight" => MX.zeros([8, 16]),
      "blk.0.ffn_up.weight" => MX.zeros([16, 8])
    }
  end
end
