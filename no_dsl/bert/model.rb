# frozen_string_literal: true

require "json"
require "optparse"

require "mlx"
require_relative "hf_bridge"

module BertExample
  class HfTokenizer
    def initialize(model_name:, bridge:)
      @model_name = model_name
      @bridge = bridge
    end

    def call(batch)
      encoded = @bridge.tokenize(@model_name, batch)
      encoded.each_with_object({}) do |(key, value), out|
        out[key.to_sym] = MLX::Core.array(value, MLX::Core.int32)
      end
    end
  end

  class TransformerEncoderLayer < MLX::NN::Module
    def initialize(dims:, num_heads:, mlp_dims: dims * 4, layer_norm_eps: 1e-12)
      super()
      self.attention = MLX::NN::MultiHeadAttention.new(dims, num_heads, bias: true)
      self.ln1 = MLX::NN::LayerNorm.new(dims, eps: layer_norm_eps)
      self.ln2 = MLX::NN::LayerNorm.new(dims, eps: layer_norm_eps)
      self.linear1 = MLX::NN::Linear.new(dims, mlp_dims)
      self.linear2 = MLX::NN::Linear.new(mlp_dims, dims)
      self.gelu = MLX::NN::GELU.new
    end

    def call(x, mask)
      attention_out = attention.call(x, x, x, mask)
      add_and_norm = ln1.call(MLX::Core.add(x, attention_out))

      ff = linear1.call(add_and_norm)
      ff = gelu.call(ff)
      ff = linear2.call(ff)
      ln2.call(MLX::Core.add(ff, add_and_norm))
    end
  end

  class TransformerEncoder < MLX::NN::Module
    def initialize(num_layers:, dims:, num_heads:, mlp_dims:, layer_norm_eps:)
      super()
      self.layers = Array.new(num_layers) do
        TransformerEncoderLayer.new(
          dims: dims,
          num_heads: num_heads,
          mlp_dims: mlp_dims,
          layer_norm_eps: layer_norm_eps
        )
      end
    end

    def call(x, mask)
      layers.each do |layer|
        x = layer.call(x, mask)
      end
      x
    end
  end

  class BertEmbeddings < MLX::NN::Module
    def initialize(vocab_size:, hidden_size:, type_vocab_size:, max_position_embeddings:, layer_norm_eps: 1e-12)
      super()
      self.word_embeddings = MLX::NN::Embedding.new(vocab_size, hidden_size)
      self.token_type_embeddings = MLX::NN::Embedding.new(type_vocab_size, hidden_size)
      self.position_embeddings = MLX::NN::Embedding.new(max_position_embeddings, hidden_size)
      self.norm = MLX::NN::LayerNorm.new(hidden_size, eps: layer_norm_eps)
    end

    def call(input_ids, token_type_ids = nil)
      words = word_embeddings.call(input_ids)
      positions = position_ids_for(input_ids)
      position = position_embeddings.call(positions)
      token_type_ids = MLX::Core.zeros_like(input_ids) if token_type_ids.nil?
      token_types = token_type_embeddings.call(token_type_ids)

      norm.call(MLX::Core.add(MLX::Core.add(position, words), token_types))
    end

    private

    def position_ids_for(input_ids)
      sequence_length = input_ids.shape[1]
      MLX::Core.broadcast_to(MLX::Core.arange(sequence_length), input_ids.shape)
    end
  end

  class Bert < MLX::NN::Module
    def initialize(vocab_size:, hidden_size:, type_vocab_size:, max_position_embeddings:,
                   num_hidden_layers:, num_attention_heads:, intermediate_size:, layer_norm_eps: 1e-12)
      super()
      self.embeddings = BertEmbeddings.new(
        vocab_size: vocab_size,
        hidden_size: hidden_size,
        type_vocab_size: type_vocab_size,
        max_position_embeddings: max_position_embeddings,
        layer_norm_eps: layer_norm_eps
      )
      self.encoder = TransformerEncoder.new(
        num_layers: num_hidden_layers,
        dims: hidden_size,
        num_heads: num_attention_heads,
        mlp_dims: intermediate_size,
        layer_norm_eps: layer_norm_eps
      )
      self.pooler = MLX::NN::Linear.new(hidden_size, hidden_size)
    end

    def call(input_ids:, token_type_ids: nil, attention_mask: nil)
      x = embeddings.call(input_ids, token_type_ids)

      if !attention_mask.nil?
        attention_mask = attention_mask.astype(MLX::Core.float32)
        attention_mask = MLX::Core.log(attention_mask)
        attention_mask = MLX::Core.expand_dims(attention_mask, 1)
        attention_mask = MLX::Core.expand_dims(attention_mask, 2)
      end

      y = encoder.call(x, attention_mask)
      [y, pooled_output(y)]
    end

    private

    def pooled_output(sequence_output)
      batch_size = sequence_output.shape[0]
      hidden_size = sequence_output.shape[2]
      cls = MLX::Core.slice(sequence_output, [0, 0, 0], [batch_size, 1, hidden_size])
      cls = MLX::Core.squeeze(cls, 1)
      MLX::Core.tanh(pooler.call(cls))
    end
  end

  module_function

  REQUIRED_CONFIG_KEYS = %w[
    vocab_size
    hidden_size
    type_vocab_size
    max_position_embeddings
    layer_norm_eps
    num_hidden_layers
    num_attention_heads
    intermediate_size
  ].freeze

  def load_model(bert_model:, weights_path:, config_path: nil, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
    if weights_path.nil? || weights_path.to_s.empty? || !File.exist?(weights_path)
      raise ArgumentError, "No model weights found in #{weights_path.inspect}"
    end

    bridge = PythonBridge.new(python_bin: python_bin)
    config = bridge.config(bert_model, config_path: config_path)
    missing = REQUIRED_CONFIG_KEYS.reject { |key| config.key?(key) }
    unless missing.empty?
      raise ArgumentError, "config is missing required key(s): #{missing.join(', ')}"
    end

    model = Bert.new(
      vocab_size: config.fetch("vocab_size"),
      hidden_size: config.fetch("hidden_size"),
      type_vocab_size: config.fetch("type_vocab_size"),
      max_position_embeddings: config.fetch("max_position_embeddings"),
      layer_norm_eps: config.fetch("layer_norm_eps"),
      num_hidden_layers: config.fetch("num_hidden_layers"),
      num_attention_heads: config.fetch("num_attention_heads"),
      intermediate_size: config.fetch("intermediate_size")
    )
    model.load_weights(weights_path)

    tokenizer = HfTokenizer.new(model_name: bert_model, bridge: bridge)
    [model, tokenizer]
  end

  def run(bert_model:, mlx_model:, batch:, config_path: nil, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
    model, tokenizer = load_model(
      bert_model: bert_model,
      weights_path: mlx_model,
      config_path: config_path,
      python_bin: python_bin
    )
    tokens = tokenizer.call(batch)
    model.call(**tokens)
  end
end

if $PROGRAM_NAME == __FILE__
  options = {
    bert_model: "bert-base-uncased",
    mlx_model: "weights/bert-base-uncased.npz",
    text: [],
    config_path: nil,
    python_bin: ENV.fetch("PYTHON_BIN", "python3"),
    json_out: nil
  }

  parser = OptionParser.new do |opts|
    opts.banner = "Usage: ruby bert/model.rb [options]"

    opts.on("--bert-model NAME", String, "Hugging Face BERT model name") { |v| options[:bert_model] = v }
    opts.on("--mlx-model PATH", String, "Path to MLX BERT weights (.npz)") { |v| options[:mlx_model] = v }
    opts.on("--config-path PATH", String, "Optional local config JSON path") { |v| options[:config_path] = v }
    opts.on("--text TEXT", String, "Input text (repeatable)") { |v| options[:text] << v }
    opts.on("--python-bin BIN", String, "Python binary for HF bridge") { |v| options[:python_bin] = v }
    opts.on("--json-out PATH", String, "Optional JSON file for full output tensors") { |v| options[:json_out] = v }
  end

  parser.parse!
  options[:text] = options[:text].compact.reject(&:empty?)
  if options[:text].empty?
    options[:text] = ["This is an example of BERT working in MLX Ruby."]
  end

  output, pooled = BertExample.run(
    bert_model: options[:bert_model],
    mlx_model: options[:mlx_model],
    batch: options[:text],
    config_path: options[:config_path],
    python_bin: options[:python_bin]
  )

  puts "output_shape=#{output.shape.inspect}"
  puts "pooled_shape=#{pooled.shape.inspect}"

  if !options[:json_out].nil? && !options[:json_out].empty?
    payload = { "output" => output.to_a, "pooled" => pooled.to_a }
    File.binwrite(options[:json_out], JSON.generate(payload))
    puts "saved_json=#{options[:json_out]}"
  end
end
