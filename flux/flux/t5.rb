# frozen_string_literal: true

require "mlx"
require "mlx/dsl"

require_relative "../../t5/model"

module FluxExample
  class T5Config
    include MLX::DSL::ConfigSchema

    field :vocab_size, Integer, default: 32_128
    field :num_layers, Integer, default: 8
    field :num_heads, Integer, default: 8
    field :relative_attention_num_buckets, Integer, default: 32
    field :d_kv, Integer, default: 64
    field :d_model, Integer, default: 1024
    field :feed_forward_proj, String, default: "gelu"
    field :tie_word_embeddings, [TrueClass, FalseClass], default: false
    field :d_ff, Integer, default: ->(cfg) { cfg.d_model * 4 }
    field :num_decoder_layers, Integer, default: ->(cfg) { cfg.num_layers }
    field :relative_attention_max_distance, Integer, default: 128
    field :layer_norm_epsilon, [Integer, Float], default: 1e-6

    def self.from_dict(config)
      p = config.transform_keys(&:to_s)
      from_hash(
        vocab_size: p.fetch("vocab_size"),
        num_layers: p.fetch("num_layers"),
        num_heads: p.fetch("num_heads"),
        relative_attention_num_buckets: p.fetch("relative_attention_num_buckets"),
        d_kv: p.fetch("d_kv"),
        d_model: p.fetch("d_model"),
        feed_forward_proj: p.fetch("feed_forward_proj"),
        tie_word_embeddings: p.fetch("tie_word_embeddings"),
        d_ff: p.fetch("d_ff", 4 * p.fetch("d_model")),
        num_decoder_layers: p.fetch("num_decoder_layers", p.fetch("num_layers")),
        relative_attention_max_distance: p.fetch("relative_attention_max_distance", 128),
        layer_norm_epsilon: p.fetch("layer_norm_epsilon", 1e-6)
      )
    end
  end

  class T5Encoder < MLX::NN::Module
    attr_reader :config

    def initialize(config)
      super()
      @config = config
      self.wte = MLX::NN::Embedding.new(config.vocab_size, config.d_model)
      # FLUX uses the bidirectional T5 encoder with a shared position bias.
      self.encoder = T5Example::TransformerEncoder.new(config)
    end

    def sanitize(weights)
      self.class.weight_mapper.apply(weights)
    end

    def self.weight_mapper
      @weight_mapper ||= MLX::DSL.weight_map do
        rename ".block." => ".layers."
        rename ".k." => ".key_proj."
        rename ".o." => ".out_proj."
        rename ".q." => ".query_proj."
        rename ".v." => ".value_proj."
        rename "shared." => "wte."
        rename "lm_head." => "lm_head.linear."
        rename ".layer.0.layer_norm." => ".ln1."
        rename ".layer.1.layer_norm." => ".ln2."
        rename ".layer.2.layer_norm." => ".ln3."
        rename ".final_layer_norm." => ".ln."
        rename "layers.0.layer.0.SelfAttention.relative_attention_bias." => "relative_attention_bias.embeddings."
        rename ".layer.0.SelfAttention." => ".attention."
        rename ".layer.1.DenseReluDense." => ".dense."
      end
    end

    def call(inputs)
      encoder.call(wte.call(inputs))
    end
  end
end
