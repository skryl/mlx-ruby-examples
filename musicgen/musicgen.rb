# frozen_string_literal: true

require "json"
require "open3"
require "pathname"

require "mlx"
require "mlx/dsl"

require_relative "encodec"
require_relative "t5"
require_relative "pretrained"

module MusicGenExample
  SNAPSHOT_SCRIPT = Pathname.new(__dir__).join("python", "snapshot_download.py").to_s
  EXTRACT_SCRIPT = Pathname.new(__dir__).join("python", "extract_state_dict.py").to_s

  class TextEncoderConfig
    include MLX::DSL::ConfigSchema

    field :_name_or_path, String, default: "google/flan-t5-small"
    field :d_model, Integer, default: 512
    field :vocab_size, Integer, default: 2048
    field :max_length, Integer, default: 32

    def self.from_hash(raw)
      super(raw.transform_keys(&:to_sym).slice(*config_schema_fields.keys))
    end
  end

  class AudioEncoderConfig
    include MLX::DSL::ConfigSchema

    field :_name_or_path, String, default: "facebook/encodec_32khz"
    field :codebook_size, Integer, default: 1024
    field :sampling_rate, Integer, default: 32_000

    def self.from_hash(raw)
      super(raw.transform_keys(&:to_sym).slice(*config_schema_fields.keys))
    end
  end

  class DecoderConfig
    include MLX::DSL::ConfigSchema

    field :num_codebooks, Integer, default: 4
    field :bos_token_id, Integer, default: 1024
    field :hidden_size, Integer, default: 256
    field :num_attention_heads, Integer, default: 8
    field :ffn_dim, Integer, default: 1024
    field :num_hidden_layers, Integer, default: 6

    def self.from_hash(raw)
      data = raw.transform_keys(&:to_s)
      new(
        num_codebooks: data.fetch("num_codebooks", 4),
        bos_token_id: data.fetch("bos_token_id", 1024),
        hidden_size: data.fetch("hidden_size", 256),
        num_attention_heads: data.fetch("num_attention_heads", 8),
        ffn_dim: data.fetch("ffn_dim", data.fetch("hidden_size", 256) * 4),
        num_hidden_layers: data.fetch("num_hidden_layers", 6)
      )
    end
  end

  class MusicGenConfig
    include MLX::DSL::ConfigSchema

    field :text_encoder, [TextEncoderConfig, Hash], required: true
    field :audio_encoder, [AudioEncoderConfig, Hash], required: true
    field :decoder, [DecoderConfig, Hash], required: true

    def self.from_hash(raw)
      data = raw.transform_keys(&:to_s)
      text = data.fetch("text_encoder", {})
      audio = data.fetch("audio_encoder", {})
      decoder = data.fetch("decoder", {})
      new(
        text_encoder: text.is_a?(TextEncoderConfig) ? text : TextEncoderConfig.from_hash(text),
        audio_encoder: audio.is_a?(AudioEncoderConfig) ? audio : AudioEncoderConfig.from_hash(audio),
        decoder: decoder.is_a?(DecoderConfig) ? decoder : DecoderConfig.from_hash(decoder)
      )
    end
  end

  class TextTokenizer
    attr_reader :max_length, :vocab_size

    def initialize(vocab_size: 2048, max_length: 32)
      @vocab_size = vocab_size
      @max_length = max_length
    end

    def encode(text)
      texts = text.is_a?(Array) ? text : [text]
      token_ids = texts.map do |item|
        bytes = item.to_s.bytes.take(max_length)
        ids = bytes.map { |b| (b % (vocab_size - 1)) + 1 }
        ids.fill(0, ids.length...max_length)
        ids
      end
      MLX::Core.array(token_ids, MLX::Core.int32)
    end
  end

  class TextConditioner < MLX::NN::Module
    attr_reader :tokenizer

    def initialize(_t5_name, input_dim, output_dim, vocab_size: 2048, max_length: 32, text_encoder: nil)
      super()
      if text_encoder
        @t5, @tokenizer = text_encoder
      else
        # Keep the reduced, offline model usable without external weights.
        @tokenizer = TextTokenizer.new(vocab_size: vocab_size, max_length: max_length)
        self.token_embedding = MLX::NN::Embedding.new(vocab_size, input_dim)
      end
      self.output_proj = MLX::NN::Linear.new(input_dim, output_dim)
    end

    def call(text)
      ids = tokenizer.encode(text)
      features = @t5 ? @t5.encode(MLX::Core.array([ids], MLX::Core.int32)) : token_embedding.call(ids)
      output_proj.call(features)
    end
  end

  class KVCache
    attr_reader :n_kv_heads, :k_head_dim, :v_head_dim, :keys, :values, :offset

    def initialize(head_dim, n_kv_heads)
      @n_kv_heads = n_kv_heads
      if head_dim.is_a?(Integer)
        @k_head_dim = head_dim
        @v_head_dim = head_dim
      elsif head_dim.is_a?(Array) && head_dim.length == 2
        @k_head_dim = head_dim[0]
        @v_head_dim = head_dim[1]
      else
        raise ArgumentError, "head_dim must be an Integer or [k_dim, v_dim]"
      end

      @keys = nil
      @values = nil
      @offset = 0
    end

    def update_and_fetch(keys, values)
      if @keys.nil?
        @keys = keys
        @values = values
      else
        @keys = MLX::Core.concatenate([@keys, keys], 2)
        @values = MLX::Core.concatenate([@values, values], 2)
      end
      @offset += keys.shape[2]
      [@keys, @values]
    end

    def state
      [@keys, @values]
    end
  end

  class MultiHeadAttention < MLX::NN::Module
    def initialize(dim, n_heads)
      super()
      @n_heads = n_heads
      @head_dim = dim / n_heads
      @scale = @head_dim**-0.5

      self.q_proj = MLX::NN::Linear.new(dim, dim, bias: false)
      self.k_proj = MLX::NN::Linear.new(dim, dim, bias: false)
      self.v_proj = MLX::NN::Linear.new(dim, dim, bias: false)
      self.out_proj = MLX::NN::Linear.new(dim, dim, bias: false)
    end

    def call(queries, keys, values, mask: nil, cache: nil)
      b, lq, d = queries.shape
      lk = keys.shape[1]

      queries = q_proj.call(queries)
      keys = k_proj.call(keys)
      values = v_proj.call(values)

      queries = MLX::Core.transpose(MLX::Core.reshape(queries, [b, lq, @n_heads, @head_dim]), [0, 2, 1, 3])
      keys = MLX::Core.transpose(MLX::Core.reshape(keys, [b, lk, @n_heads, @head_dim]), [0, 2, 1, 3])
      values = MLX::Core.transpose(MLX::Core.reshape(values, [b, lk, @n_heads, @head_dim]), [0, 2, 1, 3])

      unless cache.nil?
        if cache.respond_to?(:update_and_fetch)
          keys, values = cache.update_and_fetch(keys, values)
        else
          key_cache, value_cache = cache
          unless key_cache.nil? || value_cache.nil?
            keys = MLX::Core.concatenate([key_cache, keys], 2)
            values = MLX::Core.concatenate([value_cache, values], 2)
          end
        end
      end

      output = MLX::Core.scaled_dot_product_attention(queries, keys, values, @scale, mask)
      output = MLX::Core.transpose(output, [0, 2, 1, 3])
      output = MLX::Core.reshape(output, [b, lq, d])
      projected = out_proj.call(output)
      cache.nil? ? projected : [projected, [keys, values]]
    end
  end

  class TransformerBlock < MLX::NN::Module
    def initialize(config)
      super()
      hidden = config.decoder.hidden_size
      n_heads = config.decoder.num_attention_heads

      self.self_attn = MultiHeadAttention.new(hidden, n_heads)
      self.cross_attn = MultiHeadAttention.new(hidden, n_heads)
      self.linear1 = MLX::NN::Linear.new(hidden, config.decoder.ffn_dim, bias: false)
      self.linear2 = MLX::NN::Linear.new(config.decoder.ffn_dim, hidden, bias: false)

      self.norm1 = MLX::NN::LayerNorm.new(hidden, eps: 1e-5)
      self.norm_cross = MLX::NN::LayerNorm.new(hidden, eps: 1e-5)
      self.norm2 = MLX::NN::LayerNorm.new(hidden, eps: 1e-5)
    end

    def call(x, conditioning:, mask: nil, cache: nil)
      xn = norm1.call(x)
      self_out = self_attn.call(xn, xn, xn, mask: mask, cache: cache)
      if self_out.is_a?(Array) && self_out.length == 2
        attn_out, next_cache = self_out
      else
        attn_out = self_out
        next_cache = cache
      end
      x = MLX::Core.add(x, attn_out)
      xn = norm_cross.call(x)
      x = MLX::Core.add(x, cross_attn.call(xn, conditioning, conditioning, mask: mask, cache: nil))
      xn = norm2.call(x)
      x = MLX::Core.add(x, linear2.call(MLX::NN.gelu(linear1.call(xn))))
      cache.nil? ? x : [x, next_cache]
    end
  end

  def self.top_k_sampling(logits, top_k, temperature, axis: -1)
    raise ArgumentError, "temperature must be nonnegative" if temperature.negative?
    return MLX::Core.expand_dims(MLX::Core.argmax(logits, axis), axis) if temperature.zero? || top_k == 1

    dim = logits.shape[axis]
    scaled = logits.astype(MLX::Core.float32) / temperature
    if top_k <= 0 || top_k >= dim
      return MLX::Core.expand_dims(MLX::Core.categorical(scaled, axis), axis)
    end

    sorted_indices = MLX::Core.argsort(scaled, axis)
    keep = MLX::Core.arange(dim - top_k, dim, 1, MLX::Core.int32)
    top_indices = MLX::Core.take(sorted_indices, keep, axis)
    top_logits = MLX::Core.take_along_axis(scaled, top_indices, axis)
    selected = MLX::Core.categorical(top_logits, axis)
    MLX::Core.take_along_axis(top_indices, MLX::Core.expand_dims(selected, axis), axis)
  end

  def self.create_sin_embedding(positions, dim, max_period: 10_000.0)
    raise ArgumentError, "dim must be even" unless (dim % 2).zero?

    half_dim = dim / 2
    adim = MLX::Core.reshape(MLX::Core.arange(0, half_dim, 1, MLX::Core.float32), [1, 1, half_dim])
    pos = positions.respond_to?(:shape) ? positions.astype(MLX::Core.float32) : MLX::Core.array(positions.to_f, MLX::Core.float32)
    denom = MLX::Core.power(max_period.to_f, MLX::Core.divide(adim, [half_dim - 1, 1].max.to_f))
    phase = MLX::Core.divide(pos, denom)
    MLX::Core.concatenate([MLX::Core.cos(phase), MLX::Core.sin(phase)], -1)
  end

  class MusicGen < MLX::NN::Module
    extend Pretrained

    attr_reader :audio_decoder,
                :num_codebooks,
                :codebook_size,
                :bos_token_id,
                :hidden_size,
                :num_attention_heads,
                :sampling_rate

    def initialize(config, audio_decoder: nil, text_encoder: nil)
      super()
      @config = config.is_a?(MusicGenConfig) ? config : MusicGenConfig.from_hash(config)

      @num_codebooks = @config.decoder.num_codebooks
      @codebook_size = @config.audio_encoder.codebook_size
      @bos_token_id = @config.decoder.bos_token_id
      @hidden_size = @config.decoder.hidden_size
      @num_attention_heads = @config.decoder.num_attention_heads
      @sampling_rate = @config.audio_encoder.sampling_rate

      self.text_conditioner = TextConditioner.new(
        @config.text_encoder._name_or_path,
        @config.text_encoder.d_model,
        @hidden_size,
        vocab_size: @config.text_encoder.vocab_size,
        max_length: @config.text_encoder.max_length,
        text_encoder: text_encoder
      )

      self.emb = Array.new(@num_codebooks) { MLX::NN::Embedding.new(@codebook_size + 1, @hidden_size) }
      self.layers = Array.new(@config.decoder.num_hidden_layers) { TransformerBlock.new(@config) }
      self.out_norm = MLX::NN::LayerNorm.new(@hidden_size, eps: 1e-5)
      self.linears = Array.new(@num_codebooks) { MLX::NN::Linear.new(@hidden_size, @codebook_size, bias: false) }

      @audio_decoder = if audio_decoder.nil?
                             enc_cfg = EncodecExample::EncodecConfig.new(
                               audio_channels: 1,
                               num_filters: 16,
                               hidden_size: @hidden_size,
                               codebook_size: @codebook_size,
                               codebook_dim: @hidden_size,
                               upsampling_ratios: [2, 2],
                               target_bandwidths: [400.0],
                               num_lstm_layers: 1,
                               num_residual_layers: 1,
                               sampling_rate: @sampling_rate,
                               normalize: false
                             )
                             EncodecExample::EncodecModel.new(enc_cfg)
                           else
                             audio_decoder
                           end
    end

    def call(audio_tokens, conditioning, cache: nil)
      x = nil
      num_codebooks.times do |k|
        tok = MLX::Core.squeeze(MLX::Core.take(audio_tokens, MLX::Core.array([k], MLX::Core.int32), -1), -1)
        emb_k = emb[k].call(tok)
        x = x.nil? ? emb_k : MLX::Core.add(x, emb_k)
      end

      offset = if cache.nil?
        0
      elsif cache.respond_to?(:offset)
        MLX::DSL::Positions.offset_from_cache(cache, layer: 0)
      elsif cache.is_a?(Array) && !cache.empty? && cache[0].respond_to?(:offset)
        cache[0].offset
      else
        MLX::DSL::Positions.offset_from_cache(cache, layer: 0)
      end
      pos_emb = MusicGenExample.create_sin_embedding(offset, hidden_size)
      x = MLX::Core.add(x, pos_emb.astype(x.dtype))

      if cache.nil?
        x = MLX::DSL.run_stack(layers, x, conditioning: conditioning, mask: nil)
      else
        x, = MLX::DSL.run_stack(layers, x, conditioning: conditioning, mask: nil, cache: cache)
      end

      x = out_norm.call(x)
      logits = num_codebooks.times.map { |k| linears[k].call(x) }
      MLX::Core.stack(logits, -1)
    end

    def generate(text, max_steps: 200, top_k: 250, temp: 1.0, guidance_coef: 3.0)
      conditioning = text_conditioner.call(text)
      conditioning = MLX::Core.concatenate([conditioning, MLX::Core.zeros_like(conditioning)], 0)

      cache = MLX::DSL::KVCache.new(num_layers: layers.length)

      current = MLX::Core.full([1, 1, num_codebooks], bos_token_id, MLX::Core.int32)
      generated = []

      frames = max_steps - num_codebooks + 1
      raise ArgumentError, "max_steps must cover all codebooks" unless frames.positive?

      codebooks = MLX::Core.arange(0, num_codebooks, 1, MLX::Core.int32)
      max_steps.times do |step|
        audio_input = MLX::Core.concatenate([current, current], 0)
        logits = call(audio_input, conditioning, cache: cache)

        cond_logits = MLX::Core.slice(logits, [0, 0, 0, 0], [1, logits.shape[1], logits.shape[2], logits.shape[3]])
        uncond_logits = MLX::Core.slice(logits, [1, 0, 0, 0], [2, logits.shape[1], logits.shape[2], logits.shape[3]])
        guided = MLX::Core.add(
          uncond_logits,
          MLX::Core.multiply(MLX::Core.subtract(cond_logits, uncond_logits), guidance_coef.to_f)
        )

        token = MusicGenExample.top_k_sampling(guided, top_k, temp, axis: -2)
        token = MLX::Core.squeeze(token, -2).astype(MLX::Core.int32)

        # Codebook k starts k steps after the first one.
        active = MLX::Core.logical_and(MLX::Core.less_equal(codebooks, step), MLX::Core.greater(codebooks, step - frames))
        current = MLX::Core.where(active, token, bos_token_id)
        generated << current
        MLX::Core.eval(current)
      end

      sequence = MLX::Core.concatenate(generated, 1)
      aligned = Array.new(num_codebooks) do |index|
        shifted = MLX::Core.slice(sequence, [0, index, index], [1, index + frames, index + 1])
        MLX::Core.squeeze(shifted, 2)
      end
      codes = MLX::Core.stack(aligned, 1)
      audio = audio_decoder.decode(codes, [nil])
      MLX::Core.squeeze(audio, 0)
    end

    def self.sanitize(weights)
      renamed = weight_mapper.apply(weights)
      out = {}
      renamed.each do |key, arr|
        k = key.to_s

        if k.include?("in_proj_weight") && arr.shape.length == 2
          dim = arr.shape[0] / 3
          base = k.sub("in_proj_weight", "")
          out["#{base}q_proj.weight"] = MLX::Core.slice(arr, [0, 0], [dim, arr.shape[1]])
          out["#{base}k_proj.weight"] = MLX::Core.slice(arr, [dim, 0], [dim * 2, arr.shape[1]])
          out["#{base}v_proj.weight"] = MLX::Core.slice(arr, [dim * 2, 0], [arr.shape[0], arr.shape[1]])
          next
        end

        out[k] = arr
      end
      out
    end

    def self.weight_mapper
      @weight_mapper ||= MLX::DSL.weight_map do
        strip_prefix "transformer."
        rename "cross_attention" => "cross_attn"
        rename "condition_provider.conditioners.description" => "text_conditioner"
      end
    end
  end

  module_function

  def snapshot_download(repo_id, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
    stdout, stderr, status = Open3.capture3(python_bin, SNAPSHOT_SCRIPT, repo_id.to_s)
    raise "Failed to download snapshot for #{repo_id}: #{stderr}" unless status.success?

    Pathname.new(stdout.strip)
  end

  def extract_state_dict(bin_path, out_path, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
    stdout, stderr, status = Open3.capture3(python_bin, EXTRACT_SCRIPT, bin_path.to_s, out_path.to_s)
    raise "Failed to extract state dict: #{stderr}" unless status.success?

    Pathname.new(stdout.strip)
  end
end
