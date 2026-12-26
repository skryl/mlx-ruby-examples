# frozen_string_literal: true

require "zlib"

require File.expand_path("audio", File.dirname(__FILE__))
require File.expand_path("tokenizer", File.dirname(__FILE__))

module WhisperExample
  module Decoding
    module_function

    def compression_ratio(text)
      bytes = text.to_s.encode("UTF-8")
      bytes.bytesize.to_f / [Zlib.deflate(bytes).bytesize, 1].max
    end

    class DecodingOptions
      attr_reader :task,
                  :language,
                  :temperature,
                  :sample_len,
                  :best_of,
                  :beam_size,
                  :patience,
                  :length_penalty,
                  :prompt,
                  :prefix,
                  :suppress_tokens,
                  :suppress_blank,
                  :without_timestamps,
                  :max_initial_timestamp,
                  :fp16

      def initialize(
        task: "transcribe",
        language: nil,
        temperature: 0.0,
        sample_len: nil,
        best_of: nil,
        beam_size: nil,
        patience: nil,
        length_penalty: nil,
        prompt: nil,
        prefix: nil,
        suppress_tokens: "-1",
        suppress_blank: true,
        without_timestamps: false,
        max_initial_timestamp: 1.0,
        fp16: true
      )
        @task = task
        @language = language
        @temperature = temperature
        @sample_len = sample_len
        @best_of = best_of
        @beam_size = beam_size
        @patience = patience
        @length_penalty = length_penalty
        @prompt = prompt
        @prefix = prefix
        @suppress_tokens = suppress_tokens
        @suppress_blank = suppress_blank
        @without_timestamps = without_timestamps
        @max_initial_timestamp = max_initial_timestamp
        @fp16 = fp16
      end
    end

    class DecodingResult
      attr_reader :audio_features,
                  :language,
                  :language_probs,
                  :tokens,
                  :text,
                  :avg_logprob,
                  :no_speech_prob,
                  :temperature,
                  :compression_ratio

      def initialize(
        audio_features:,
        language:,
        language_probs: nil,
        tokens: [],
        text: "",
        avg_logprob: Float::NAN,
        no_speech_prob: Float::NAN,
        temperature: Float::NAN,
        compression_ratio: Float::NAN
      )
        @audio_features = audio_features
        @language = language
        @language_probs = language_probs
        @tokens = tokens
        @text = text
        @avg_logprob = avg_logprob
        @no_speech_prob = no_speech_prob
        @temperature = temperature
        @compression_ratio = compression_ratio
      end
    end

    # Both language detection and decoding accept unbatched or batched mels,
    # as well as features already computed by the acoustic encoder.
    def encode(model, mel)
      batch = mel.ndim == 2 ? MLX::Core.expand_dims(mel, 0) : mel
      return batch if batch.shape.last(2) == [model.dims.n_audio_ctx, model.dims.n_audio_state]

      model.embed_audio(batch)
    end

    def detect_language(model, mel, tokenizer: nil)
      tokenizer ||= TokenizerModule.for_model(model)
      raise ArgumentError, "Language detection requires a multilingual model" unless tokenizer.language

      features = encode(model, mel)
      starts = MLX::Core.full([features.shape[0], 1], tokenizer.sot, MLX::Core.int32)
      logits = MLX::Core.squeeze(model.logits(starts, features), 1).astype(MLX::Core.float32)
      ids = MLX::Core.array(tokenizer.all_language_tokens, MLX::Core.int32)
      language_logits = MLX::Core.take(logits, ids, -1)
      tokens = MLX::Core.take(ids, MLX::Core.argmax(language_logits, -1))
      probabilities = MLX::Core.softmax(language_logits, -1).to_a.map do |row|
        tokenizer.all_language_codes.zip(row).to_h
      end
      mel.ndim == 2 ? [tokens[0], probabilities[0]] : [tokens, probabilities]
    end

    def decode(model, mel, options = nil, **kwargs)
      opts = options.is_a?(DecodingOptions) ? options : DecodingOptions.new(**(options || {}).merge(kwargs))
      validate_options(opts)

      features = encode(model, mel.astype(opts.fp16 ? MLX::Core.float16 : MLX::Core.float32))
      if opts.task == "lang_id" || (model.is_multilingual && !opts.language)
        detected, probabilities = detect_language(model, features)
      end
      results = Array.new(features.shape[0]) do |i|
        language_probs = probabilities&.fetch(i)
        language = language_probs ? language_probs.max_by(&:last).first : (opts.language || "en")
        if opts.task == "lang_id"
          DecodingResult.new(audio_features: features[i], language: language, language_probs: language_probs,
                             tokens: [detected[i].item])
        else
          tokenizer = TokenizerModule.for_model(model, language: language, task: opts.task)
          sampler = Sampler.new(model, tokenizer, opts)
          candidates = Array.new(opts.best_of || 1) { sampler.sample(features[i], language_probs) }
          candidates.max_by do |result|
            length = result.tokens.size + 1
            penalty = opts.length_penalty ? ((5.0 + length) / 6.0)**opts.length_penalty : length
            result.avg_logprob * length / penalty
          end
        end
      end
      mel.ndim == 2 ? results.first : results
    end

    def validate_options(options)
      raise ArgumentError, "Unsupported task" unless %w[transcribe translate lang_id].include?(options.task)
      raise ArgumentError, "Temperature cannot be negative" if options.temperature.negative?
      raise ArgumentError, "sample_len must be positive" if options.sample_len && !options.sample_len.positive?
      raise ArgumentError, "Whisper does not implement beam search" if options.beam_size || options.patience
      if options.best_of && (!options.best_of.positive? || options.temperature.zero?)
        raise ArgumentError, "best_of requires a positive sample count and temperature"
      end
      if options.length_penalty && !options.length_penalty.between?(0, 1)
        raise ArgumentError, "length_penalty must be between 0 and 1"
      end
    end

    class Sampler
      def initialize(model, tokenizer, options)
        @model = model
        @tokenizer = tokenizer
        @options = options
        @size = model.dims.n_vocab
        @context = model.dims.n_text_ctx
        @sample_len = options.sample_len || @context / 2
        @initial = initial_tokens
        @ids = MLX::Core.arange(0, @size, 1, MLX::Core.int32)
        @suppress = suppression_mask
        @blank = mask_for(tokenizer.encode(" ") + [tokenizer.eot]) if options.suppress_blank
      end

      def sample(features, language_probs)
        tokens = []
        cache = nil
        audio = MLX::Core.expand_dims(features, 0)
        input = MLX::Core.array([@initial], MLX::Core.int32)
        total = 0.0
        no_speech_prob = nil
        [@sample_len, @context - @initial.size + 1].min.times do
          logits, cache, = @model.decoder.call(input, audio, kv_cache: cache)
          if tokens.empty?
            start = logits[0, @initial.index(@tokenizer.sot)].astype(MLX::Core.float32)
            no_speech_prob = MLX::Core.softmax(start, -1)[@tokenizer.no_speech].item
          end

          scores = logits[0, logits.shape[1] - 1].astype(MLX::Core.float32) + @suppress
          scores = scores + @blank if tokens.empty? && @blank
          scores = apply_timestamp_rules(scores, tokens) if @tokenizer.timestamp_begin < @size
          choice = if @options.temperature.zero?
                     MLX::Core.argmax(scores)
                   else
                     MLX::Core.categorical(scores / @options.temperature)
                   end
          logprob = MLX::Core.take(scores, choice) - MLX::Core.logsumexp(scores)
          MLX::Core.eval(choice, logprob)
          raise ArgumentError, "All Whisper token scores are masked or nonfinite" unless logprob.item.finite?

          total += logprob.item
          id = choice.item
          break if id == @tokenizer.eot

          tokens << id
          input = MLX::Core.reshape(choice.astype(MLX::Core.int32), [1, 1])
        end
        text = @tokenizer.decode(tokens.select { |id| id < @tokenizer.eot }).strip
        DecodingResult.new(
          audio_features: features, language: @tokenizer.language || "en", language_probs: language_probs,
          tokens: tokens, text: text, avg_logprob: total / (tokens.size + 1), no_speech_prob: no_speech_prob,
          temperature: @options.temperature, compression_ratio: Decoding.compression_ratio(text)
        )
      end

      private

      def initial_tokens
        start = @options.without_timestamps ? @tokenizer.sot_sequence_including_notimestamps : @tokenizer.sot_sequence
        prefix = encode_prompt(@options.prefix).last([@context / 2 - @sample_len, 0].max)
        prompt = encode_prompt(@options.prompt).last([@context / 2 - 1, 0].max)
        prompt.unshift(@tokenizer.sot_prev) unless prompt.empty?
        initial = prompt + start + prefix
        raise ArgumentError, "Whisper prompt exceeds context length" if initial.size > @context

        initial
      end

      def encode_prompt(text)
        text.is_a?(String) ? @tokenizer.encode(" " + text.strip) : Array(text)
      end

      def mask_for(ids)
        values = Array.new(@size, 0.0)
        ids.each { |id| values[id] = -Float::INFINITY if id.between?(0, @size - 1) }
        MLX::Core.array(values, MLX::Core.float32)
      end

      def suppression_mask
        suppress = @options.suppress_tokens
        ids = suppress.is_a?(String) ? suppress.split(",").map { |s| Integer(s) } : Array(suppress).dup
        ids.concat(@tokenizer.non_speech_tokens) if ids.delete(-1)
        ids.concat([@tokenizer.transcribe, @tokenizer.translate, @tokenizer.sot, @tokenizer.sot_prev,
                    @tokenizer.sot_lm, @tokenizer.no_speech, @tokenizer.no_timestamps])
        mask_for(ids)
      end

      def apply_timestamp_rules(scores, generated)
        first = @tokenizer.timestamp_begin
        timestamp = MLX::Core.greater_equal(@ids, first)
        return MLX::Core.where(timestamp, -Float::INFINITY, scores) if @options.without_timestamps

        if generated.empty?
          scores = MLX::Core.where(timestamp, scores, -Float::INFINITY)
          if @options.max_initial_timestamp
            latest = first + (@options.max_initial_timestamp * Audio::TOKENS_PER_SECOND).round
            scores = MLX::Core.where(MLX::Core.greater(@ids, latest), -Float::INFINITY, scores)
          end
          return scores
        end

        # Timestamp pairs delimit segments. Once a pair is closed, the next
        # token must be text, and each segment must have a positive duration.
        last_timestamp = generated.reverse_each.find { |id| id >= first }
        if generated.last >= first
          if generated.length < 2 || generated[-2] >= first
            return MLX::Core.where(timestamp, -Float::INFINITY, scores)
          end
          scores = MLX::Core.where(MLX::Core.less(@ids, @tokenizer.eot), -Float::INFINITY, scores)
        elsif last_timestamp
          last_timestamp += 1
        end
        if last_timestamp
          earlier = MLX::Core.logical_and(timestamp, MLX::Core.less(@ids, last_timestamp))
          scores = MLX::Core.where(earlier, -Float::INFINITY, scores)
        end

        # Compare combined timestamp probability with the most likely text token.
        mass = MLX::Core.logsumexp(MLX::Core.slice(scores, [first], [@size]))
        best_text = MLX::Core.slice(scores, [0], [first]).max
        force_time = MLX::Core.logical_and(MLX::Core.greater(mass, best_text), MLX::Core.less(@ids, first))
        MLX::Core.where(force_time, -Float::INFINITY, scores)
      end
    end
  end
end
