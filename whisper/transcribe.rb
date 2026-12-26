# frozen_string_literal: true

require File.expand_path("audio", File.dirname(__FILE__))
require File.expand_path("decoding", File.dirname(__FILE__))
require File.expand_path("load_models", File.dirname(__FILE__))
require File.expand_path("timing", File.dirname(__FILE__))
require File.expand_path("tokenizer", File.dirname(__FILE__))

module WhisperExample
  module Transcribe
    module_function

    def format_timestamp(seconds)
      ms = (seconds.to_f * 1000.0).round
      hours = ms / 3_600_000
      ms -= hours * 3_600_000
      minutes = ms / 60_000
      ms -= minutes * 60_000
      secs = ms / 1000
      ms -= secs * 1000
      prefix = hours.positive? ? format("%02d:", hours) : ""
      format("%s%02d:%02d.%03d", prefix, minutes, secs, ms)
    end

    def get_end(segments)
      return nil if segments.empty?

      segments[-1]["end"]
    end

    class ModelHolder
      @model = nil
      @model_path = nil

      class << self
        attr_accessor :model, :model_path

        def get_model(path_or_hf_repo, dtype)
          if model.nil? || model_path != [path_or_hf_repo, dtype]
            self.model = LoadModels.load_model(path_or_hf_repo, dtype: dtype)
            self.model_path = [path_or_hf_repo, dtype]
          end
          model
        end
      end
    end

    def transcribe(
      audio,
      path_or_hf_repo: "mlx-community/whisper-tiny",
      verbose: nil,
      temperature: [0.0, 0.2, 0.4],
      compression_ratio_threshold: 2.4,
      logprob_threshold: -1.0,
      no_speech_threshold: 0.6,
      condition_on_previous_text: true,
      initial_prompt: nil,
      word_timestamps: false,
      prepend_punctuations: "\"'“¿([{-",
      append_punctuations: "\"'.。,，!！?？:：”)]}、",
      clip_timestamps: "0",
      hallucination_silence_threshold: nil,
      **decode_options
    )
      dtype = decode_options.fetch(:fp16, true) ? MLX::Core.float16 : MLX::Core.float32
      model = ModelHolder.get_model(path_or_hf_repo, dtype)
      window = model.dims.n_audio_ctx * 2
      mel = Audio.log_mel_spectrogram(audio, n_mels: model.dims.n_mels, padding: window * Audio::HOP_LENGTH)
      content_frames = mel.shape[0] - window
      intervals = clip_frames(clip_timestamps, content_frames)
      language = decode_options[:language]
      if model.is_multilingual && language.nil? && !intervals.empty?
        first = intervals.first.first
        _, probs = model.detect_language(Audio.slice_axis(mel, 0, first, first + window).astype(dtype))
        language = probs.max_by(&:last).first
      end

      tokenizer = TokenizerModule.for_model(model, language: language, task: decode_options.fetch(:task, "transcribe"))
      language = tokenizer.language || "en"
      temperatures = Array(temperature)
      raise ArgumentError, "Provide at least one decoding temperature" if temperatures.empty?

      segments = []
      intervals.each do |start, stop|
        prompt = initial_prompt ? tokenizer.encode(" " + initial_prompt.strip) : []
        start.step(stop - 1, window) do |seek|
          length = [window, stop - seek].min
          chunk = Audio.slice_axis(mel, 0, seek, seek + length)
          chunk = Audio.pad_or_trim(chunk, length: window, axis: 0).astype(dtype)
          features = MLX::Core.squeeze(model.embed_audio(MLX::Core.expand_dims(chunk, 0)), 0)
          result = nil
          temperatures.each do |t|
            kwargs = decode_options.merge(language: language, temperature: t, prompt: prompt)
            kwargs.delete(:best_of) if t.zero?
            result = model.decode(features, **kwargs)
            repetitive = compression_ratio_threshold && result.compression_ratio > compression_ratio_threshold
            uncertain = logprob_threshold && result.avg_logprob < logprob_threshold
            silent = no_speech_threshold && result.no_speech_prob > no_speech_threshold
            break if (silent && uncertain) || !(repetitive || uncertain)
          end

          if no_speech_threshold && result.no_speech_prob > no_speech_threshold
            next unless logprob_threshold && result.avg_logprob > logprob_threshold
          end

          current = split_segments(result, tokenizer, seek, length)
          if word_timestamps && !current.empty?
            Timing.add_word_timestamps(
              segments: current, model: model, tokenizer: tokenizer, mel: chunk, num_frames: length,
              prepend_punctuations: prepend_punctuations, append_punctuations: append_punctuations,
              last_speech_timestamp: get_end(segments) || 0.0
            )
            if hallucination_silence_threshold
              current.reject! do |segment|
                words = segment.fetch("words")
                next false if words.empty?

                gap = words.first.fetch("start") - (get_end(segments) || 0.0)
                gap > hallucination_silence_threshold && words.first(8).all? { |word| word["probability"] < 0.15 }
              end
            end
          end
          current.each do |segment|
            segment["id"] = segments.length
            segments << segment
            if verbose
              puts "[#{format_timestamp(segment['start'])} --> #{format_timestamp(segment['end'])}] #{segment['text']}"
            end
          end
          prompt = if condition_on_previous_text && result.temperature <= 0.5
                     (prompt + current.flat_map { |segment| segment["tokens"] }).last(model.dims.n_text_ctx / 2)
                   else
                     []
                   end
        end
      end
      { "text" => segments.map { |segment| segment["text"] }.join, "segments" => segments, "language" => language }
    end

    def clip_frames(timestamps, count)
      times = timestamps.is_a?(String) ? timestamps.split(",") : Array(timestamps)
      frames = times.map { |value| (Float(value) * Audio::FRAMES_PER_SECOND).round.clamp(0, count) }
      frames << 0 if frames.empty?
      frames << count if frames.length.odd?
      raise ArgumentError, "Clip times must be ordered" unless frames.each_cons(2).all? { |a, b| a <= b }

      frames.each_slice(2).reject { |start, stop| start == stop }
    end

    def split_segments(result, tokenizer, seek, length)
      offset = seek.to_f / Audio::FRAMES_PER_SECOND
      duration = length.to_f / Audio::FRAMES_PER_SECOND
      start = 0.0
      pending = []
      segments = []
      # A timestamp closes the preceding text and starts the next span.
      (result.tokens + [nil]).each do |id|
        if id && id < tokenizer.timestamp_begin
          pending << id if id < tokenizer.eot
          next
        end
        finish = id ? ((id - tokenizer.timestamp_begin).to_f / Audio::TOKENS_PER_SECOND).clamp(start, duration) : duration
        text = tokenizer.decode(pending)
        if finish > start && !text.strip.empty?
          segments << {
            "seek" => seek, "start" => offset + start, "end" => offset + finish,
            "tokens" => pending, "text" => text, "temperature" => result.temperature,
            "avg_logprob" => result.avg_logprob, "compression_ratio" => result.compression_ratio,
            "no_speech_prob" => result.no_speech_prob
          }
        end
        start = finish
        pending = []
      end
      segments
    end
  end
end
