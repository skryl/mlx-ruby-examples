# frozen_string_literal: true

require File.expand_path("audio", File.dirname(__FILE__))

module WhisperExample
  module Timing
    module_function

    WordTiming = Struct.new(:word, :tokens, :start, :end, :probability, keyword_init: true)

    def median_filter(x, width)
      raise ArgumentError, "Median width must be positive and odd" unless width.positive? && width.odd?

      half = width / 2
      length = x.shape.last
      return x if half.zero? || length <= half

      rows = MLX::Core.reshape(x, [-1, length])
      left = MLX::Core.arange(half, 0, -1, MLX::Core.int32)
      right = MLX::Core.arange(length - 2, length - half - 2, -1, MLX::Core.int32)
      padded = MLX::Core.concatenate([MLX::Core.take(rows, left, 1), rows, MLX::Core.take(rows, right, 1)], 1)
      windows = MLX::Core.as_strided(padded, [rows.shape[0], length, width], [padded.shape[1], 1, 1])
      MLX::Core.reshape(MLX::Core.median(windows, -1), x.shape)
    end

    # Dynamic time warping. Keep two cost rows and one direction per cell.
    def dtw(matrix)
      rows = matrix.to_a
      return [[], []] if rows.empty? || rows.first.empty?

      width = rows.first.size
      costs = [0.0] + Array.new(width, Float::INFINITY)
      trace = rows.map do |row|
        previous = costs
        costs = Array.new(width + 1, Float::INFINITY)
        row.each_with_index.map do |value, col|
          diagonal = previous[col]
          up = previous[col + 1]
          left = costs[col]
          best = [diagonal, up, left].min
          costs[col + 1] = best + value
          best == left ? 2 : (best == up ? 1 : 0)
        end
      end
      i = rows.length - 1
      j = width - 1
      tokens = []
      frames = []
      while i >= 0 && j >= 0
        tokens << i
        frames << j
        direction = trace[i][j]
        i -= 1 unless direction == 2
        j -= 1 unless direction == 1
      end
      [tokens.reverse, frames.reverse]
    end

    def find_alignment(model, tokenizer, text_tokens, mel, num_frames, medfilt_width: 7, qk_scale: 1.0)
      return [] if text_tokens.empty?

      offset = tokenizer.sot_sequence.size
      ids = tokenizer.sot_sequence_including_notimestamps + text_tokens + [tokenizer.eot]
      mel = Audio.pad_or_trim(mel, length: model.dims.n_audio_ctx * 2, axis: 0)
      logits, attention = model.forward_with_cross_qk(MLX::Core.expand_dims(mel, 0), MLX::Core.array([ids], MLX::Core.int32))
      scores = MLX::Core.slice(logits[0], [offset, 0], [offset + text_tokens.size, tokenizer.eot])
      probs = MLX::Core.softmax(scores.astype(MLX::Core.float32), -1)
      selected = MLX::Core.expand_dims(MLX::Core.array(text_tokens, MLX::Core.int32), 1)
      confidence = MLX::Core.take_along_axis(probs, selected, 1).to_a.flatten

      frames = (num_frames / 2).clamp(1, model.dims.n_audio_ctx)
      heads = model.alignment_heads.to_a.map { |layer, head| attention.fetch(layer)[0, head] }
      return [] if heads.empty?

      weights = MLX::Core.slice(MLX::Core.stack(heads), [0, 0, 0], [heads.size, ids.size, frames])
      weights = MLX::Core.softmax(weights.astype(MLX::Core.float32) * qk_scale, -1)
      centered = weights - MLX::Core.mean(weights, 1, true)
      normalized = centered / MLX::Core.sqrt(MLX::Core.mean(centered.square, 1, true) + 1e-12)
      average = MLX::Core.mean(median_filter(normalized, medfilt_width), 0)
      matrix = MLX::Core.slice(average, [offset, 0], [ids.length - 1, frames])
      token_idx, frame_idx = dtw(-matrix)
      jumps = []
      token_idx.zip(frame_idx) { |token, frame| jumps[token] ||= frame.to_f / Audio::TOKENS_PER_SECOND }

      words, groups = tokenizer.split_to_word_tokens(text_tokens)
      cursor = 0
      words.zip(groups).map do |word, group|
        first = cursor
        cursor += group.size
        WordTiming.new(word: word, tokens: group, start: jumps[first], end: jumps[cursor],
                       probability: confidence[first...cursor].sum / group.size)
      end
    end

    def merge_punctuations(alignment, prepended, appended)
      (alignment.size - 2).downto(0) do |i|
        before, after = alignment[i, 2]
        next unless before.word.start_with?(" ") && prepended.include?(before.word.strip)

        after.word = before.word + after.word
        after.tokens = before.tokens + after.tokens
        alignment.delete_at(i)
      end
      (alignment.size - 1).downto(1) do |i|
        before, after = alignment[i - 1, 2]
        next if before.word.end_with?(" ") || !appended.include?(after.word)

        before.word += after.word
        before.tokens += after.tokens
        alignment.delete_at(i)
      end
      alignment
    end

    def add_word_timestamps(
      segments:, model:, tokenizer:, mel:, num_frames:,
      prepend_punctuations: "\"'“¿([{-", append_punctuations: "\"'.。,，!！?？:：”)]}、",
      last_speech_timestamp: 0.0, **kwargs
    )
      by_segment = segments.map { |segment| segment.fetch("tokens", []).select { |id| id < tokenizer.eot } }
      alignment = find_alignment(model, tokenizer, by_segment.flatten, mel, num_frames, **kwargs)
      merge_punctuations(alignment, prepend_punctuations, append_punctuations)
      index = 0
      segments.zip(by_segment).each do |segment, tokens|
        offset = segment.fetch("seek", 0).to_f / Audio::FRAMES_PER_SECOND
        segment["words"] = []
        remaining = tokens.size
        while remaining.positive? && (word = alignment[index])
          lower = [last_speech_timestamp, segment["start"]].max
          start = [lower, offset + word.start].max
          finish = [[offset + word.end, segment["end"]].min, start].max
          segment["words"] << {
            "word" => word.word, "start" => start.round(2), "end" => finish.round(2),
            "probability" => word.probability
          }
          last_speech_timestamp = finish
          remaining -= word.tokens.size
          index += 1
        end
      end
      segments
    end
  end
end
