# frozen_string_literal: true

require "open3"
require "mlx"

module WhisperExample
  module Audio
    module_function

    SAMPLE_RATE = 16_000
    N_FFT = 400
    HOP_LENGTH = 160
    CHUNK_LENGTH = 30
    N_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE
    N_FRAMES = N_SAMPLES / HOP_LENGTH

    N_SAMPLES_PER_TOKEN = HOP_LENGTH * 2
    FRAMES_PER_SECOND = SAMPLE_RATE / HOP_LENGTH
    TOKENS_PER_SECOND = SAMPLE_RATE / N_SAMPLES_PER_TOKEN

    def load_audio(file = nil, sr: SAMPLE_RATE, from_stdin: false)
      if from_stdin
        stdin_data = $stdin.read
        cmd = ["ffmpeg", "-i", "pipe:0"]
        cmd.concat(common_ffmpeg_tail(sr))
        out, err, status = Open3.capture3(*cmd, stdin_data: stdin_data)
      else
        raise ArgumentError, "audio file path is required" if file.nil?

        cmd = ["ffmpeg", "-nostdin", "-i", file.to_s]
        cmd.concat(common_ffmpeg_tail(sr))
        out, err, status = Open3.capture3(*cmd)
      end

      raise "Failed to load audio: #{err}" unless status.success?

      samples = out.unpack("s<*").map { |v| v.to_f / 32_768.0 }
      MLX::Core.array(samples, MLX::Core.float32)
    rescue Errno::ENOENT
      raise "ffmpeg is required but not found in PATH"
    end

    def pad_or_trim(array, length: N_SAMPLES, axis: -1)
      x = array.respond_to?(:shape) ? array : MLX::Core.array(array, MLX::Core.float32)
      ndim = x.shape.length
      axis = ndim + axis if axis.negative?

      current = x.shape[axis]
      if current > length
        x = slice_axis(x, axis, 0, length)
      elsif current < length
        pad_widths = Array.new(ndim) { [0, 0] }
        pad_widths[axis] = [0, length - current]
        x = MLX::Core.pad(x, pad_widths)
      end
      x
    end

    def log_mel_spectrogram(audio, n_mels: 80, padding: 0)
      waveform = if audio.is_a?(String)
                   load_audio(audio)
                 elsif audio.respond_to?(:shape)
                   audio
                 else
                   MLX::Core.array(audio, MLX::Core.float32)
                 end

      waveform = waveform.astype(MLX::Core.float32)
      waveform = MLX::Core.pad(waveform, [[0, padding]]) if padding.positive?

      raise ArgumentError, "Expected a mono waveform" unless waveform.ndim == 1

      # Center the periodic Hann window with reflection padding. The final
      # partial frame is discarded to match Whisper's 100 frames per second.
      count = [waveform.shape[0] / HOP_LENGTH, 1].max
      half = N_FFT / 2
      waveform = pad_or_trim(waveform, length: half + 1) if waveform.shape[0] <= half
      last = waveform.shape[0] - 1
      prefix = MLX::Core.arange(half, 0, -1, MLX::Core.int32)
      suffix = MLX::Core.arange(last - 1, last - half - 1, -1, MLX::Core.int32)
      centered = MLX::Core.concatenate([MLX::Core.take(waveform, prefix), waveform, MLX::Core.take(waveform, suffix)])
      frames = MLX::Core.as_strided(centered, [count, N_FFT], [HOP_LENGTH, 1])
      window = MLX::Core.array(Array.new(N_FFT) { |i| 0.5 - 0.5 * Math.cos(2 * Math::PI * i / N_FFT) })
      powers = MLX::Core.rfft(frames * window).abs.square
      mel = MLX::Core.matmul(powers, mel_filters(n_mels).T)
      log_spec = MLX::Core.log10(MLX::Core.maximum(mel, 1e-10))
      (MLX::Core.maximum(log_spec, log_spec.max - 8.0) + 4.0) / 4.0
    end

    # Slaney-normalized triangles. Computing the small bank locally keeps
    # synthetic dimensions usable without installing librosa or Python.
    def mel_filters(n_mels)
      raise ArgumentError, "n_mels must be positive" unless n_mels.positive?

      @filters ||= {}
      @filters[n_mels] ||= begin
        log_step = Math.log(6.4) / 27
        max_mel = 15 + Math.log(SAMPLE_RATE / 2000.0) / log_step
        boundaries = Array.new(n_mels + 2) do |idx|
          mel = idx * max_mel / (n_mels + 1)
          mel < 15 ? (200.0 / 3 * mel) : 1000 * Math.exp(log_step * (mel - 15))
        end
        filters = boundaries.each_cons(3).map do |left, center, right|
          Array.new(N_FFT / 2 + 1) do |i|
            hz = i * SAMPLE_RATE.to_f / N_FFT
            height = [(hz - left) / (center - left), (right - hz) / (right - center)].min
            [height, 0.0].max * 2 / (right - left)
          end
        end
        MLX::Core.array(filters, MLX::Core.float32)
      end
    end

    def common_ffmpeg_tail(sr)
      [
        "-threads", "0",
        "-f", "s16le",
        "-ac", "1",
        "-acodec", "pcm_s16le",
        "-ar", sr.to_s,
        "-"
      ]
    end

    def slice_axis(x, axis, start_idx, end_idx)
      case x.shape.length
      when 1
        MLX::Core.slice(x, [start_idx], [end_idx])
      when 2
        if axis == 0
          MLX::Core.slice(x, [start_idx, 0], [end_idx, x.shape[1]])
        else
          MLX::Core.slice(x, [0, start_idx], [x.shape[0], end_idx])
        end
      when 3
        if axis == 0
          MLX::Core.slice(x, [start_idx, 0, 0], [end_idx, x.shape[1], x.shape[2]])
        elsif axis == 1
          MLX::Core.slice(x, [0, start_idx, 0], [x.shape[0], end_idx, x.shape[2]])
        else
          MLX::Core.slice(x, [0, 0, start_idx], [x.shape[0], x.shape[1], end_idx])
        end
      else
        raise ArgumentError, "slice_axis supports up to rank-3 tensors"
      end
    end
  end
end
