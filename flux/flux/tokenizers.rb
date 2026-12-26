# frozen_string_literal: true

require "json"
require "open3"
require "mlx"

module FluxExample
  class CLIPTokenizer
    attr_reader :bpe_ranks, :vocab, :max_length

    TOKEN = /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+/i
    BYTE_ALPHABET = begin
      # CLIP byte-pair merges use printable Unicode symbols for all 256 bytes.
      next_codepoint = 256
      Array.new(256) do |byte|
        if (33..126).cover?(byte) || (161..172).cover?(byte) || (174..255).cover?(byte)
          byte.chr(Encoding::UTF_8)
        else
          symbol = next_codepoint.chr(Encoding::UTF_8)
          next_codepoint += 1
          symbol
        end
      end.freeze
    end

    def initialize(bpe_ranks = nil, vocab = nil, max_length: 77)
      @bpe_ranks = bpe_ranks || {}
      @vocab = vocab || {}
      @max_length = max_length
      @cache = { bos => [bos], eos => [eos] }
    end

    def bos = "<|startoftext|>"
    def eos = "<|endoftext|>"
    def bos_token = vocab.empty? ? 1 : vocab.fetch(bos)
    def eos_token = vocab.empty? ? 2 : vocab.fetch(eos)

    def bpe(text)
      return @cache[text] if @cache.key?(text)

      pieces = text.bytes.map { |byte| BYTE_ALPHABET.fetch(byte) }
      pieces[-1] = "#{pieces[-1]}</w>" unless pieces.empty?
      loop do
        pair = pieces.each_cons(2).select { |p| bpe_ranks.key?(p) }.min_by { |p| bpe_ranks.fetch(p) }
        break unless pair

        merged = []
        i = 0
        while i < pieces.length
          if pieces[i, 2] == pair
            merged << pair.join
            i += 2
          else
            merged << pieces[i]
            i += 1
          end
        end
        pieces = merged
      end
      @cache[text] = pieces
    end

    def tokenize(text, prepend_bos: true, append_eos: true)
      if text.is_a?(Array)
        return text.map { |t| tokenize(t, prepend_bos: prepend_bos, append_eos: append_eos) }
      end

      pieces = text.to_s.downcase.scan(TOKEN).flat_map { |token| bpe(token) }
      ids = pieces.map { |piece| vocab.empty? ? 3 + piece.bytes.sum % 49_000 : vocab.fetch(piece) }
      ids.unshift(bos_token) if prepend_bos
      ids << eos_token if append_eos
      if ids.length > max_length
        ids = ids.take(max_length)
        ids[-1] = eos_token if append_eos
      end
      ids
    end

    def encode(text)
      tokens = tokenize(Array(text))
      length = tokens.map(&:length).max || 0
      MLX::Core.array(tokens.map { |row| row + Array.new(length - row.length, eos_token) }, MLX::Core.int32)
    end
  end

  class T5Tokenizer
    BRIDGE = File.expand_path("../python/tokenize_spm.py", __dir__)

    attr_reader :model_file, :max_length, :pad_token, :bos_token, :eos_token

    def initialize(model_file = nil, max_length: 512, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
      @model_file = model_file
      @max_length = max_length
      @python_bin = python_bin
      @pad_token, @bos_token, @eos_token = model_file ? sentencepiece([]).fetch("ids") : [0, 1, 2]
    end

    def tokenize(text, prepend_bos: true, append_eos: true, pad: true)
      rows = if model_file
        sentencepiece(Array(text)).fetch("tokens")
      else
        # The synthetic pipeline has no external vocabulary.
        Array(text).map { |line| line.to_s.downcase.scan(CLIPTokenizer::TOKEN).map { |t| 3 + t.bytes.sum % 32_000 } }
      end
      rows.each do |ids|
        ids.unshift(bos_token) if prepend_bos && bos_token >= 0
        ids << eos_token if append_eos && eos_token >= 0
        ids.fill(pad_token, ids.length...max_length) if pad && pad_token >= 0 && ids.length < max_length
      end
      text.is_a?(Array) ? rows : rows.first
    end

    def encode(text, pad: true)
      tokens = tokenize(Array(text), pad: pad)
      length = tokens.map(&:length).max || 0
      rows = tokens.map { |row| row + Array.new(length - row.length, [pad_token, 0].max) }
      MLX::Core.array(rows, MLX::Core.int32)
    end

    private

    def sentencepiece(texts)
      out, err, status = Open3.capture3(@python_bin, BRIDGE, model_file.to_s, stdin_data: JSON.generate(texts))
      raise "SentencePiece tokenization failed: #{err}" unless status.success?

      JSON.parse(out)
    end
  end
end
