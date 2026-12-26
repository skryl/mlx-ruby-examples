# frozen_string_literal: true

require "zlib"

module WhisperExample
  module AlignmentHeads
    attr_reader :alignment_heads

    def set_alignment_heads(dump)
      values = dump.respond_to?(:to_a) ? dump.to_a : dump
      if dump.is_a?(String)
        mask = Zlib.gunzip(decode_base85(dump))
        raise ArgumentError, "Invalid alignment mask size" unless mask.bytesize == dims.n_text_layer * dims.n_text_head

        values = mask.bytes.each_index.filter_map do |index|
          index.divmod(dims.n_text_head) if mask.getbyte(index).positive?
        end
      end
      valid = values.is_a?(Array) && values.all? do |pair|
        pair.is_a?(Array) && pair.length == 2 && pair.all?(Integer) &&
          pair[0].between?(0, dims.n_text_layer - 1) && pair[1].between?(0, dims.n_text_head - 1)
      end
      raise ArgumentError, "Expected [layer, head] alignment pairs" unless valid

      @alignment_heads = MLX::Core.array(values, MLX::Core.int32)
    end

    # Official alignment masks use Python's Base85 alphabet and gzip.
    def decode_base85(value)
      alphabet = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~'
      padding = (-value.bytesize) % 5
      bytes = (value + "~" * padding).chars.each_slice(5).map do |chunk|
        chunk.reduce(0) do |number, char|
          digit = alphabet.index(char) || raise(ArgumentError, "Invalid Base85 character")
          number * 85 + digit
        end
      end.pack("N*")
      bytes.byteslice(0, bytes.bytesize - padding)
    end
    private :decode_base85
  end
end
