# frozen_string_literal: true

require "base64"

module WhisperExample
  module TokenizerModule
    module_function

    # Language IDs are positional in both Whisper vocabularies.
    LANGUAGES = {
      "en" => "english", "zh" => "chinese", "de" => "german", "es" => "spanish",
      "ru" => "russian", "ko" => "korean", "fr" => "french", "ja" => "japanese",
      "pt" => "portuguese", "tr" => "turkish", "pl" => "polish", "ca" => "catalan",
      "nl" => "dutch", "ar" => "arabic", "sv" => "swedish", "it" => "italian",
      "id" => "indonesian", "hi" => "hindi", "fi" => "finnish", "vi" => "vietnamese",
      "he" => "hebrew", "uk" => "ukrainian", "el" => "greek", "ms" => "malay",
      "cs" => "czech", "ro" => "romanian", "da" => "danish", "hu" => "hungarian",
      "ta" => "tamil", "no" => "norwegian", "th" => "thai", "ur" => "urdu",
      "hr" => "croatian", "bg" => "bulgarian", "lt" => "lithuanian", "la" => "latin",
      "mi" => "maori", "ml" => "malayalam", "cy" => "welsh", "sk" => "slovak",
      "te" => "telugu", "fa" => "persian", "lv" => "latvian", "bn" => "bengali",
      "sr" => "serbian", "az" => "azerbaijani", "sl" => "slovenian", "kn" => "kannada",
      "et" => "estonian", "mk" => "macedonian", "br" => "breton", "eu" => "basque",
      "is" => "icelandic", "hy" => "armenian", "ne" => "nepali", "mn" => "mongolian",
      "bs" => "bosnian", "kk" => "kazakh", "sq" => "albanian", "sw" => "swahili",
      "gl" => "galician", "mr" => "marathi", "pa" => "punjabi", "si" => "sinhala",
      "km" => "khmer", "sn" => "shona", "yo" => "yoruba", "so" => "somali",
      "af" => "afrikaans", "oc" => "occitan", "ka" => "georgian", "be" => "belarusian",
      "tg" => "tajik", "sd" => "sindhi", "gu" => "gujarati", "am" => "amharic",
      "yi" => "yiddish", "lo" => "lao", "uz" => "uzbek", "fo" => "faroese",
      "ht" => "haitian creole", "ps" => "pashto", "tk" => "turkmen", "nn" => "nynorsk",
      "mt" => "maltese", "sa" => "sanskrit", "lb" => "luxembourgish", "my" => "myanmar",
      "bo" => "tibetan", "tl" => "tagalog", "mg" => "malagasy", "as" => "assamese",
      "tt" => "tatar", "haw" => "hawaiian", "ln" => "lingala", "ha" => "hausa",
      "ba" => "bashkir", "jw" => "javanese", "su" => "sundanese", "yue" => "cantonese"
    }.freeze
    TO_LANGUAGE_CODE = LANGUAGES.invert.merge(
      "burmese" => "my", "valencian" => "ca", "flemish" => "nl", "haitian" => "ht",
      "letzeburgesch" => "lb", "pushto" => "ps", "panjabi" => "pa", "moldavian" => "ro",
      "moldovan" => "ro", "sinhalese" => "si", "castilian" => "es", "mandarin" => "zh"
    ).freeze

    class Vocabulary
      PATTERN = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{Space}\p{L}\p{N}]+|\p{Space}+(?!\P{Space})|\p{Space}+/
      attr_reader :pieces

      def self.fetch(name)
        directory = ENV.fetch("WHISPER_ASSETS") { File.expand_path("../mlx-examples/whisper/mlx_whisper/assets", __dir__) }
        path = File.join(directory, "#{name}.tiktoken")
        raise Errno::ENOENT, "#{path}. Initialize the mlx-examples submodule or set WHISPER_ASSETS" unless File.file?(path)

        @cache ||= {}
        @cache[path] ||= new(path)
      end

      def initialize(path)
        @pieces = []
        File.foreach(path) do |line|
          piece, rank = line.split
          @pieces[Integer(rank)] = Base64.decode64(piece).freeze
        end
        @ranks = @pieces.each_with_index.to_h.freeze
        @pieces.freeze
      end

      def encode(text)
        text.scan(PATTERN).flat_map do |piece|
          bytes = piece.b
          rank = @ranks[bytes]
          rank || merge_bytes(bytes)
        end
      end

      private

      # Merge the highest-priority adjacent pair first, breaking ties left to right.
      def merge_bytes(bytes)
        parts = bytes.chars
        loop do
          best = nil
          index = nil
          parts.each_cons(2).with_index do |(left, right), i|
            rank = @ranks[left + right]
            next unless rank && (!best || rank < best)

            best = rank
            index = i
          end
          break unless index

          parts[index, 2] = [parts[index] + parts[index + 1]]
        end
        parts.map { |piece| @ranks.fetch(piece) }
      end
    end

    class Tokenizer
      attr_reader :num_languages, :language, :task, :sot_sequence, :special_tokens

      def initialize(num_languages:, language: nil, task: nil, multilingual: true, vocab_size: nil)
        @num_languages = num_languages
        @language = language
        @task = task
        @vocabulary = multilingual ? "multilingual" : "gpt2"
        @byte_vocabulary = vocab_size && vocab_size < 50_256
        start = multilingual ? 50_257 : 50_256
        if @byte_vocabulary
          # Offline reduced-size test checkpoints use one ID per byte.
          start = [256, vocab_size - num_languages - 8].min
          raise ArgumentError, "Vocabulary too small for Whisper control tokens" unless start.positive?
        end
        controls = %w[endoftext startoftranscript] + all_language_codes +
                   %w[translate transcribe startoflm startofprev nospeech notimestamps 0.00]
        @special_tokens = controls.each_with_index.to_h { |control, i| ["<|#{control}|>", start + i] }.freeze
        @controls = @special_tokens.invert
        sequence = [sot]
        sequence << language_token if language
        sequence << (task == "translate" ? translate : transcribe) if task
        @sot_sequence = sequence.freeze
      end

      def encode(text)
        return text.to_s.bytes if @byte_vocabulary

        vocabulary.encode(text.to_s)
      end

      def decode(token_ids)
        decode_with_timestamps(token_ids.select { |id| id < timestamp_begin })
      end

      def decode_with_timestamps(token_ids)
        bytes = token_ids.map do |id|
          if id < eot
            @byte_vocabulary ? id.chr(Encoding::BINARY) : vocabulary.pieces.fetch(id)
          elsif id < timestamp_begin
            @controls.fetch(id)
          else
            format("<|%.2f|>", (id - timestamp_begin) * 0.02)
          end
        end.join
        bytes.force_encoding(Encoding::UTF_8).scrub
      end

      def eot = @special_tokens.fetch("<|endoftext|>")
      def transcribe = @special_tokens.fetch("<|transcribe|>")
      def translate = @special_tokens.fetch("<|translate|>")
      def sot = @special_tokens.fetch("<|startoftranscript|>")
      def sot_lm = @special_tokens.fetch("<|startoflm|>")
      def sot_prev = @special_tokens.fetch("<|startofprev|>")
      def no_speech = @special_tokens.fetch("<|nospeech|>")
      def no_timestamps = @special_tokens.fetch("<|notimestamps|>")
      def timestamp_begin = @special_tokens.fetch("<|0.00|>")

      def language_token
        raise ArgumentError, "No language configured" unless language

        to_language_token(language)
      end

      def to_language_token(lang)
        @special_tokens.fetch("<|#{lang}|>")
      end

      def all_language_tokens
        all_language_codes.map { |code| to_language_token(code) }
      end

      def all_language_codes
        LANGUAGES.keys.first(num_languages)
      end

      def sot_sequence_including_notimestamps
        sot_sequence + [no_timestamps]
      end

      def non_speech_tokens
        @non_speech_tokens ||= begin
          symbols = %q!"#()*+/:;<=>@[\]^_`{|}~「」『』!.chars
          symbols += %q!<< >> <<< >>> -- --- -( -[ (' (" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪!.split
          miscellaneous = "♩♪♫♬♭♮♯".chars
          result = [encode(" -").first, encode(" '").first]
          (symbols + miscellaneous).each do |symbol|
            [symbol, " " + symbol].each do |piece|
              ids = encode(piece)
              result << ids.first if ids.size == 1 || miscellaneous.include?(symbol)
            end
          end
          result.uniq.sort.freeze
        end
      end

      def split_to_word_tokens(tokens)
        continuous = %w[zh ja th lo my yue].include?(language)
        words = []
        ids = []
        pending = []
        tokens.each_with_index do |id, index|
          pending << id
          piece = decode_with_timestamps(pending)
          next if piece.include?("\uFFFD") && index < tokens.length - 1 && tokens[index + 1] < eot

          if continuous || words.empty? || id >= eot || piece.start_with?(" ") || piece.strip.match?(/\A[[:punct:]]\z/)
            words << piece
            ids << pending
          else
            words.last << piece
            ids.last.concat(pending)
          end
          pending = []
        end
        [words, ids]
      end

      private

      def vocabulary
        @encoding ||= Vocabulary.fetch(@vocabulary)
      end
    end

    def get_tokenizer(is_multilingual, num_languages: 99, language: nil, task: nil, vocab_size: nil)
      if language
        code = language.downcase
        language = LANGUAGES.key?(code) ? code : TO_LANGUAGE_CODE.fetch(code) do
          raise ArgumentError, "Unsupported language #{language}"
        end
      end
      language = is_multilingual ? (language || "en") : nil
      task = is_multilingual ? (task || "transcribe") : nil
      Tokenizer.new(num_languages: num_languages, language: language, task: task,
                    multilingual: is_multilingual, vocab_size: vocab_size)
    end

    def for_model(model, language: nil, task: nil)
      get_tokenizer(model.is_multilingual, num_languages: [model.num_languages, 1].max,
                    language: language, task: task, vocab_size: model.dims.n_vocab)
    end
  end
end
