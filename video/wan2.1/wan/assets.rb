# frozen_string_literal: true

require "json"
require "open3"
require "tempfile"
require_relative "core"

module Wan
  # Python is confined to file formats, the Hugging Face client and tokenizer.
  # All model and sampling operations run in Ruby MLX.
  class Assets
    SCRIPT = File.expand_path("../python/assets.py", __dir__)

    def initialize(python: ENV.fetch("PYTHON_BIN", "python3"))
      @python = python
    end

    def download(repository, filename)
      run("download", repository, filename).strip
    end

    def weights(path, repository: nil)
      case path
      when /\.index\.json\z/
        read_shards(path, repository)
      when /\.pth\z/
        Tempfile.create(["wan", ".safetensors"]) do |temporary|
          run("convert", path, temporary.path)
          MX.load(temporary.path)
        end
      else
        MX.load(path)
      end
    end

    def tokenize(path, text, max_length:)
      tokens = JSON.parse(run("tokenize", path, input: text))
      ids = tokens.fetch("ids").first(max_length)
      length = ids.length
      ids.fill(tokens.fetch("pad"), length...max_length)
      mask = MX.arange(max_length) < length
      { input_ids: MX.array([ids], dtype: MX.int32), attention_mask: mask.astype(MX.int32).reshape(1, -1) }
    end

    def image(path, size:, clip_size:)
      Tempfile.create(["wan", ".npz"]) do |temporary|
        run("image", path, temporary.path, *size, clip_size)
        pixels = MX.load(temporary.path)
        frame = pixels.fetch("frame").astype(MX.float32) / 127.5 - 1.0
        clip = pixels.fetch("clip").astype(MX.float32) / 255.0
        mean = MX.array([0.48145466, 0.4578275, 0.40821073])
        std = MX.array([0.26862954, 0.26130258, 0.27577711])
        [frame, MX.expand_dims((clip - mean) / std, axis: 0)]
      end
    end

    private

    def read_shards(index, repository)
      names = JSON.parse(File.read(index)).fetch("weight_map")
      weights = {}
      names.values.uniq.each do |filename|
        unless File.basename(filename) == filename && filename.end_with?(".safetensors")
          raise ArgumentError, "Invalid safetensors shard #{filename.inspect}"
        end

        path = File.join(File.dirname(index), filename)
        path = download(repository, filename) if repository && !File.file?(path)
        weights.merge!(MX.load(path)) { |key| raise ArgumentError, "Duplicate weight #{key}" }
      end
      missing = names.keys - weights.keys
      raise ArgumentError, "Missing weights in #{index}: #{missing.join(', ')}" unless missing.empty?

      weights
    end

    def run(command, *args, input: "")
      stdout, stderr, status = Open3.capture3(@python, SCRIPT, command, *args.map(&:to_s), stdin_data: input)
      raise "Wan #{command} failed: #{stderr}" unless status.success?

      stdout
    end
  end

  class T5Tokenizer
    def initialize(path, assets: Assets.new)
      @path = path
      @assets = assets
    end

    def call(text, max_length: 512)
      @assets.tokenize(@path, text, max_length: max_length)
    end
  end
end
