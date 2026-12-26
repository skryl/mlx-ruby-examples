# frozen_string_literal: true

require "json"
require "open3"
require "pathname"
require "tempfile"
require "mlx"

module FluxExample
  class Dataset
    include Enumerable

    BRIDGE = File.expand_path("../python/dataset_bridge.py", __dir__)

    def each
      return enum_for(:each) unless block_given?

      length.times { |i| yield self[i] }
    end

    private

    def from_npy(path)
      image = MLX::Core.load(path).astype(MLX::Core.float32) / 255.0
      # Materialize the pixels before the temporary file is reused.
      MLX::Core.eval(image)
      image
    end
  end

  class LocalDataset < Dataset
    attr_reader :dataset_base

    def initialize(dataset, data_file, prompt_key: "prompt")
      @dataset_base = Pathname.new(dataset)
      @prompt_key = prompt_key
      @data = File.readlines(data_file).map { |line| JSON.parse(line) }
    end

    def length
      @data.length
    end

    def [](index)
      item = @data.fetch(index)
      image_path = dataset_base.join(item.fetch("image"))
      [load_image(image_path), item.fetch(@prompt_key)]
    end

    private

    def load_image(path)
      raise Errno::ENOENT, path.to_s unless path.file?

      # The offline demo and CLI use binary PPM files, readable without Pillow.
      if path.extname.downcase == ".ppm"
        magic, dimensions, maximum, pixels = File.binread(path).split("\n", 4)
        width, height = dimensions.to_s.split.map(&:to_i)
        unless magic == "P6" && maximum == "255" && width&.positive? && height&.positive? &&
               pixels&.bytesize == width * height * 3
          raise ArgumentError, "Expected a binary RGB PPM image: #{path}"
        end

        return MLX::Core.array(pixels.bytes, MLX::Core.float32).reshape(height, width, 3) / 255.0
      end

      Tempfile.create(["flux-", ".npy"]) do |file|
        _, err, status = Open3.capture3(
          ENV.fetch("PYTHON_BIN", "python3"), BRIDGE, "image", path.to_s, file.path
        )
        raise "Unable to decode #{path}: #{err}" unless status.success?

        from_npy(file.path)
      end
    end
  end

  class LegacyDataset < LocalDataset
    def initialize(dataset)
      @dataset_base = Pathname.new(dataset)
      @prompt_key = "text"
      @data = JSON.parse(File.binread(@dataset_base.join("index.json"))).fetch("data")
    end
  end

  class HuggingFaceDataset < Dataset
    def initialize(dataset)
      @dataset = dataset
    end

    def length
      @length || with_reader { @length }
    end

    def [](index)
      with_reader { |read| read.call(index) }
    end

    def each
      return enum_for(:each) unless block_given?

      with_reader do |read|
        @length.times { |i| yield read.call(i) }
      end
    end

    private

    # Keep the Python dataset open while iterating. Exchange a single image
    # at a time, with a JSON prompt and a temporary array for the RGB pixels.
    def with_reader
      Tempfile.create(["flux-", ".npy"]) do |file|
        cmd = [ENV.fetch("PYTHON_BIN", "python3"), BRIDGE, "dataset", @dataset, file.path]
        Open3.popen2(*cmd) do |input, output, process|
          @length = Integer(output.gets || raise("Failed to load dataset #{@dataset}"))
          read = lambda do |index|
            input.puts(Integer(index))
            input.flush
            prompt = output.gets || raise("Failed to load example #{index} from #{@dataset}")
            [from_npy(file.path), JSON.parse(prompt)]
          end
          result = yield read
          input.close
          raise "Dataset reader failed for #{@dataset}" unless process.value.success?

          result
        end
      end
    end
  end

  module_function

  def load_dataset(dataset)
    base = Pathname.new(dataset)
    if base.join("train.jsonl").file?
      LocalDataset.new(dataset, base.join("train.jsonl"))
    elsif base.join("index.json").file?
      warn "index.json is deprecated. Use train.jsonl for new datasets."
      LegacyDataset.new(dataset)
    elsif base.directory?
      raise ArgumentError, "Missing train.jsonl in #{base}"
    else
      HuggingFaceDataset.new(dataset)
    end
  end
end
