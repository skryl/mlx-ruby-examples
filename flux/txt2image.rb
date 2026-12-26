# frozen_string_literal: true

require "json"
require "optparse"

require File.expand_path("flux", File.dirname(__FILE__))

module FluxExample
  module CLI
    module_function

    def add_model_options(parser, options)
      parser.on("--model-dir PATH", String, "Local FLUX checkpoint directory") { |v| options[:model_dir] = v }
      parser.on("--offline", "Use compact synthetic weights without downloading") { options[:offline] = true }
    end

    def load_pipeline(options, **kwargs)
      if options[:offline] && options[:model_dir]
        raise OptionParser::InvalidArgument, "Use --offline or --model-dir, not both"
      end

      FluxPipeline.new(options[:model], model_dir: options[:model_dir], hf_download: !options[:offline], **kwargs)
    end

    def quantize_models(flux)
      [flux.flow, flux.t5, flux.clip].each do |model|
        MLX::NN.quantize(model, class_predicate: method(:quantization_predicate))
      end
    end

    def to_latent_size(image_size)
      h, w = image_size
      h2 = ((h + 15) / 16) * 16
      w2 = ((w + 15) / 16) * 16

      if [h2, w2] != [h, w]
        puts "Warning: image dimensions must be divisible by 16px. Using #{h2}x#{w2}."
      end

      [h2 / 8, w2 / 8]
    end

    def quantization_predicate(_name, module_obj)
      module_obj.respond_to?(:to_quantized) && module_obj.respond_to?(:weight) && module_obj.weight.shape[1] % 512 == 0
    end

    def load_adapter(flux, adapter_file, fuse: false)
      if File.extname(adapter_file) == ".npz"
        # Older Ruby runs wrote a separate JSON configuration next to the NPZ.
        weights = MLX::Core.load(adapter_file)
        metadata = JSON.parse(File.read("#{adapter_file}.json"))
      else
        weights, metadata = MLX::Core.load(adapter_file, return_metadata: true)
      end
      rank = Integer(metadata.fetch("lora_rank"))
      num_blocks = Integer(metadata.fetch("lora_blocks"))
      flux.linear_to_lora_layers(rank: rank, num_blocks: num_blocks)
      adapters = MLX::Utils.tree_flatten(flux.flow.parameters, destination: {}).select do |key, _|
        key.end_with?(".lora_a", ".lora_b")
      end
      adapters.each do |key, tensor|
        raise ArgumentError, "Missing or invalid #{key}" unless weights[key]&.shape == tensor.shape
      end
      flux.flow.load_weights(weights.slice(*adapters.keys), strict: false)
      flux.fuse_lora_layers if fuse
    end

    def write_ppm(path, image)
      arr = image.to_a
      h = arr.length
      w = arr[0].length
      bytes = String.new(capacity: h * w * 3)
      arr.each do |row|
        row.each do |pix|
          r = [[(pix[0].to_f * 255.0).round, 0].max, 255].min
          g = [[(pix[1].to_f * 255.0).round, 0].max, 255].min
          b = [[(pix[2].to_f * 255.0).round, 0].max, 255].min
          bytes << r.chr << g.chr << b.chr
        end
      end
      File.open(path, "wb") do |f|
        f.write("P6\n#{w} #{h}\n255\n")
        f.write(bytes)
      end
    end

    def make_grid(x, n_rows)
      arr = x.to_a
      b = arr.length
      n_rows = [[n_rows.to_i, 1].max, b].min
      n_cols = (b.to_f / n_rows).ceil
      h = arr[0].length
      w = arr[0][0].length
      grid = Array.new(n_rows * h) { Array.new(n_cols * w) { [0.0, 0.0, 0.0] } }
      arr.each_with_index do |img, idx|
        row = idx / n_cols
        col = idx % n_cols
        h.times do |iy|
          w.times do |ix|
            grid[row * h + iy][col * w + ix] = img[iy][ix]
          end
        end
      end
      MLX::Core.array(grid, x.dtype)
    end
  end
end

if $PROGRAM_NAME == __FILE__
  options = {
    model: "schnell",
    n_images: 4,
    image_size: [512, 512],
    steps: nil,
    guidance: 4.0,
    n_rows: 1,
    decoding_batch_size: 1,
    output: "flux/out.ppm",
    save_raw: false,
    seed: nil,
    verbose: false,
    adapter: nil,
    fuse_adapter: false,
    t5_padding: true,
    quantize: false,
    preload_models: false,
    offline: false,
    force_shard: false
  }

  parser = OptionParser.new do |opts|
    opts.banner = "Usage: ruby flux/txt2image.rb [options] PROMPT"
    opts.on("--model NAME", String, "schnell or dev") { |v| options[:model] = v }
    opts.on("--n-images N", Integer, "Number of images") { |v| options[:n_images] = v }
    opts.on("--image-size HxW", String, "Output size, e.g. 512x512") do |v|
      options[:image_size] = v.split("x").map(&:to_i)
    end
    opts.on("--steps N", Integer, "Denoising steps") { |v| options[:steps] = v }
    opts.on("--guidance N", Float, "Guidance factor") { |v| options[:guidance] = v }
    opts.on("--n-rows N", Integer, "Rows in output grid") { |v| options[:n_rows] = v }
    opts.on("--decoding-batch-size N", Integer, "Decode batch size") { |v| options[:decoding_batch_size] = v }
    opts.on("--output PATH", String, "Output path") { |v| options[:output] = v }
    opts.on("--save-raw", "Save each generated image separately") { options[:save_raw] = true }
    opts.on("--seed N", Integer, "PRNG seed") { |v| options[:seed] = v }
    opts.on("--verbose", "Print generation diagnostics") { options[:verbose] = true }
    opts.on("--adapter PATH", String, "Optional adapter weights") { |v| options[:adapter] = v }
    opts.on("--fuse-adapter", "Fuse adapter into base model") { options[:fuse_adapter] = true }
    opts.on("--no-t5-padding", "Disable T5 tokenizer padding") { options[:t5_padding] = false }
    opts.on("--quantize", "Apply quantization to models") { options[:quantize] = true }
    opts.on("--preload-models", "Eagerly load model parameters") { options[:preload_models] = true }
    FluxExample::CLI.add_model_options(opts, options)
    opts.on("--force-shard", "Shard the transformer even when images can be distributed") { options[:force_shard] = true }
  end
  parser.parse!

  prompt = ARGV.join(" ").strip
  raise OptionParser::MissingArgument, "PROMPT" if prompt.empty?

  options[:steps] ||= (options[:model] == "dev" ? 50 : 2)
  raise OptionParser::InvalidArgument, "--steps must be positive" unless options[:steps].positive?
  raise OptionParser::InvalidArgument, "--n-images must be positive" unless options[:n_images].positive?

  group = MLX::Core::Distributed.init
  # Keep the model and latent noise identical on every rank for tensor parallelism.
  if group.size > 1 && options[:seed].nil?
    options[:seed] = MLX::Core::Distributed.all_sum(MLX::Core::Random.randint(0, 2**20), group: group).item
  end
  MLX::Core::Random.seed(options[:seed]) if options[:seed]
  flux = FluxExample::CLI.load_pipeline(options, t5_padding: options[:t5_padding])

  gather = group.size > 1 && !options[:force_shard] && (options[:n_images] % group.size).zero?
  shard = group.size > 1 && !gather

  if options[:adapter]
    FluxExample::CLI.load_adapter(flux, options[:adapter], fuse: options[:fuse_adapter] || shard)
  end

  FluxExample::CLI.quantize_models(flux) if options[:quantize]

  if gather
    options[:n_images] /= group.size
    options[:seed] += group.rank
  elsif shard
    flux.flow.shard(group)
  end

  flux.ensure_models_are_loaded if options[:preload_models]

  latent_size = FluxExample::CLI.to_latent_size(options[:image_size])
  latents = flux.generate_latents(
    prompt,
    n_images: options[:n_images],
    num_steps: options[:steps],
    latent_size: latent_size,
    guidance: options[:guidance],
    seed: options[:seed]
  )

  conditioning = latents.next
  MLX::Core.eval(*conditioning)

  x_t = nil
  options[:steps].times do
    x_t = latents.next
    MLX::Core.eval(x_t)
  end

  decoded = []
  step = [options[:decoding_batch_size], 1].max
  (0...options[:n_images]).step(step) do |i|
    x = MLX::Core.slice(x_t, [i, 0, 0], [[i + step, options[:n_images]].min, x_t.shape[1], x_t.shape[2]])
    img = flux.decode(x, latent_size)
    MLX::Core.eval(img)
    decoded << img
  end
  decoded = MLX::Core.concatenate(decoded, 0)
  decoded = MLX::Core::Distributed.all_gather(decoded, group: group) if gather
  MLX::Core.eval(decoded)
  exit 0 unless group.rank.zero?

  if options[:save_raw]
    stem = options[:output].sub(/\.[^.]+$/, "")
    ext = File.extname(options[:output])
    ext = ".ppm" if ext.empty?
    decoded.shape[0].times do |i|
      img = MLX::Core.squeeze(
        MLX::Core.slice(decoded, [i, 0, 0, 0], [i + 1, decoded.shape[1], decoded.shape[2], decoded.shape[3]]),
        0
      )
      FluxExample::CLI.write_ppm("#{stem}.#{i}#{ext}", img)
    end
  else
    grid = FluxExample::CLI.make_grid(decoded, options[:n_rows])
    MLX::Core.eval(grid)
    FluxExample::CLI.write_ppm(options[:output], grid)
  end

  puts "saved=#{options[:output]}"
end
