# frozen_string_literal: true

require "fileutils"
require "optparse"
require_relative "pipeline"

module Wan
  module CLI
    module_function

    def run(argv, image:, model_class:)
      options, generation, prompt = parse(argv, image: image)
      MX.set_cache_limit(0) if options[:no_cache]
      pipeline = WanPipeline.from_pretrained(
        options[:model], model_dir: options[:model_dir], checkpoint: options[:checkpoint],
        model_class: model_class, compile: options[:compile]
      )
      pipeline.quantize(bits: options[:bits]) if options[:bits]
      pipeline.ensure_models_are_loaded if options[:preload]
      frames = pipeline.generate_video(prompt, release_models: true, **generation)
      save_video(frames, options[:output], fps: options[:fps])
      warn format("Peak MLX memory %.3f GiB", MX.get_peak_memory / 1024.0**3) if generation[:verbose]
      puts "Saved #{options[:output]}"
    end

    def parse(argv, image:)
      choices = image ? %w[i2v-14B] : %w[t2v-1.3B t2v-14B]
      options = { model: choices.first, compile: MX.default_device.type == :gpu, output: "out.mp4", fps: 16 }
      generation = { size: [832, 480], frame_num: 81, num_steps: image ? 40 : 50, shift: image ? 3.0 : 5.0,
                     negative_prompt: "Text, watermarks, blurry image, JPEG artifacts" }
      parser = OptionParser.new do |opts|
        opts.banner = "Usage: ruby #{image ? 'img2video' : 'txt2video'}.rb PROMPT [options]"
        opts.on("--image FILE", "First frame") { |v| generation[:image_path] = v } if image
        opts.on("--model NAME", choices, "Choose #{choices.join(' or ')}") { |v| options[:model] = v }
        opts.on("--model-dir DIR", "Use only local files") { |v| options[:model_dir] = v }
        opts.on("--checkpoint FILE", "Override the transformer weights") { |v| options[:checkpoint] = v }
        opts.on("--size WxH", "Frame size in pixels, divisible by 16") do |v|
          raise OptionParser::InvalidArgument, "Expected WxH" unless v.match?(/\A\d+x\d+\z/)

          generation[:size] = v.split("x").map(&:to_i)
        end
        opts.on("--frames N", Integer, "Number of frames, 4k + 1") { |v| generation[:frame_num] = v }
        opts.on("--steps N", Integer, "Denoising steps") { |v| generation[:num_steps] = v }
        opts.on("--guidance N", Float, "Classifier-free guidance") { |v| generation[:guidance] = v }
        opts.on("--shift N", Float, "Noise schedule shift") { |v| generation[:shift] = v }
        opts.on("--seed N", Integer, "Random seed") { |v| generation[:seed] = v }
        opts.on("--n-prompt TEXT", "Negative prompt") { |v| generation[:negative_prompt] = v }
        opts.on("--teacache N", Float, "TeaCache threshold, zero disables") { |v| generation[:teacache] = v }
        opts.on("--sampler NAME", %w[unipc euler], "unipc or euler for distilled models") { |v| options[:sampler] = v }
        opts.on("-q", "--quantize[=BITS]", Integer, "Quantize transformer to 4 or 8 bits") do |v|
          options[:bits] = v || 8
        end
        opts.on("--[no-]compile", "Compile the transformer, enabled on GPU by default") { |v| options[:compile] = v }
        opts.on("--preload-models", "Evaluate parameters before denoising") { options[:preload] = true }
        opts.on("--no-cache", "Disable the MLX buffer cache") { options[:no_cache] = true }
        opts.on("--output FILE", "Write an H.264 video") { |v| options[:output] = v }
        opts.on("--fps N", Integer, "Frames per second") { |v| options[:fps] = v }
        opts.on("-v", "--verbose", "Show step progress and peak memory") { generation[:verbose] = true }
      end

      prompt = parser.parse(argv).join(" ").strip
      raise OptionParser::MissingArgument, "PROMPT" if prompt.empty?
      raise OptionParser::MissingArgument, "--image" if image && !generation[:image_path]
      if image && !File.file?(generation[:image_path])
        raise OptionParser::InvalidArgument, "Missing image #{generation[:image_path]}"
      end

      size = generation[:size]
      unless size.length == 2 && size.all? { |n| n.positive? && (n % 16).zero? }
        raise OptionParser::InvalidArgument, "Use positive dimensions divisible by 16"
      end
      steps = generation[:num_steps]
      unless steps.between?(1, 1000) && generation[:shift].positive? && options[:fps].positive?
        raise OptionParser::InvalidArgument, "Use 1..1000 steps, a positive shift and a positive frame rate"
      end
      unless generation[:frame_num].positive? && (generation[:frame_num] % 4) == 1
        raise OptionParser::InvalidArgument, "Use a frame count of 4k + 1"
      end
      if options[:bits] && ![4, 8].include?(options[:bits])
        raise OptionParser::InvalidArgument, "Choose 4-bit or 8-bit quantization"
      end
      if options[:sampler] == "euler"
        generation[:denoising_step_list] = steps.downto(1).map { |i| 1000 * i / steps }
      end
      [options, generation, prompt]
    end

    # Stream raw bytes per frame to avoid materializing nested Ruby pixel arrays.
    def save_video(frames, path, fps: 16)
      length, height, width, channels = frames.shape
      raise ArgumentError, "Expected RGB video frames" unless channels == 3 && length.positive?

      FileUtils.mkdir_p(File.dirname(path))
      command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", "#{width}x#{height}", "-r", fps.to_s, "-i", "-", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast", File.expand_path(path)]
      IO.popen(command, "wb") do |io|
        length.times do |i|
          pixels = MX.clip((frames[i] + 1) * 127.5, 0, 255).astype(MX.uint8)
          io.write(pixels.__bytes__)
        end
      end
      raise "FFmpeg could not write #{path}" unless $?.success?
    end
  end
end
