# frozen_string_literal: true

# Adapted from ml-explore/mlx-examples/video/wan2.1, © 2026 Apple Inc.
require_relative "checkpoints"
require_relative "sampler"

module Wan
  class WanPipeline
    # TeaCache calibrates the relative change of the time embeddings against
    # the residual change for each checkpoint family.
    TEA = {
      "t2v-1.3B" => {
        coefficients: [-52_186.2437, 9230.41404, -528.275948, 13.6987616, -0.0499875664],
        retain: 5, projected: true
      },
      "t2v-14B" => {
        coefficients: [-5784.54975374, 5449.50911966, -1811.16591783, 256.27178429, -13.02252404],
        retain: 1, projected: false
      },
      "i2v-14B" => {
        coefficients: [257_151.496, -35_422.9917, 1402.86849, -13.5890334, 0.132517977],
        retain: 5, projected: true
      }
    }.freeze

    attr_reader :flow, :vae, :t5, :clip, :name

    def self.from_pretrained(name, model_dir: nil, checkpoint: nil, model_class: WanModel, **options)
      source = Checkpoints.new(name, model_dir: model_dir, checkpoint: checkpoint)
      new(name: name, flow: source.load_flow(model_class: model_class), vae: source.load_vae,
          t5: source.load_t5, tokenizer: source.load_tokenizer, clip: source.load_clip, **options)
    end

    def initialize(name:, flow:, vae:, t5:, tokenizer:, clip: nil, assets: Assets.new,
                   dtype: MX.bfloat16, compile: MX.default_device.type == :gpu)
      @name = name
      @flow = flow
      @vae = vae
      @t5 = t5
      @tokenizer = tokenizer
      @clip = clip
      @assets = assets
      @dtype = dtype
      @compile = compile
    end

    def ensure_models_are_loaded
      MX.eval(*[flow, vae, t5, clip].compact.map(&:parameters))
    end

    def quantize(bits: 8)
      raise ArgumentError, "Use 4 or 8 bits" unless [4, 8].include?(bits)

      NN.quantize(flow, bits: bits)
    end

    # The first yield contains the conditioning tensors. Subsequent yields
    # contain one [frames, height, width, channels] latent per denoising step.
    def generate_latents(text, image_path: nil, negative_prompt: "", size: [832, 480], frame_num: 81,
                         num_steps: 50, guidance: 5.0, shift: 5.0, seed: nil, teacache: 0.0,
                         denoising_step_list: nil, verbose: false)
      shape = latent_shape(size, frame_num)
      raise ArgumentError, "Supply an image only for image-to-video models" if image_path.nil? != clip.nil?

      if denoising_step_list
        warn "Disabling TeaCache for distilled sampling" if teacache.positive?
        teacache = 0.0
        sampler = FlowEulerDiscreteScheduler.new
        sampler.set_timesteps(denoising_step_list, shift: shift)
      else
        sampler = FlowUniPCMultistepScheduler.new
        sampler.set_timesteps(num_steps, shift: shift)
      end

      Enumerator.new do |output|
        context = encode_text(text)
        null = negative_prompt.empty? ? (@null_context ||= encode_text("")) : encode_text(negative_prompt)
        features, frame = image_conditioning(image_path, size, frame_num) if image_path
        key = MX::Random.key(seed) unless seed.nil?
        x = MX::Random.normal(shape, key: key).astype(@dtype)
        output << [x, context, null, features, frame]

        times = sampler.timesteps.to_a.map { |t| MX.array([t], dtype: MX.float32) }
        embeddings, skip = cache_plan(times, teacache) if teacache.positive?
        predict = @compile ? MX.compile(flow.method(:call), inputs: [flow.state]) : flow.method(:call)
        residuals = [nil, nil]
        contexts = guidance > 1 ? [context, null] : [context]
        times.each_with_index do |t, i|
          reuse = skip && skip[i]
          warn "Step #{i + 1}/#{times.length} #{reuse ? 'cached' : 'computed'}" if verbose
          predictions = contexts.each_with_index.map do |embedding, j|
            noise, residuals[j] = predict.call(
              x, t, embedding, clip_fea: features, first_frame: frame,
              block_residual: reuse ? residuals[j] : nil, precomputed_time: embeddings && embeddings[i]
            )
            noise
          end
          noise, baseline = predictions
          noise = baseline + guidance * (noise - baseline) if baseline
          x = sampler.step(noise, t, x)
          MX.async_eval(x)
          output << x
        end
      end
    end

    # Releasing large components between phases keeps the command-line
    # generator usable on smaller machines. Reusable pipelines keep them.
    def generate_video(text, release_models: false, **options)
      last = nil
      generate_latents(text, **options).each_with_index do |values, index|
        if index.zero?
          MX.eval(*values.compact)
          if release_models
            @t5 = @clip = nil
            MX.clear_cache
          end
        else
          last = values
          MX.eval(last)
        end
      end
      if release_models
        @flow = nil
        MX.clear_cache
      end
      decode(last)
    end

    def decode(latents)
      vae.decode(latents)
    end

    private

    def latent_shape(size, frames)
      width, height = size
      temporal, spatial = vae.stride
      unless frames.positive? && ((frames - 1) % temporal).zero? && size.length == 2 &&
             size.all?(&:positive?) && (width % (spatial * flow.patch_size[2])).zero? &&
             (height % (spatial * flow.patch_size[1])).zero?
        raise ArgumentError, "Frame count and dimensions must match the VAE and transformer patch sizes"
      end

      [(frames - 1) / temporal + 1, height / spatial, width / spatial, vae.z_dim]
    end

    def encode_text(text)
      tokens = @tokenizer.call(text, max_length: flow.text_len)
      mask = tokens.fetch(:attention_mask)
      embeddings = t5.call(tokens.fetch(:input_ids), mask: mask)
      # Padded tokens must be exactly zero when entering the diffusion model.
      (embeddings * mask.reshape(1, -1, 1))[0]
    end

    def image_conditioning(path, size, frame_num)
      frame, vision = @assets.image(path, size: size, clip_size: clip.image_size)
      features = clip.call(vision).astype(@dtype)
      video = MX.pad(MX.expand_dims(frame, axis: 0), [[0, frame_num - 1], [0, 0], [0, 0], [0, 0]])
      latents = vae.encode(video)
      mask = MX.equal(MX.arange(latents.shape[0]), 0).reshape(-1, 1, 1, 1)
      mask = MX.broadcast_to(mask, [*latents.shape.take(3), vae.stride.first])
      first = MX.concatenate([mask.astype(latents.dtype), latents], axis: -1)
      [features, first.astype(@dtype)]
    end

    def cache_plan(times, threshold)
      config = TEA.fetch(name)
      pairs = times.map { |t| flow.compute_time_embedding(t) }
      return [pairs, [false]] if pairs.one?

      vectors = MX.stack(pairs.map { |pair| config[:projected] ? pair.last : pair.first })
      previous = vectors[0...-1]
      distance = (vectors[1..] - previous).abs.mean(axis: [1, 2]) / (previous.abs.mean(axis: [1, 2]) + 1e-8)
      MX.eval(distance, *pairs.flatten)
      changes = distance.to_a.map do |raw|
        config[:coefficients].reduce { |value, coefficient| value * raw + coefficient }.abs
      end

      accumulated = 0.0
      cutoff = config[:projected] ? times.length : times.length - 1
      skip = times.each_index.map do |i|
        eligible = i >= config[:retain] && i < cutoff
        accumulated += changes[i - 1] if eligible
        reuse = eligible && accumulated < threshold
        accumulated = 0.0 unless reuse
        reuse
      end
      [pairs, skip]
    end
  end
end
