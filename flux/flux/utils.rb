# frozen_string_literal: true

require "json"
require "open3"
require "pathname"

# This file is shared by the DSL and plain entry points via a symlink.
%w[autoencoder clip model t5 tokenizers].each do |component|
  require File.expand_path(component, File.dirname(__FILE__))
end

module FluxExample
  SCRIPT_DIR = Pathname.new(__dir__).join("..", "python")

  ModelSpec = Struct.new(
    :params, :ae_params, :ckpt_path, :ae_path, :repo_id, :repo_flow, :repo_ae,
    keyword_init: true
  )

  CONFIGS = %w[dev schnell].to_h do |variant|
    params = FluxParams.new(
      in_channels: 64, vec_in_dim: 768, context_in_dim: 4096, hidden_size: 3072,
      mlp_ratio: 4.0, num_heads: 24, depth: 19, depth_single_blocks: 38,
      axes_dim: [16, 56, 56], theta: 10_000, qkv_bias: true, guidance_embed: variant == "dev"
    )
    spec = ModelSpec.new(
      params: params, ae_params: AutoEncoderParams.new,
      ckpt_path: ENV["FLUX_#{variant.upcase}"], ae_path: ENV["AE"],
      repo_id: "black-forest-labs/FLUX.1-#{variant}",
      repo_flow: "flux1-#{variant}.safetensors", repo_ae: "ae.safetensors"
    )
    ["flux-#{variant}", spec]
  end.freeze

  # The offline demo keeps the same model structure, with smaller widths and
  # fewer layers. A failed checkpoint load must never select this mode.
  class Assets
    def initialize(name, hf_download_enabled: true, model_dir: nil, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
      @name = FluxExample.resolve_model_name(name)
      @spec = CONFIGS.fetch(@name)
      @dir = Pathname.new(model_dir).expand_path if model_dir
      @synthetic = !hf_download_enabled && !@dir
      @python_bin = python_bin
    end

    def flow(params: nil)
      if @synthetic
        params ||= FluxParams.new(
          in_channels: 64, vec_in_dim: 128, context_in_dim: 128, hidden_size: 128,
          mlp_ratio: 4.0, num_heads: 4, depth: 2, depth_single_blocks: 2,
          axes_dim: [4, 14, 14], theta: 10_000, qkv_bias: true, guidance_embed: @spec.params.guidance_embed
        )
        return Flux.new(params)
      end

      file = @dir ? path(@spec.repo_flow) : @spec.ckpt_path || path(@spec.repo_flow)
      load_weights(Flux.new(params || @spec.params), [file])
    end

    def autoencoder(params: nil)
      if @synthetic
        params ||= AutoEncoderParams.new(ch: 32, ch_mult: [1, 1, 2, 2], num_res_blocks: 1)
        return AutoEncoder.new(params).eval
      end

      file = @dir ? path(@spec.repo_ae) : @spec.ae_path || path(@spec.repo_ae)
      load_weights(AutoEncoder.new(params || @spec.ae_params), [file]).eval
    end

    def clip
      if @synthetic
        return CLIPTextModel.new(CLIPTextModelConfig.new(num_layers: 2, model_dims: 128, num_heads: 4))
      end

      config = CLIPTextModelConfig.from_dict(read_json("text_encoder/config.json"))
      load_weights(CLIPTextModel.new(config), [path("text_encoder/model.safetensors")])
    end

    def t5
      if @synthetic
        return T5Encoder.new(T5Config.new(
          num_layers: 2, num_heads: 4, d_kv: 32, d_model: 128, d_ff: 256, feed_forward_proj: "gated-gelu"
        ))
      end

      config = T5Config.from_dict(read_json("text_encoder_2/config.json"))
      files = if @dir && @dir.join("text_encoder_2/model.safetensors").file?
        [path("text_encoder_2/model.safetensors")]
      else
        index = read_json("text_encoder_2/model.safetensors.index.json")
        index.fetch("weight_map").values.uniq.map do |shard|
          unless shard == File.basename(shard) && shard.end_with?(".safetensors")
            raise ArgumentError, "Invalid T5 shard filename: #{shard.inspect}"
          end
          path("text_encoder_2/#{shard}")
        end
      end
      load_weights(T5Encoder.new(config), files)
    end

    def clip_tokenizer
      return CLIPTokenizer.new if @synthetic

      vocab = read_json("tokenizer/vocab.json")
      merges = File.readlines(path("tokenizer/merges.txt"), chomp: true).drop(1).take(49_152 - 256 - 2)
      ranks = merges.map(&:split).each_with_index.to_h
      CLIPTokenizer.new(ranks, vocab)
    end

    def t5_tokenizer
      length = @name.include?("schnell") ? 256 : 512
      file = path("tokenizer_2/spiece.model") unless @synthetic
      T5Tokenizer.new(file, max_length: length, python_bin: @python_bin)
    end

    private

    def path(filename)
      file = if @dir
        @dir.join(filename).to_s
      else
        FluxExample.hf_download(@spec.repo_id, filename, python_bin: @python_bin)
      end
      raise Errno::ENOENT, file unless File.file?(file)

      file
    end

    def read_json(filename)
      JSON.parse(File.read(path(filename)))
    end

    def load_weights(model, files)
      weights = {}
      files.each { |file| weights.merge!(MLX::Core.load(file)) }
      model.load_weights(model.sanitize(weights))
    end
  end

  module_function

  def resolve_model_name(name)
    model_name = name.to_s.delete_prefix("flux-")
    raise ArgumentError, "Unknown FLUX model: #{name}" unless CONFIGS.key?("flux-#{model_name}")

    "flux-#{model_name}"
  end

  def hf_download(repo_id, filename, python_bin: ENV.fetch("PYTHON_BIN", "python3"))
    script = SCRIPT_DIR.join("hf_download.py").to_s
    stdout, stderr, status = Open3.capture3(python_bin, script, repo_id.to_s, filename.to_s)
    raise "Hugging Face download failed (#{repo_id}/#{filename}): #{stderr}" unless status.success?

    stdout.strip
  end

  def load_flow_model(name, **options) = Assets.new(name, **options).flow
  def load_ae(name, **options) = Assets.new(name, **options).autoencoder
  def load_clip(name, **options) = Assets.new(name, **options).clip
  def load_t5(name, **options) = Assets.new(name, **options).t5
  def load_clip_tokenizer(name, **options) = Assets.new(name, **options).clip_tokenizer
  def load_t5_tokenizer(name, _pad: true, **options) = Assets.new(name, **options).t5_tokenizer

  def save_config(config, config_path)
    File.binwrite(config_path.to_s, JSON.pretty_generate(config.sort.to_h))
  end
end
