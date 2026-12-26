# frozen_string_literal: true

# Adapted from ml-explore/mlx-examples/video/wan2.1, © 2026 Apple Inc.
require_relative "assets"
require_relative "clip"
require_relative "model"
require_relative "t5"
require_relative "vae"

module Wan
  class Checkpoints
    LARGE = { dim: 5120, ffn_dim: 13_824, num_heads: 40, num_layers: 40 }.freeze
    MODELS = {
      "t2v-1.3B" => {
        repo: "Wan-AI/Wan2.1-T2V-1.3B", env: "WAN_T2V_1_3B",
        flow: "diffusion_pytorch_model.safetensors",
        params: { dim: 1536, ffn_dim: 8960, num_heads: 12, num_layers: 30 }
      },
      "t2v-14B" => {
        repo: "Wan-AI/Wan2.1-T2V-14B", env: "WAN_T2V_14B",
        flow: "diffusion_pytorch_model.safetensors.index.json", params: LARGE
      },
      "i2v-14B" => {
        repo: "Wan-AI/Wan2.1-I2V-14B-480P", env: "WAN_I2V_14B",
        flow: "diffusion_pytorch_model.safetensors.index.json",
        clip: "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        params: LARGE.merge(model_type: "i2v", in_dim: 36)
      }
    }.freeze

    def initialize(name, model_dir: nil, checkpoint: nil, assets: Assets.new)
      @spec = MODELS.fetch(name)
      @dir = model_dir
      @checkpoint = checkpoint || ENV[@spec.fetch(:env)]
      @assets = assets
    end

    def load_flow(model_class: WanModel)
      path = @checkpoint || locate(@spec.fetch(:flow))
      repository = @spec.fetch(:repo) unless @dir || @checkpoint
      weights = @assets.weights(path, repository: repository)
      model_class.new(**@spec.fetch(:params)).load_weights(WanModel.sanitize(weights))
    end

    def load_vae
      weights = read("Wan2.1_VAE.pth")
      WanVAE.new.load_weights(WanVAE.sanitize(weights))
    end

    def load_t5
      weights = read("models_t5_umt5-xxl-enc-bf16.pth")
      T5Encoder.new.load_weights(T5Encoder.sanitize(weights))
    end

    def load_clip
      return unless @spec[:clip]

      weights = read(@spec.fetch(:clip))
      CLIPVisionEncoder.new.load_weights(CLIPVisionEncoder.sanitize(weights))
    end

    def load_tokenizer
      T5Tokenizer.new(locate("google/umt5-xxl/tokenizer.json"), assets: @assets)
    end

    private

    def read(filename)
      @assets.weights(locate(filename))
    end

    def locate(filename)
      return @assets.download(@spec.fetch(:repo), filename) unless @dir

      path = File.join(@dir, filename)
      converted = path.sub(/\.pth\z/, ".safetensors")
      return converted if File.file?(converted)
      raise Errno::ENOENT, path unless File.file?(path)

      path
    end
  end
end
