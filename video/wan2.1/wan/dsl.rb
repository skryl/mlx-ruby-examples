# frozen_string_literal: true

require_relative "model"
require "mlx/dsl"

module Wan
  # Share the native layers and parameter names with the plain NN variant.
  class DSLModel < WanModel
    include MLX::DSL::ModelMixin

    private

    def run_blocks(x, **conditioning)
      MLX::DSL.run_stack(blocks, x, **conditioning)
    end
  end
end
