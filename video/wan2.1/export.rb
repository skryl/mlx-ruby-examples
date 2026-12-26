# frozen_string_literal: true

require_relative "checks"
require_relative "wan/dsl"

if $PROGRAM_NAME == __FILE__
  abort "Usage: ruby video/wan2.1/export.rb PATH.onnx" unless ARGV.length == 1

  mx = MLX::Core
  mx::Random.seed(21)
  model = Wan::DSLModel.new(**Wan::Checks::SMALL)
  model.eval
  mx.eval(model.parameters)
  x = mx.zeros([2, 4, 4, 4])
  t = mx.array([1.0])
  context = mx.zeros([4, 12])
  forward = ->(latent, time, text) { model.call(latent, time, text) }
  path = MLX::ONNX.export_onnx(ARGV.first, forward, x, t, context, model_name: "wan2_1_smoke")
  puts "Saved #{path}"
end
