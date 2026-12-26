# frozen_string_literal: true

require_relative "test_helper"
require_relative "../video/wan2.1/wan/sampler"

class WanSamplerTest < Minitest::Test
  MX = MLX::Core

  # Reference values from the Python schedulers with v(x, t) = x / 5.
  def test_unipc_predictor_and_corrector
    scheduler = Wan::FlowUniPCMultistepScheduler.new
    assert_raises(ArgumentError) { scheduler.step(nil, 1, nil) }
    scheduler.set_timesteps(5, shift: 5.0)
    assert_equal [999, 952, 882, 768, 555], scheduler.timesteps.to_a
    verify_steps(scheduler, [0.990470827, 0.976644039, 0.954752207, 0.914631903, 0.813062608])
    assert_equal 5, scheduler.step_index
    assert_raises(ArgumentError) { scheduler.step(nil, 0, nil) }

    scheduler.set_timesteps(1)
    assert_nil scheduler.step_index
    verify_steps(scheduler, [0.8002])
  end

  def test_unipc_optional_corrections_and_order
    disabled = Wan::FlowUniPCMultistepScheduler.new(disable_corrector: (0...5).to_a)
    disabled.set_timesteps(5, shift: 5.0)
    verify_steps(disabled, [0.990470827, 0.976604044, 0.954632342, 0.914423823, 0.812877655])
    first = Wan::FlowUniPCMultistepScheduler.new(solver_order: 1)
    first.set_timesteps(5, shift: 5.0)
    verify_steps(first, [0.990470827, 0.976632237, 0.954608977, 0.913971841, 0.812475860])
  end

  def test_distilled_euler_schedule
    scheduler = Wan::FlowEulerDiscreteScheduler.new
    assert_raises(ArgumentError) { scheduler.set_timesteps([]) }
    assert_raises(ArgumentError) { scheduler.set_timesteps([1001]) }
    scheduler.set_timesteps([1000, 750, 500, 250])
    verify_steps(scheduler, [0.987500012, 0.966927111, 0.926638484, 0.810808659])
  end

  private

  def verify_steps(scheduler, expected)
    x = MX.ones([1, 2])
    assert_equal expected.length, scheduler.num_inference_steps
    scheduler.timesteps.to_a.each_with_index do |t, i|
      x = scheduler.step(x * 0.2, t, x)
      assert_in_delta expected[i], x[0, 0].item, 1e-6
    end
  end
end
