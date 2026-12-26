# frozen_string_literal: true

# Adapted from ml-explore/mlx-examples/video/wan2.1, © 2026 Apple Inc.
require_relative "core"

module Wan
  class FlowSchedule
    attr_reader :timesteps, :sigmas, :num_inference_steps

    def initialize(num_train_timesteps: 1000)
      raise ArgumentError, "Training requires at least two timesteps" unless num_train_timesteps >= 2

      @num_train_timesteps = num_train_timesteps
    end

    def index_for_timestep(timestep)
      raise ArgumentError, "Call set_timesteps before step" unless timesteps

      value = timestep.respond_to?(:item) ? timestep.item : timestep
      first = @times.each_index.min_by { |i| (@times[i] - value).abs }
      @times[first] == value && @times[first + 1] == value ? first + 1 : first
    end

    private

    def shift_sigmas(sigmas, shift)
      raise ArgumentError, "Shift must be positive" unless shift.positive?

      shift * sigmas / (1 + (shift - 1) * sigmas)
    end

    # Compute the scalar schedule once. The per-step coefficients can then be
    # calculated on the host without synchronizing MLX after each prediction.
    def schedule(sigmas, times)
      @sigmas = sigmas.astype(MX.float32)
      @timesteps = times
      @num_inference_steps = times.size
      @noise = @sigmas.to_a
      @times = @timesteps.to_a
    end
  end

  # Custom timesteps for distilled models.
  class FlowEulerDiscreteScheduler < FlowSchedule
    def set_timesteps(denoising_step_list, shift: 5.0)
      n = @num_train_timesteps
      unless denoising_step_list.any? && denoising_step_list.all? { |t| t.is_a?(Integer) && t.between?(1, n) }
        raise ArgumentError, "Specify at least one timestep in 1..#{n}"
      end

      sigmas = shift_sigmas(MX.linspace(1.0, 0.0, n + 1), shift)
      selected = MX.take(sigmas, MX.array(denoising_step_list.map { |t| n - t }), axis: 0)
      schedule(selected, selected * n)
    end

    def step(model_output, timestep, sample)
      i = index_for_timestep(timestep)
      delta = @noise.fetch(i + 1, 0.0) - @noise[i]
      (sample.astype(MX.float32) + delta * model_output.astype(MX.float32)).astype(sample.dtype)
    end
  end

  # UniPC uses a predictor followed by a correction at the next model evaluation.
  # The two stages share the same integration rule and history of model outputs.
  class FlowUniPCMultistepScheduler < FlowSchedule
    attr_reader :step_index

    def initialize(num_train_timesteps: 1000, solver_order: 2, shift: 1.0, predict_x0: true,
                   solver_type: "bh2", lower_order_final: true, disable_corrector: [])
      super(num_train_timesteps: num_train_timesteps)
      raise ArgumentError, "Expected a positive solver order" unless solver_order.positive?

      solver_type = "bh2" if %w[midpoint heun logrho].include?(solver_type)
      raise ArgumentError, "Unknown solver #{solver_type}" unless %w[bh1 bh2].include?(solver_type)

      @order = solver_order
      @shift = shift
      @predict_x0 = predict_x0
      @solver_type = solver_type
      @lower_order_final = lower_order_final
      @disable_corrector = disable_corrector
    end

    def set_timesteps(num_inference_steps, shift: @shift)
      raise ArgumentError, "Expected a positive step count" unless num_inference_steps.positive?

      start = shift_sigmas(MX.array(1.0) - 1.0 / @num_train_timesteps, @shift).item
      sigmas = shift_sigmas(MX.linspace(start, 0.0, num_inference_steps + 1), shift)
      schedule(sigmas, (sigmas[0...-1] * @num_train_timesteps).astype(MX.int32))
      @log_snr = @noise.map { |sigma| Math.log(1 - sigma) - Math.log(sigma) }
      @history = []
      @last_sample = @step_index = nil
    end

    def step(model_output, timestep, sample)
      @step_index ||= index_for_timestep(timestep)
      raise ArgumentError, "Schedule exhausted" if step_index >= num_inference_steps

      sigma = @noise[step_index]
      converted = sample - (@predict_x0 ? sigma : 1 - sigma) * model_output
      if @last_sample && !@disable_corrector.include?(step_index - 1)
        sample = update(@last_sample, step_index - 1, @previous_order, corrector: converted)
      end

      @history << converted
      @history.shift if @history.length > @order
      @previous_order = @history.length
      @previous_order = [@previous_order, num_inference_steps - step_index].min if @lower_order_final
      @last_sample = sample
      result = update(sample, step_index, @previous_order)
      @step_index += 1
      result
    end

    private

    def update(sample, i, order, corrector: nil)
      sigma, next_sigma = @noise[i, 2]
      ratio = @predict_x0 ? next_sigma / sigma : (1 - next_sigma) / (1 - sigma)
      current = @history.last
      result = ratio * sample + (1 - ratio) * current
      return result.astype(sample.dtype) if next_sigma.zero? || (order == 1 && corrector.nil?)

      h = @log_snr[i + 1] - @log_snr[i]
      relative = (1...order).map { |k| (@log_snr[i - k] - @log_snr[i]) / h }
      differences = relative.each_with_index.map { |r, k| (@history[-2 - k] - current) / r }
      if corrector
        relative << 1.0
        differences << corrector - current
      end
      signed_h = @predict_x0 ? -h : h
      exp_delta = expm1(signed_h)
      factor = @solver_type == "bh1" ? signed_h : exp_delta
      weights = coefficients(relative, signed_h, factor, exp_delta)
      correction = differences.zip(weights).sum { |delta, weight| delta * weight }
      (result - (@predict_x0 ? 1 - next_sigma : next_sigma) * factor * correction).astype(sample.dtype)
    end

    def expm1(h)
      return Math.expm1(h) if Math.respond_to?(:expm1)

      # Ruby 3.4 lacks Math.expm1. Avoid subtracting nearly equal numbers for small steps.
      return Math.exp(h) - 1 if h.abs > 1

      2 * Math.exp(h / 2.0) * Math.sinh(h / 2.0)
    end

    def coefficients(relative, h, factor, exp_delta)
      return [0.5] if relative.length == 1

      phi = exp_delta / h - 1
      factorial = 1
      rhs = Array.new(relative.length) do |i|
        value = phi * factorial / factor
        factorial *= i + 2
        phi = phi / h - 1.0 / factorial
        value
      end

      # Solve the common second-order case directly. Higher orders use the
      # same small Vandermonde system as the Python reference.
      if relative.length == 2
        second = (rhs[1] - relative[0] * rhs[0]) / (relative[1] - relative[0])
        return [rhs[0] - second, second]
      end
      matrix = Array.new(relative.length) { |power| relative.map { |r| r**power } }
      MX::Linalg.solve(MX.array(matrix), MX.array(rhs), stream: MX.cpu).to_a
    end
  end
end
