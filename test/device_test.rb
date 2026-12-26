# frozen_string_literal: true

require "optparse"
require "tempfile"
require_relative "test_helper"
require_relative "../support/device"

class DeviceTest < Minitest::Test
  def setup
    @initial = MLX::Core.default_device
  end

  def teardown
    MLX::Core.set_default_device(@initial)
  end

  def test_no_flag_preserves_the_configured_default
    assert_equal @initial, select_device
  end

  def test_benchmark_wrapper_selects_the_device_before_both_runs
    wrapper = File.expand_path("../benchmark/ruby/run_with_dryrun.rb", __dir__)
    Tempfile.create(["device-probe", ".rb"]) do |probe|
      probe.write('puts [MLX::Core.default_device.type, ENV.fetch("MLX_BENCHMARK_DRYRUN")].join(" ")')
      probe.close
      device = @initial.type.to_s
      out, err, status = Open3.capture3(
        { "MLX_BENCHMARK_DEVICE" => device }, RbConfig.ruby, wrapper, probe.path
      )
      assert status.success?, err
      assert_equal ["#{device} 1", "#{device} 0"], out.lines(chomp: true)
    end
  end

  def test_explicit_cpu_and_gpu_selection
    assert_equal :cpu, select_device("--gpu", "--cpu").type
    if MLX::Core.is_available(MLX::Core.gpu)
      assert_equal :gpu, select_device("--cpu", "--gpu").type
      assert_equal :gpu, MLX::Core.default_device.type
    else
      error = assert_raises(ArgumentError) { select_device("--cpu", "--gpu") }
      assert_match(/GPU unavailable/, error.message)
      assert_equal :cpu, MLX::Core.default_device.type
    end
  end

  private

  def select_device(*flags)
    options = {}
    OptionParser.new { |parser| ExampleDevice.add_options(parser, options) }.parse!(flags)
    ExampleDevice.apply!(options)
  end
end
