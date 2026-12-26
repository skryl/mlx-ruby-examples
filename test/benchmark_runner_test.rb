# frozen_string_literal: true

require_relative "test_helper"
require_relative "../benchmark/runner"
require_relative "../benchmark/parity"

class BenchmarkRunnerTest < Minitest::Test
  def test_each_benchmark_has_both_ruby_scripts_and_a_python_reference
    specs = BenchmarkRunner::MODEL_SPECS
    ids = specs.map { |spec| spec.fetch(:id) }
    assert_equal ids.uniq, ids
    python = BenchmarkRunner::PYTHON_RUNNER.read
    specs.each do |spec|
      script = spec.fetch(:ruby_script)
      assert_predicate BenchmarkRunner::ROOT.join(script), :file?
      assert_predicate BenchmarkRunner::ROOT.join("no_dsl", script), :file?
      assert_includes python, %("#{spec.fetch(:id)}": bench_)
    end
  end

  def test_python_selection_excludes_incompatible_interpreters
    # Emulate commands that print a Python version, ignoring the requested -c snippet.
    python310, python311, python312, python313 = %w[3.10 3.11 3.12 3.13].map do |version|
      [RbConfig.ruby, "-e", "puts '#{version}'", "--"]
    end
    assert_nil BenchmarkRunner.select_best_python([python310])
    assert_equal python313, BenchmarkRunner.select_best_python([python310, python313])
    assert_equal python312, BenchmarkRunner.select_best_python([python311, python312, python313])
    assert_raises(ArgumentError) { BenchmarkRunner.setup_python_environment!(python_base: python310) }
  end

  def test_device_selection
    assert_equal %w[cpu], BenchmarkRunner.select_devices(nil, %w[cpu])
    assert_equal %w[cpu gpu], BenchmarkRunner.select_devices("", %w[cpu gpu])
    assert_equal %w[gpu], BenchmarkRunner.select_devices("GPU", %w[cpu gpu])
    assert_equal %w[cpu gpu], BenchmarkRunner.select_devices("cpu, gpu,cpu", %w[cpu gpu])
    assert_raises(ArgumentError) { BenchmarkRunner.select_devices("gpu", %w[cpu]) }
    assert_raises(ArgumentError) { BenchmarkRunner.select_devices("typo", %w[cpu gpu]) }
    assert_raises(ArgumentError) { BenchmarkParity.normalized_device("typo") }
    assert_raises(ArgumentError) { BenchmarkRunner.select_devices(nil, []) }
  end

  def test_unselected_devices_are_excluded_but_a_missing_result_is_a_failure
    result = { seconds: 0.5, samples: [0.5], status: 0, iterations: [] }
    results = { "mnist" => { "cpu" => result } }
    build = lambda do |devices|
      BenchmarkRunner.build_report(
        mode: "dsl", runs: 1, warmup: 0, specs: [{ id: "mnist" }], devices: devices,
        python_results: results, ruby_results: results
      ).fetch(:rows).first
    end
    cpu = build.call(%w[cpu])
    assert_equal 0, cpu.fetch(:ruby_status)
    assert_nil cpu.dig(:ruby, "gpu", :status)
    assert_nil cpu.dig(:ratios, :python_cpu_per_gpu)
    assert_equal "0/-", BenchmarkRunner.status_pair(cpu.fetch(:python))

    both = build.call(%w[cpu gpu])
    assert_equal 1, both.fetch(:ruby_status)
    assert_equal 1, both.fetch(:python_status)
    assert_equal "0/1", BenchmarkRunner.status_pair(both.fetch(:ruby))
  end

  def test_timeout_includes_a_child_holding_the_capture_pipes
    result = BenchmarkRunner.run_capture(
      ["/bin/sh", "-c", 'echo ready; sleep 15 &'], chdir: __dir__, env: {}, timeout: 1
    )
    assert result.fetch(:timeout)
    assert_equal 124, result.fetch(:status)
    assert_equal "ready\n", result.fetch(:stdout)
    assert_operator result.fetch(:elapsed), :<, 10
  end

  def test_capture_preserves_child_status_and_output
    result = BenchmarkRunner.run_capture(
      ["/bin/sh", "-c", "echo one; echo two >&2; exit 3"], chdir: __dir__, env: {}, timeout: 5
    )
    refute result.fetch(:timeout)
    assert_equal 3, result.fetch(:status)
    assert_equal "one\n", result.fetch(:stdout)
    assert_equal "two\n", result.fetch(:stderr)
  end

  def test_model_selection
    specs = BenchmarkRunner::MODEL_SPECS
    assert_equal %w[bert mnist], BenchmarkRunner.select_models(specs, "bert, mnist").map { |s| s[:id] }
    assert_raises(ArgumentError) { BenchmarkRunner.select_models(specs, ",") }
    assert_raises(ArgumentError) { BenchmarkRunner.select_models(specs, "unknown") }
  end
end
