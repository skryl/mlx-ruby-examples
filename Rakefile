# frozen_string_literal: true

require "rbconfig"
require "rake/testtask"
require "shellwords"
require_relative "benchmark/runner"

ROOT = File.expand_path(__dir__)
REQUIREMENTS_PATH = File.join(ROOT, "requirements.txt").freeze

def python_cmd
  cmd = Shellwords.split(ENV.fetch("PYTHON_BIN", "python3"))
  raise ArgumentError, "PYTHON_BIN must not be empty" if cmd.empty?

  cmd
end

def ensure_python_requirements
  return if ENV["SKIP_PYTHON_REQUIREMENTS"] == "1"
  return unless File.exist?(REQUIREMENTS_PATH)

  install_cmd = python_cmd + ["-m", "pip", "install", "-r", REQUIREMENTS_PATH]
  puts "==> Installing Python requirements from #{REQUIREMENTS_PATH}"
  success = system(*install_cmd)
  return if success

  abort "Failed to install Python requirements using: #{install_cmd.join(' ')}"
end

def run_benchmark_task(mode)
  ruby = RbConfig.ruby
  runner = File.join(ROOT, "benchmark", "runner.rb")
  success = system(ruby, runner, mode)
  return if success

  abort(mode == "no_dsl" ? "benchmark:no_dsl failed" : "benchmark failed")
end

namespace :test do
  desc "Install Python dependencies for model tests"
  task :deps do
    ensure_python_requirements
  end

  %w[dsl no_dsl].each do |mode|
    desc "Run #{mode} model scripts, optionally filtered with MODELS"
    task mode do
      specs = BenchmarkRunner.select_models(BenchmarkRunner::MODEL_SPECS, ENV["MODELS"])
      failures = specs.filter_map do |spec|
        path = spec.fetch(:ruby_script)
        path = File.join("no_dsl", path) if mode == "no_dsl"
        script = File.join(ROOT, path)
        puts "==> #{path}"
        path unless system(RbConfig.ruby, script, chdir: File.dirname(script))
      end

      abort "Failed test scripts: #{failures.join(', ')}" unless failures.empty?
    end
  end

  desc "Run both sets of model test scripts"
  task old: %w[test:dsl test:no_dsl]
end

Rake::TestTask.new(:test) do |t|
  t.libs << "test"
  t.pattern = "test/**/*_test.rb"
end

desc "Benchmark Ruby DSL models against Python mlx-examples equivalents"
task :benchmark do
  run_benchmark_task("dsl")
end

namespace :benchmark do
  desc "Benchmark Ruby no_dsl models against Python mlx-examples equivalents"
  task :no_dsl do
    run_benchmark_task("no_dsl")
  end
end

task default: :test
