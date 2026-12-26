# frozen_string_literal: true

require "fileutils"
require "json"

module TrainingCheckpoint
  def self.for_bundle(bundle)
    File.expand_path("#{bundle}.safetensors")
  end

  # The DSL bundle contains a report and a checkpoint reference. Resume from
  # the referenced file so both model and optimizer state are restored.
  def self.resolve(source)
    return if source.nil? || source.empty?
    return source unless File.file?(source) && File.binread(source, 1) == "{"

    bundle = JSON.parse(File.binread(source))
    path = bundle.dig("checkpoint", "path")
    unless path.is_a?(String) && path.end_with?(".npz", ".safetensors")
      raise ArgumentError, "Run bundle #{source} does not reference a native checkpoint"
    end

    # A bundle may have moved together with its weights and metadata.
    sibling = File.join(File.dirname(source), File.basename(path))
    path = sibling if !File.file?(path) && File.file?(sibling)
    [path, "#{path}.mlxmeta.json"].each do |file|
      raise Errno::ENOENT, file unless File.file?(file)
    end
    path
  end

  def self.remove_temporary(path)
    FileUtils.rm_f([path, "#{path}.mlxmeta.json"])
  end
end
