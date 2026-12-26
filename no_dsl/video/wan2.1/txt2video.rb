# frozen_string_literal: true

require_relative "../../../video/wan2.1/wan/cli"

Wan::CLI.run(ARGV, image: false, model_class: Wan::WanModel) if $PROGRAM_NAME == __FILE__
