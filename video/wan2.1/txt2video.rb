# frozen_string_literal: true

require_relative "wan/cli"
require_relative "wan/dsl"

Wan::CLI.run(ARGV, image: false, model_class: Wan::DSLModel) if $PROGRAM_NAME == __FILE__
