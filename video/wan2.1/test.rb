# frozen_string_literal: true

require_relative "wan/dsl"
require_relative "checks"

Wan::Checks.run(Wan::DSLModel) if $PROGRAM_NAME == __FILE__
