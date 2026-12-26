# frozen_string_literal: true

require_relative "../../../video/wan2.1/checks"

Wan::Checks.run(Wan::WanModel) if $PROGRAM_NAME == __FILE__
