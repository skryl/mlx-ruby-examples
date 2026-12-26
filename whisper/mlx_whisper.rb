# frozen_string_literal: true

require File.expand_path("_version", File.dirname(__FILE__))
require File.expand_path("audio", File.dirname(__FILE__))
require File.expand_path("decoding", File.dirname(__FILE__))
require File.expand_path("load_models", File.dirname(__FILE__))
require File.expand_path("timing", File.dirname(__FILE__))
require File.expand_path("tokenizer", File.dirname(__FILE__))
require File.expand_path("transcribe", File.dirname(__FILE__))
require File.expand_path("whisper", File.dirname(__FILE__))
require File.expand_path("writers", File.dirname(__FILE__))

module WhisperExample
  module_function

  def transcribe(*args, **kwargs)
    Transcribe.transcribe(*args, **kwargs)
  end
end
