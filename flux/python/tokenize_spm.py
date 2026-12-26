"""Encode a whole FLUX prompt batch in one SentencePiece session."""

import json
import sys

from sentencepiece import SentencePieceProcessor

sp = SentencePieceProcessor(model_file=sys.argv[1])
prompts = json.load(sys.stdin)
json.dump(
    {
        "ids": [sp.pad_id(), sp.bos_id(), sp.eos_id()],
        "tokens": sp.encode(prompts) if prompts else [],
    },
    sys.stdout,
)
