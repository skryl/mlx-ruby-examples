import json
import sys

import sentencepiece.sentencepiece_model_pb2 as model

payload = json.load(sys.stdin)
tokens = payload["tokens"]
bos = int(payload["bos"])
eos = int(payload["eos"])
unk = int(payload["unk"])
scores = payload.get("scores")
token_types = payload.get("token_types")

byte_tokens = {f"<0x{i:02X}>" for i in range(256)}
has_bytes = byte_tokens.issubset(tokens)

normalizer_spec = model.NormalizerSpec(
    name="identity",
    precompiled_charsmap=b"",
    add_dummy_prefix=True,
    remove_extra_whitespaces=False,
    normalization_rule_tsv=b"",
)
trainer_spec = model.TrainerSpec(
    model_type="BPE",
    vocab_size=len(tokens),
    input_format="text",
    split_by_unicode_script=True,
    split_by_whitespace=True,
    split_by_number=True,
    treat_whitespace_as_suffix=False,
    split_digits=True,
    allow_whitespace_only_pieces=True,
    vocabulary_output_piece_score=True,
    byte_fallback=has_bytes,
    unk_id=unk,
    bos_id=bos,
    eos_id=eos,
    pad_id=-1,
    unk_piece="<unk>",
    bos_piece="<s>",
    eos_piece="</s>",
    pad_piece="<pad>",
    pretokenization_delimiter="",
)
m = model.ModelProto(trainer_spec=trainer_spec, normalizer_spec=normalizer_spec)

for i, token in enumerate(tokens):
    score = scores[i] if scores else 0
    if token_types is not None:
        token_type = token_types[i]
    elif i == unk:
        token_type = model.ModelProto.SentencePiece.UNKNOWN
    elif i in (bos, eos):
        token_type = model.ModelProto.SentencePiece.CONTROL
    elif has_bytes and token in byte_tokens:
        token_type = model.ModelProto.SentencePiece.BYTE
    else:
        token_type = model.ModelProto.SentencePiece.NORMAL
    m.pieces.append(
        model.ModelProto.SentencePiece(piece=token, score=float(score), type=int(token_type))
    )

with open(sys.argv[1], "wb") as output:
    output.write(m.SerializeToString())
