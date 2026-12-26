import json
import sys
import sentencepiece as spm

sp = spm.SentencePieceProcessor(model_file=sys.argv[1])
op = sys.argv[2]

if op == "ids":
    print(json.dumps({"bos_id": sp.bos_id(), "eos_id": sp.eos_id()}))
elif op == "encode":
    print(json.dumps(sp.encode(sys.stdin.read())))
elif op == "decode":
    toks = json.load(sys.stdin)
    print(json.dumps(sp.decode(toks)))
else:
    raise ValueError(f"unsupported op: {op}")
