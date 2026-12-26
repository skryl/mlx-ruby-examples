import argparse
from pathlib import Path

import numpy as np
from transformers import T5ForConditionalGeneration

SHARED_REPLACEMENT_PATTERNS = [
    (".block.", ".layers."),
    (".k.", ".key_proj."),
    (".o.", ".out_proj."),
    (".q.", ".query_proj."),
    (".v.", ".value_proj."),
    ("shared.", "wte."),
    ("lm_head.", "lm_head.linear."),
    (".layer.0.layer_norm.", ".ln1."),
    (".layer.1.layer_norm.", ".ln2."),
    (".layer.2.layer_norm.", ".ln3."),
    (".final_layer_norm.", ".ln."),
    (
        "layers.0.layer.0.SelfAttention.relative_attention_bias.",
        "relative_attention_bias.embeddings.",
    ),
]

ENCODER_REPLACEMENT_PATTERNS = [
    (".layer.0.SelfAttention.", ".attention."),
    (".layer.1.DenseReluDense.", ".dense."),
]

DECODER_REPLACEMENT_PATTERNS = [
    (".layer.0.SelfAttention.", ".self_attention."),
    (".layer.1.EncDecAttention.", ".cross_attention."),
    (".layer.2.DenseReluDense.", ".dense."),
]


def replace_key(key: str) -> str:
    for old, new in SHARED_REPLACEMENT_PATTERNS:
        key = key.replace(old, new)
    if key.startswith("encoder."):
        for old, new in ENCODER_REPLACEMENT_PATTERNS:
            key = key.replace(old, new)
    elif key.startswith("decoder."):
        for old, new in DECODER_REPLACEMENT_PATTERNS:
            key = key.replace(old, new)
    return key


def convert(model_name, dtype, output):
    dtype = getattr(np, dtype)
    model = T5ForConditionalGeneration.from_pretrained(model_name, torch_dtype="auto")
    # The Ruby model shares its token embedding between the two stacks,
    # and with the output projection when tie_word_embeddings is enabled.
    duplicates = {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
    if model.config.tie_word_embeddings:
        duplicates.add("lm_head.weight")
    weights = {
        replace_key(k): v.detach().float().cpu().numpy().astype(dtype)
        for k, v in model.state_dict().items()
        if k not in duplicates
    }
    out_path = output or f"{model_name.replace('/', '-')}.npz"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving weights to {out_path}")
    np.savez(out_path, **weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert T5 weights to MLX-Ruby format")
    parser.add_argument("--model", type=str, default="t5-small")
    parser.add_argument("--dtype", type=str, choices=["float16", "float32"], default="float32")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()
    convert(args.model, args.dtype, args.output or None)
