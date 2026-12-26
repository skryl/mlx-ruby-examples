"""Write a tiny FLUX checkpoint in the original external layouts and formats."""

import json
import os
from dataclasses import asdict
from pathlib import Path
import sys

import mlx.core as mx
from mlx.utils import tree_flatten
import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlx-examples" / "flux"))
from flux.autoencoder import AutoEncoder, AutoEncoderParams
from flux.clip import CLIPTextModel, CLIPTextModelConfig
from flux.model import Flux, FluxParams
from flux.t5 import T5Config, T5Encoder
from flux.tokenizers import CLIPTokenizer, T5Tokenizer


def export(module, file, rename=lambda k: k, transform=lambda k, v: v):
    weights = {rename(k): transform(k, v) for k, v in tree_flatten(module.parameters())}
    mx.save_safetensors(str(file), weights)


def flow_key(key):
    for module in ("img_mlp", "txt_mlp", "adaLN_modulation"):
        key = key.replace(f".{module}.layers.", f".{module}.")
    if key.endswith(("query_norm.weight", "key_norm.weight")):
        key = key.removesuffix("weight") + "scale"
    return "model.diffusion_model." + key


def conv_weight(key, weight):
    if weight.ndim == 4:
        return weight.transpose(0, 3, 1, 2)
    if weight.ndim == 2:
        return weight[:, :, None, None]
    return weight


def clip_key(key):
    if key.startswith("layers."):
        key = "encoder." + key
    if "_embedding." in key:
        key = "embeddings." + key
    for name in ("query", "key", "value"):
        key = key.replace(f"{name}_proj.", f"{name[0]}_proj.")
    key = key.replace("attention.", "self_attn.").replace("linear", "mlp.fc")
    return "text_model." + key


def t5_key(key):
    key = key.replace("wte.", "shared.").replace(".layers.", ".block.")
    key = key.replace(
        "relative_attention_bias.embeddings.", "block.0.layer.0.SelfAttention.relative_attention_bias."
    )
    for name in ("query", "key", "value", "out"):
        key = key.replace(f".attention.{name}_proj.", f".layer.0.SelfAttention.{name[0]}.")
    return (
        key.replace(".dense.", ".layer.1.DenseReluDense.")
        .replace(".ln1.", ".layer.0.layer_norm.")
        .replace(".ln2.", ".layer.1.layer_norm.")
        .replace(".ln.", ".final_layer_norm.")
    )


def write_files(root):
    for name in ("text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2"):
        (root / name).mkdir(parents=True, exist_ok=True)
    prompt = "cat cat"
    vocab = {"<|startoftext|>": 30, "<|endoftext|>": 31, "cat</w>": 2}
    (root / "tokenizer/vocab.json").write_text(json.dumps(vocab))
    (root / "tokenizer/merges.txt").write_text("#version: 0.2\nc a\nca t</w>\n")
    clip_tokens = CLIPTokenizer({("c", "a"): 0, ("ca", "t</w>"): 1}, vocab).encode(prompt)
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["cat cat", "cat run", "river", "feed the cat"]),
        model_prefix=str(root / "tokenizer_2/spiece"), vocab_size=32, pad_id=0,
        unk_id=2, eos_id=1, bos_id=-1, hard_vocab_limit=False, minloglevel=2,
    )
    t5_tokens = T5Tokenizer(str(root / "tokenizer_2/spiece.model")).encode(prompt, pad=False)

    clip_config = dict(
        num_hidden_layers=9, hidden_size=16, num_attention_heads=2,
        vocab_size=32, max_position_embeddings=16, hidden_act="quick_gelu",
    )
    (root / "text_encoder/config.json").write_text(json.dumps(clip_config))
    clip = CLIPTextModel(CLIPTextModelConfig.from_dict(clip_config))
    export(clip, root / "text_encoder/model.safetensors", clip_key)
    pooled = clip(clip_tokens).pooled_output

    t5_config = T5Config(
        vocab_size=32, num_layers=2, num_heads=2, relative_attention_num_buckets=8,
        d_kv=8, d_model=24, d_ff=32, feed_forward_proj="gated-gelu", tie_word_embeddings=False,
    )
    (root / "text_encoder_2/config.json").write_text(json.dumps(asdict(t5_config)))
    t5 = T5Encoder(t5_config)
    weights = [(t5_key(k), v) for k, v in tree_flatten(t5.parameters())]
    index = {}
    for shard in range(2):
        name = f"model-{shard}.safetensors"
        tensors = dict(weights[shard::2])
        mx.save_safetensors(str(root / "text_encoder_2" / name), tensors)
        index.update(dict.fromkeys(tensors, name))
    (root / "text_encoder_2/model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    text = t5(t5_tokens)

    ae_config = AutoEncoderParams(
        resolution=16, in_channels=3, out_ch=3, ch=32, ch_mult=[1, 2, 2, 2],
        num_res_blocks=1, z_channels=16, scale_factor=0.3611, shift_factor=0.1159,
    )
    ae = AutoEncoder(ae_config)
    ae.eval()
    export(ae, root / "ae.safetensors", transform=conv_weight)
    image = mx.random.normal((1, 16, 16, 3))
    latent = ae.encode(image)
    decoded = ae.decode(latent)

    params = FluxParams(
        in_channels=64, vec_in_dim=16, context_in_dim=24, hidden_size=32,
        mlp_ratio=2.0, num_heads=2, depth=1, depth_single_blocks=1,
        axes_dim=[4, 6, 6], theta=10_000, qkv_bias=True, guidance_embed=True,
    )
    flow = Flux(params)
    export(flow, root / "flux1-dev.safetensors", flow_key)
    (root / "params.json").write_text(json.dumps({"flow": asdict(params), "ae": asdict(ae_config)}))
    packed = latent.transpose(0, 3, 1, 2).reshape(1, 1, 64)
    prediction = flow(
        packed, mx.zeros((1, 1, 3)), text, mx.zeros((1, text.shape[1], 3)),
        mx.array([0.3]), pooled, mx.array([4.0]),
    )
    mx.save_safetensors(str(root / "expected.safetensors"), dict(
        image=image, latent=latent, decoded=decoded, clip_tokens=clip_tokens,
        t5_tokens=t5_tokens, pooled=pooled, text=text, prediction=prediction,
    ))


if __name__ == "__main__":
    mx.set_default_device(getattr(mx, os.environ.get("MLX_DEFAULT_DEVICE", "cpu")))
    mx.random.seed(17)
    write_files(Path(sys.argv[1]))
