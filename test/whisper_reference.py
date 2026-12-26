"""Export a tiny upstream Whisper model, quantized weights and reference outputs."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

import mlx.core as mx
import mlx.nn as nn

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "benchmark" / "python"))
from run_model import import_module_without_package_init

package = root / "mlx-examples" / "whisper" / "mlx_whisper"
whisper = import_module_without_package_init("mlx_whisper", package, "whisper")
from mlx_whisper.audio import log_mel_spectrogram
from mlx_whisper.tokenizer import get_tokenizer


def main(destination: Path):
    mx.set_default_device(mx.gpu if os.getenv("MLX_DEFAULT_DEVICE") == "gpu" else mx.cpu)
    mx.random.seed(42)
    dims = whisper.ModelDimensions(80, 16, 32, 2, 1, 51865, 32, 32, 2, 1)
    model = whisper.Whisper(dims, dtype=mx.float32)
    model.eval()
    model.save_weights(str(destination / "model.safetensors"))
    config = asdict(dims)
    (destination / "config.json").write_text(json.dumps(config))

    audio = mx.random.normal((dims.n_audio_ctx * 2 * 160,))
    mel = log_mel_spectrogram(audio)
    tokens = mx.array([[50258, 50259, 50359, 50363, 10]])
    lang_id, probs = model.detect_language(mel)
    decoded = model.decode(mel, language="en", fp16=False, without_timestamps=True, sample_len=4)
    expected = {
        "samples": audio, "mel80": mel, "mel128": log_mel_spectrogram(audio, n_mels=128),
        "tokens": tokens, "logits": model(mel[None], tokens),
    }
    text = "Transformer's 2026 test!\n中文 été 🌲"
    result = {
        "text": text, "language": lang_id.item(), "language_probs": probs,
        "tokens": decoded.tokens, "no_speech_prob": decoded.no_speech_prob,
    }
    for multilingual in [True, False]:
        tokenizer = get_tokenizer(multilingual)
        result["multilingual" if multilingual else "english"] = {
            "ids": tokenizer.encode(text), "suppress": tokenizer.non_speech_tokens,
            "sequence": tokenizer.sot_sequence_including_notimestamps,
        }
    (destination / "expected.json").write_text(json.dumps(result))

    quantized = destination / "quantized"
    quantized.mkdir()
    config["quantization"] = {"group_size": 32, "bits": 4}
    nn.quantize(model, **config["quantization"])
    model.save_weights(str(quantized / "model.safetensors"))
    (quantized / "config.json").write_text(json.dumps(config))
    expected["quantized"] = model(mel[None], tokens)
    mx.save_safetensors(str(destination / "expected.safetensors"), expected)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
