"""Download the *unquantized* originals (replace the int8/GGUF-Q4 picks).

- calibron-d1-nano/small : already FP32 safetensors, nothing to do
- riea-r1-small          : onnx/riea-r1-small-fp32.onnx          (563 MB)
- MIEU-M1-Nano           : onnx-int8/*_fp32.onnx encode+conflict  (~1.19 GB)
- MIEU-M1-Mini           : model.safetensors (FP16, 1.19 GB) + config/tokenizer
- twinkie-2b             : model.safetensors-00001-of-00001 (BF16, 4.55 GB)
                           WARNING: needs ~4.6 GB free; check disk first.

Excluded per request: all QwerySmith* and tui-voice-mini-ml.
"""
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "riea-r1-small": [
        "onnx/riea-r1-small-fp32.onnx",
    ],
    "MIEU-M1-Nano": [
        "onnx-int8/mieu_m1_nano_encode_fp32.onnx",
        "onnx-int8/mieu_m1_nano_conflict_fp32.onnx",
    ],
    "MIEU-M1-Mini": [
        "config.json", "generation_config.json", "chat_template.jinja",
        "tokenizer.json", "tokenizer_config.json", "model.safetensors",
    ],
    "twinkie-2b": [
        "config.json", "generation_config.json", "chat_template.jinja",
        "tokenizer.json", "tokenizer_config.json",
        "model.safetensors.index.json",
        "model.safetensors-00001-of-00001.safetensors",
    ],
}


def main(selected=None):
    for repo, files in MODELS.items():
        if selected and repo not in selected:
            continue
        dest = ROOT / "models" / repo
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            print(f"downloading {repo}/{f} ...", flush=True)
            hf_hub_download(repo_id=f"Cyrax321/{repo}", filename=f,
                            local_dir=str(dest))
        print(f"done: {repo}", flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
