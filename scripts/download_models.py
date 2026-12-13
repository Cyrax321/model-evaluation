"""Selective downloads: smallest runnable variant of each in-scope model.

Skips all QwerySmith* repos and tui-voice-mini-ml per request.
Disk on this machine is tight, so fp32 duplicates, trainer states,
baseline .pt checkpoints and logs are NOT downloaded.
"""
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "calibron-d1-nano": [
        "config.json", "model.safetensors", "scaler.json", "README.md",
    ],
    "calibron-d1-small": [
        "config.json", "model.safetensors", "scaler.json", "README.md",
        "dataset_meta.json",
        "runs/eval_calibron.json", "runs/eval_calibron_nano.json",
        "runs/eval_decision_transformer.json", "runs/eval_mlp.json",
        "runs/eval_transformer.json", "runs/benchmark_comparison.json",
    ],
    "riea-r1-small": [
        "ria_config.json", "tokenizer.json", "tokenizer_config.json",
        "onnx/riea-r1-small-int8.onnx",
    ],
    "MIEU-M1-Nano": [
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "calibrated_thresholds.json", "README.md",
        "onnx-int8/mieu_m1_nano_encode_int8.onnx",
        "onnx-int8/mieu_m1_nano_conflict_int8.onnx",
        "onnx-int8/mieu_m1_nano_state_gate.onnx",
    ],
    "MIEU-M1-Mini": [
        "gguf/MIEU-M1-Mini-Q4_K_M.gguf",
    ],
    "twinkie-2b": [
        "twinkie-2b.Q4_K_M.gguf",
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
        print(f"done: {repo}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
