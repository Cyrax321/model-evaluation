"""Shared device / download helpers for the deep evals.

Makes the same scripts run fast on a Colab T4 (CUDA) and still work on
the local Apple M1 (CPU/MPS fallback is handled by torch/onnxruntime
provider selection). Nothing here imports GPU-only packages at module
load, so local CPU runs are unaffected.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

def is_colab():
    return os.path.exists("/content") or "google.colab" in os.environ.get("COLAB_RELEASE_TAG", "") or os.path.isdir("/content")

def torch_device():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.device("cuda"), "cuda"
        if torch.backends.mps.is_available():
            return torch.device("mps"), "mps"
    except Exception:
        pass
    import torch
    return torch.device("cpu"), "cpu"

def torch_dtype(device_kind):
    import torch
    # T4 does fp16 well; M1 CPU is fastest/correctest in fp32.
    if device_kind == "cuda":
        return torch.float16
    return torch.float32

def ort_providers():
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in avail:
        # CUDA first; CPU fallback keeps a bad graph from hard-crashing.
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CoreMLExecutionProvider" in avail:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]

def default_batch():
    # T4 (16 GB): 256 keeps ModernBERT/mmBERT retrieval in minutes.
    # Local M1 CPU stays at 32 to avoid OOM/slowdowns on 8 GB.
    _, kind = torch_device()
    if kind == "cuda":
        return 256
    if kind == "mps":
        return 64
    return 32

def ort_session(path):
    """InferenceSession with GPU providers when available; falls back to CPU
    if the CUDA EP fails to initialize (common on Colab T4 + fp32 graphs)."""
    import onnxruntime as ort
    path = str(path)
    try:
        return ort.InferenceSession(path, providers=ort_providers())
    except Exception:
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"])

def ensure_local_file(repo_id, filename, dest_dir):
    """hf_hub_download into dest_dir if the file is not already there."""
    dest = Path(dest_dir) / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    from huggingface_hub import hf_hub_download
    hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(dest_dir))
    return dest

def deep_results_dir():
    d = ROOT / "results" / "deep"
    d.mkdir(parents=True, exist_ok=True)
    return d
