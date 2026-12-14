# Cyrax321 Model Evaluation

Local install + evaluation of public models from
[huggingface.co/Cyrax321](https://huggingface.co/Cyrax321), **excluding**
all `QwerySmith*` repos and `tui-voice-mini-ml` (per request).

Machine: Apple M1, 8 GB RAM, macOS 26.2 — disk was tight (~4.1 GiB free
at start, ~0.5 GiB free after the unquantized downloads below), so
**unquantized originals** are pulled selectively, one file at a time.

## Models in scope

| Model | Type | Unquantized variant downloaded | Size |
|---|---|---|---|
| `calibron-d1-nano` | Offline RL policy (Hopper, 348k params) | `model.safetensors` (FP32) + config/scaler | ~1.4 MB |
| `calibron-d1-small` | Offline RL policy (Hopper, 2.27M params) | `model.safetensors` (FP32) + config/scaler/evals | ~8.7 MB |
| `riea-r1-small` | Multilingual retrieval embeddings (mmBERT-small) | `onnx/riea-r1-small-fp32.onnx` + tokenizer | ~570 MB |
| `MIEU-M1-Nano` | ModernBERT embeddings / agent memory | `onnx-int8/*_fp32.onnx` encode+conflict + gate + tokenizer | ~1.1 GB |
| `MIEU-M1-Mini` | Text generation (Qwen3-0.6B finetune) | `model.safetensors` (FP16) + config/tokenizer | ~1.19 GB (downloaded) |

Skipped per request: `twinkie-2b` (do not test), and all quantized
variants (int8 ONNX, GGUF Q4/Q8/F16) are superseded by the originals above.

Excluded: `QwerySmith-1.0`, `1.1`, `1.0-Merged`, `1.1-Merged`, `1.0-GGUF`,
`1.1-GGUF`, `2.0-dev-seed1/2/3`, and `tui-voice-mini-ml`.

## Layout

- `models/<model>/` — downloaded weights (git-ignored)
- `scripts/download_models.py` — selective HF downloads (original quantized picks, superseded)
- `scripts/download_unquantized.py` — unquantized originals (FP32 ONNX / FP16 safetensors)
- `scripts/eval_calibron.py` — weight/config audit + open-loop (and closed-loop if mujoco present) checks
- `scripts/eval_embeddings.py` — ONNX embedding sanity: shapes, norms, cosine separation, latency (FP32 exports)
- `scripts/eval_gguf.py` — drives `llama-cli` (llama.cpp) with fixed prompts, records latency/tokens (superseded; Twinkie skipped)
- `results/` — JSON findings per model

## Deep results (real benchmarks, unquantized)

Full write-up: [results/deep/REPORT.md](freemilk://file?path=results/deep/REPORT.md)

| Model | Benchmark | Result (T4 unless noted) | Verdict |
|---|---|---|---|
| calibron-d1-small | Hopper-v5 closed-loop (authors' protocol, 10 eps) | **3574.14 ± 14.35** vs published 3574.14 ± 14.35 | ✅ Reproduces exactly |
| calibron-d1-nano | same | **3462.80 ± 289.91** (len 948.8) vs published 3462.99 ± 289.96 | ✅ Reproduces |
| MIEU-M1-Nano | BEIR SciFact (300 q, 5183 docs) | **nDCG@10 0.683, recall@10 0.794, recall@1 0.554** | ✅ Retrieval works |
| MIEU-M1-Nano | BEIR NFCorpus (323 q, 3633 docs) | nDCG@10 0.285, recall@10 0.134, MRR@10 0.491 | ⚠️ Weak subset |
| MIEU-M1-Nano | Conflict ordering probe (3 cases) | contradiction highest **1/3** | ⚠️ Probe only, no labels ship |
| riea-r1-small | BEIR SciFact (300 q, 5183 docs) | nDCG@10 0.038, recall@10 0.068 (T4 ONNX FP32) | ❌ Bare ONNX export unusable — use Python `RIAEmbedder` |
| riea-r1-small | BEIR NFCorpus (323 q, 3633 docs) | nDCG@10 0.029, recall@10 0.014 | ❌ same |
| MIEU-M1-Mini | Structured consolidation (512-tok, 5 samples, T4) | schema-valid **5/5**, respects Austin→Seattle, supersedes correctly | ✅ Works (needs ≥512 tok; wraps as `[{...}]`) |
| Calibron open-loop | Minari test windows | skipped on T4 — dataset not downloaded (`download=True` needed) | ⏳ Optional follow-up |

## Colab (T4 GPU) — fast reruns

Open in Colab, set **Runtime → T4 GPU**, Run all. First upload this
project's `scripts/` folder to `/content/eval/scripts/` in the Files
pane (the notebooks assert this), then run. Each notebook
auto-downloads missing unquantized weights and writes `results/deep/`:

- [colab/Run_All_Benchmarks.ipynb](freemilk://file?path=colab/Run_All_Benchmarks.ipynb)
- [colab/Run_RIEA.ipynb](freemilk://file?path=colab/Run_RIEA.ipynb) ·
  [colab/Run_MIEU_Nano.ipynb](freemilk://file?path=colab/Run_MIEU_Nano.ipynb) ·
  [colab/Run_MIEU_Mini.ipynb](freemilk://file?path=colab/Run_MIEU_Mini.ipynb) ·
  [colab/Run_Calibron.ipynb](freemilk://file?path=colab/Run_Calibron.ipynb)

Regenerate them anytime with `.venv/bin/python scripts/make_colab.py`.
GPU behaviour is in `scripts/deep/_env.py` (CUDA → fp16 + batch 256 +
CUDAExecutionProvider with CPU fallback; local M1 stays CPU fp32 batch 32).

## Run

```bash
.venv/bin/python scripts/download_unquantized.py   # unquantized originals
.venv/bin/python scripts/eval_embeddings.py        # RIEA + MIEU-Nano (FP32 ONNX)
.venv/bin/python scripts/eval_calibron.py          # Calibron nano + small
```

## Notes

- RIEA ships no Python code in the HF repo (`ria` library referenced in the
  card only), so it is evaluated through its ONNX export with the raw tokenizer.
- Calibron ships no code in the HF repo either; its
  [GitHub repo](https://github.com/Cyrax321/calibron) provides `DecisionPredictor`.
- MIEU-M1-Nano's extra heads (conflict/state-gate ONNX exports) are probed in
  the embedding eval.
