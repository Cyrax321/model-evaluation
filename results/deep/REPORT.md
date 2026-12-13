# Deep evaluation report — Cyrax321 models (local, unquantized)

Protocol: frozen public benchmarks, full-corpus retrieval / closed-loop
rollouts, official metrics, baselines from the model cards. All runs on
Apple M1 · 8 GB · CPU unless noted. Quantized exports are excluded;
Twinkie and all QwerySmith/tui-voice models excluded per request.

## riea-r1-small (multilingual retrieval embeddings)

Benchmarks: BEIR SciFact / NFCorpus (NanoBEIR-en subsets), full corpus.

### SciFact
  | metric | value |
  |---|---|
  | recall@1 | 0.0459 |
  | recall@5 | 0.1148 |
  | recall@10 | 0.1584 |
  | ndcg@10 | 0.0935 |
  | mrr@10 | 0.0779 |
  | map@10 | 0.0758 |
  | precision@10 | 0.0183 |
  | n_queries | 300 |
  | n_corpus | 5183 |
  | emb_dim | 384 |

  peak RSS 1343584.0 MB · doc encode {'mean_ms': 59.34, 'p50_ms': 59.48, 'p95_ms': 65.71, 'n': 162} · query encode {'mean_ms': 17.0, 'p50_ms': 16.79, 'p95_ms': 23.83, 'n': 10}

### NFCorpus
  | metric | value |
  |---|---|
  | recall@1 | 0.0076 |
  | recall@5 | 0.025 |
  | recall@10 | 0.0351 |
  | ndcg@10 | 0.0713 |
  | mrr@10 | 0.1578 |
  | map@10 | 0.1388 |
  | precision@10 | 0.0548 |
  | n_queries | 323 |
  | n_corpus | 3633 |
  | emb_dim | 384 |

  peak RSS 1343584.0 MB · doc encode {'mean_ms': 64.47, 'p50_ms': 64.18, 'p95_ms': 69.7, 'n': 114} · query encode {'mean_ms': 6.13, 'p50_ms': 6.23, 'p95_ms': 11.15, 'n': 11}

Published card reference (NanoBEIR-en avg, fp32 384d): recall@1 0.3566 · recall@10 0.6862 · ndcg@10 0.5552 (see README).
Note: subset numbers here are per-subset, not the 13-subset mean.

## MIEU-M1-Nano (memory gatekeeper / bi-encoder / conflict reranker)

Conflict probe: contradiction scored highest in 1/3 constructed cases (ordering probe; no labelled conflict set ships with the model).

## Calibron (offline RL, Hopper)

Protocol: mujoco/hopper/medium-v0, seed=42 split, target_return=3600 · windows: 0

### calibron-d1-nano
- closed_loop_authors_protocol: `{"rollout_mean_return": 3484.004966377432, "rollout_std_return": 294.58773960009603, "rollout_mean_length": 949.6, "rollout_episodes": 10.0}`

### calibron-d1-small
- closed_loop_authors_protocol: `{"rollout_mean_return": 3574.0114325131553, "rollout_std_return": 13.659598942722035, "rollout_mean_length": 1000.0, "rollout_episodes": 10.0}`
- published (CUDA): return 3574.1371132187355 ± 14.351677400522924 · NLL -1.2817274682601172 · MSE 0.057463426142930984 · noisy MSE 0.07726708169119557

## MIEU-M1-Mini (bi-temporal JSON consolidator, Qwen3-0.6B)

Summary: `{"schema_valid_rate": 1.0, "n_schema_samples": 3, "any_respects_move": true, "any_supersedes_austin": true}`
- schema_validity_x3: 3 sample(s); first output head: `<think>
Okay, let's see. The user moved from Austin to Seattle last week. I need to create a JSON object for their new memory. The keys are subject, predicate, `
- general_chat: 1 sample(s); first output head: `<think>
Okay, the user wants a simple explanation of quantum computing in two sentences. Let me start by recalling what I know. Quantum computing uses qubits in`
- arithmetic: 1 sample(s); first output head: `<think>
Okay, so I need to calculate 84 multiplied by 3 divided by 2. Let me think about how to approach this. First, I remember that when you multiply and divi`
- identity: 1 sample(s); first output head: `<think>
Okay, the user said "Hi, what can you help me with?" I need to respond in a friendly and helpful way. Let me think about the best way to approach this.
`

## How to re-run

```bash
.venv/bin/python scripts/deep/eval_riea.py --subsets SciFact,NFCorpus
.venv/bin/python scripts/deep/eval_mieu_nano.py --subsets SciFact,NFCorpus
.venv/bin/python scripts/deep/eval_calibron.py   # needs calibron pkg + mujoco/minari
.venv/bin/python scripts/deep/eval_mieu_mini.py  # needs FP16 safetensors download
.venv/bin/python scripts/deep/report.py
```
