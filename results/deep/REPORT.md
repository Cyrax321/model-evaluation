# Deep evaluation report — Cyrax321 models (unquantized)

Protocol: frozen public benchmarks, full-corpus retrieval / closed-loop
rollouts, official metrics, baselines from the model cards.
Latest runs: Colab Tesla T4 (CUDA) — see `device` field in each JSON.
Earlier local baselines: Apple M1 · 8 GB · CPU. Quantized exports excluded;
Twinkie and all QwerySmith/tui-voice models excluded per request.

## riea-r1-small (multilingual retrieval embeddings)

Benchmarks: BEIR SciFact / NFCorpus (NanoBEIR-en subsets), full corpus.

### SciFact
  | metric | value |
  |---|---|
  | recall@1 | 0.0211 |
  | recall@5 | 0.0356 |
  | recall@10 | 0.0679 |
  | ndcg@10 | 0.0383 |
  | mrr@10 | 0.0311 |
  | map@10 | 0.0302 |
  | precision@10 | 0.008 |
  | n_queries | 300 |
  | n_corpus | 5183 |
  | emb_dim | 384 |

  peak RSS 1679.6 MB · doc encode {'mean_ms': 4.36, 'p50_ms': 4.34, 'p95_ms': 4.48, 'n': 21} · query encode {'mean_ms': 1.45, 'p50_ms': 1.72, 'p95_ms': 1.72, 'n': 2}

### NFCorpus
  | metric | value |
  |---|---|
  | recall@1 | 0.0009 |
  | recall@5 | 0.0104 |
  | recall@10 | 0.0135 |
  | ndcg@10 | 0.029 |
  | mrr@10 | 0.0807 |
  | map@10 | 0.0753 |
  | precision@10 | 0.0214 |
  | n_queries | 323 |
  | n_corpus | 3633 |
  | emb_dim | 384 |

  peak RSS 1679.6 MB · doc encode {'mean_ms': 4.62, 'p50_ms': 4.63, 'p95_ms': 4.77, 'n': 15} · query encode {'mean_ms': 0.77, 'p50_ms': 0.84, 'p95_ms': 0.84, 'n': 2}

Published card reference (NanoBEIR-en avg, fp32 384d): recall@1 0.3566 · recall@10 0.6862 · ndcg@10 0.5552 (see README).
Note: subset numbers here are per-subset, not the 13-subset mean.

## MIEU-M1-Nano (memory gatekeeper / bi-encoder / conflict reranker)

### Retrieval — SciFact
  | metric | value |
  |---|---|
  | recall@1 | 0.5543 |
  | recall@5 | 0.7366 |
  | recall@10 | 0.7937 |
  | ndcg@10 | 0.6833 |
  | mrr@10 | 0.6575 |
  | map@10 | 0.6494 |
  | precision@10 | 0.09 |
  | n_queries | 300 |
  | n_corpus | 5183 |
  | emb_dim | 256 |

### Retrieval — NFCorpus
  | metric | value |
  |---|---|
  | recall@1 | 0.0435 |
  | recall@5 | 0.1047 |
  | recall@10 | 0.1343 |
  | ndcg@10 | 0.2853 |
  | mrr@10 | 0.4907 |
  | map@10 | 0.4434 |
  | precision@10 | 0.2142 |
  | n_queries | 323 |
  | n_corpus | 3633 |
  | emb_dim | 256 |

Conflict probe: contradiction scored highest in 1/3 constructed cases (ordering probe; no labelled conflict set ships with the model).

## Calibron (offline RL, Hopper)

Protocol: mujoco/hopper/medium-v0, seed=42 split, target_return=3600 · windows: 0

### calibron-d1-nano
- closed_loop_authors_protocol: `{"rollout_mean_return": 3462.798008146693, "rollout_std_return": 289.91233590843484, "rollout_mean_length": 948.8, "rollout_episodes": 10.0}`

### calibron-d1-small
- closed_loop_authors_protocol: `{"rollout_mean_return": 3574.1359646168835, "rollout_std_return": 14.35414803778889, "rollout_mean_length": 1000.0, "rollout_episodes": 10.0}`
- published (CUDA): return 3574.1371132187355 ± 14.351677400522924 · NLL -1.2817274682601172 · MSE 0.057463426142930984 · noisy MSE 0.07726708169119557

## MIEU-M1-Mini (bi-temporal JSON consolidator, Qwen3-0.6B)

Summary: `{"schema_valid_rate": 1.0, "n_schema_samples": 5, "any_respects_move": true, "any_supersedes_austin": true}`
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
