# Post Pack v2 — One Model Per Post (Starting From Zero)

> LinkedIn + X, one model at a time. Day 1 = intro ("first post"), then:
> Calibron → MIEU-Nano → MIEU-Mini → RIEA (honest) → reliability lessons → what's next.
> Copy-paste ready. Numbers = T4 + M1 runs in results/deep/.

---

## Before you post anything (5-min LinkedIn setup)

1. **Headline:** your current role + "Open-source AI models @ Cyrax321" (keep it simple)
2. **Featured section:** pin the Model Evaluation repo + Hugging Face profile (after Day 1 post)
3. **Profile photo + banner:** any clean one — matters more than copy for a first post
4. **About section (2 lines):** "I build small, reproducible ML models and benchmark them in public — including the failures. Code + models open. T4/M1, PyTorch, BEIR/Minari."

---

## DAY 1 — First post (LinkedIn) + X launch

### LinkedIn
Hi LinkedIn 👋

First post here — so a quick intro: I build small, open-source ML models, then benchmark them in public like a stranger would. Including the failures.

Today I'm starting a series: one model at a time, real public benchmarks (BEIR / MuJoCo), run on Apple M1 + a free Colab T4, with code anyone can re-run.

Up first this week:
• Calibron — offline-RL decision model (Hopper)
• MIEU-M1-Nano — agent-memory retriever
• MIEU-M1-Mini — 0.6B structured-memory consolidator
• RIEA — multilingual retrieval embeddings (and an honest export failure)

No hype numbers without a script to reproduce them. That's the rule.

If you build/reproduce models, I'd love to connect and compare notes.

Repo + all results: https://github.com/Cyrax321/model-evaluation
Models: https://huggingface.co/Cyrax321

#MachineLearning #OpenSource #BuildInPublic #AIResearch

### X (Day 1)
First post here too 👋

I build small open models, then benchmark them in public — failures included.

Starting today: one model at a time. Real benchmarks (BEIR/MuJoCo), M1 + Colab T4, reproducible scripts.

Up first: Calibron 👇

Code: github.com/Cyrax321/model-evaluation

---

## DAY 2 — Calibron (LinkedIn + X thread of 3)

### LinkedIn
**Post 1/4 — Calibron (offline RL)**

Model of the day: Calibron-d1, a compact uncertainty-aware decision model for offline reinforcement learning (Hopper-v5).

Why it's interesting: most decision models trade quality for compute. Calibron fuses state + return + previous action into one token per step (⅓ the sequence), with adaptive-depth routing and a calibrated uncertainty head — at 0.35M–2.3M parameters.

The reproducibility test (10 closed-loop episodes, target return 3600):
• d1-small (2.27M): **3574.14 ± 14.35** — published: 3574.14 ± 14.35
• d1-nano (348K): **3462.80 ± 289.91** — published: 3462.99 ± 289.96

Exact reproduction on a free Colab T4, months later, different machine.

Honest note: my first local run scored ~920. My bug — I fed zero previous-actions instead of real action history. Using the authors' own rollout protocol fixed it instantly. Most "model failures" are harness bugs; audit the harness first.

Code (train/eval/export, tests): https://github.com/Cyrax321/calibron
Benchmarks (1-click T4): https://github.com/Cyrax321/model-evaluation
Models: https://huggingface.co/Cyrax321/calibron-d1-small · https://huggingface.co/Cyrax321/calibron-d1-nano

Try reproducing it — then tell me your number.

#ReinforcementLearning #OfflineRL #PyTorch #Reproducibility #OpenSource

### X thread (3 posts)
**1/3** Calibron-d1 (offline RL, Hopper) — my favourite kind of result: an exact reproduction. 🧵

Published small: 3574.14 ± 14.35
T4 rerun: 3574.14 ± 14.35 — identical to 2 decimal places.

**2/3** nano (348K params, 5.1× smaller than Decision Transformer): 3462.80 ± 289.91 vs published 3462.99. Also matches.

**3/3** First try scored ~920. My harness forgot previous-action history. Fix → exact match.

Lesson: audit your eval before blaming the model.

Reproduce it: github.com/Cyrax321/model-evaluation

---

## DAY 3 — MIEU-M1-Nano (LinkedIn + X thread of 3)

### LinkedIn
**Post 2/4 — MIEU-M1-Nano (agent memory retriever)**

Model of the day: MIEU-M1-Nano — the front-end of an agent-memory system: salience gate + 256-d bi-encoder + conflict reranker, in one 149M model. Its job: decide what in a conversation is worth remembering, and retrieve it later.

BEIR retrieval (full corpus, T4):
• SciFact (300 queries / 5,183 docs): **nDCG@10 0.683 · Recall@10 0.794 · Recall@1 0.554**
• NFCorpus (323 / 3,633): nDCG@10 0.285 · Recall@10 0.134 · MRR@10 0.491

Query latency ~4 ms on T4. On SciFact, retrieval genuinely works.

Honest limits, because they matter:
• NFCorpus is weak — reported as-is, not cherry-picked away
• Conflict head: only 1/3 on my small ordering probe (no labelled conflict set ships with the model yet — flagged in the report)

Code: https://github.com/Cyrax321/mieu
Benchmarks: https://github.com/Cyrax321/model-evaluation

Next in series: MIEU-M1-Mini.

#Retrieval #AISearch #Embeddings #BEIR #OpenSource

### X thread (3 posts)
**1/3** MIEU-M1-Nano — my agent-memory retriever. BEIR SciFact (5,183 docs):

nDCG@10 **0.683**
Recall@10 **0.794**
Recall@1 **0.554**
~4ms/query on T4 🧵

**2/3** The honest part: NFCorpus nDCG@10 = 0.285. Conflict head 1/3 on probes.

Publishing weak subsets is the whole point — otherwise benchmarks are marketing.

**3/3** Code + numbers: github.com/Cyrax321/mieu · github.com/Cyrax321/model-evaluation

---

## DAY 4 — MIEU-M1-Mini (LinkedIn + X thread of 3)

### LinkedIn
**Post 3/4 — MIEU-M1-Mini (0.6B memory consolidator)**

Model of the day: MIEU-M1-Mini takes a conversation turn + retrieved memories and emits structured bi-temporal JSON atoms (add / update / supersede) — so an agent remembers *when* facts were true, not just what.

Consolidation test (T4, ≥512-token budget):
• Schema-valid JSON: **5/5**
• Correctly handles: "I moved from Austin to Seattle" → Seattle active, Austin superseded
• Speed: ~21 tokens/sec on a free T4

Two practical findings, documented in the repo:
• Needs a ≥512-token budget — its <think> block uses ~270 tokens first; at 160 you get nothing (looks like a model failure, is a config trap)
• Output wraps as `[{...}]` list — parse accordingly

A 0.6B model doing reliable structured consolidation is, I think, under-rated by the "bigger is better" crowd.

Code: https://github.com/Cyrax321/mieu
Benchmarks: https://github.com/Cyrax321/model-evaluation

Last in series tomorrow: RIEA — including a result I didn't enjoy publishing.

#LLM #AgentMemory #StructuredOutput #OpenSource #PyTorch

### X thread (3 posts)
**1/3** A 0.6B model that reliably does structured memory consolidation 🧵

"Moved from Austin to Seattle" →
[{subject: user, object: Seattle, status: active}, Austin → superseded]

Schema-valid: **5/5** on T4.

**2/3** Trap: give it <512 tokens and it outputs *nothing* — the <think> block eats ~270 first.

Looks like a broken model. It's a config trap. Documented so you don't hit it.

**3/3** github.com/Cyrax321/mieu · benchmarks: github.com/Cyrax321/model-evaluation

---

## DAY 5 — RIEA (honest failure post — LinkedIn + X)

### LinkedIn
**Post 4/4 — RIEA-r1-small (and an export bug I'm not hiding)**

Model of the day: RIEA-r1-small, a multilingual long-context retrieval embedder (mmBERT backbone, Matryoshka dims 384/256/128).

The uncomfortable result — bare ONNX FP32 export, full-corpus BEIR on T4:
• SciFact nDCG@10 **0.038**
• NFCorpus nDCG@10 **0.029**

That is *not* the published NanoBEIR average (nDCG@10 0.555). And here's why I don't think it's the model: the standalone ONNX graph contains only the encoder — no MS-SWP pooling, no projection head, no Matryoshka slicing. Mean-pooling its raw output was never going to reproduce the card numbers.

So: export limitation, documented in the repo, with the supported path (`RIAEmbedder` Python API) spelled out. Re-benchmarking via the full Python path is my next run — if that also fails, I'll publish that too.

Why post a "failure"? Because a benchmark you only publish when it flatters you isn't a benchmark.

Code: https://github.com/Cyrax321/riea
Artifacts + caveat: https://github.com/Cyrax321/model-evaluation

#Retrieval #Embeddings #BEIR #HonestAI #OpenSource

### X thread (3 posts)
**1/3** Publishing a bad number today: RIEA bare ONNX export, BEIR SciFact nDCG@10 = **0.038**.

Card claims 0.555 (NanoBEIR avg, full API).

**2/3** Why I believe it's the export, not the model: that ONNX graph has *no* pooling/projection head. I mean-pooled raw encoder output.

Judging a model that way = judging a car by its chassis.

**3/3** Fix documented, Python-API rerun next. If it fails too, I'll post that.

github.com/Cyrax321/riea · github.com/Cyrax321/model-evaluation

---

## DAY 6 — Lessons post (LinkedIn + X) — no model, pure credibility

### LinkedIn
Benchmarking my own 4 models taught me more than training them did:

1. **Reproduce with the authors' own eval code first.** My reimplementation scored 920 where the real protocol scored 3574.
2. **Exports lie by omission.** A missing pooling head turned 0.55 into 0.04.
3. **Token budgets are silent failure modes.** 160 tokens → empty output; 512 → perfect JSON.
4. **Publish the embarrassing subset.** NFCorpus 0.285 next to SciFact 0.683 is what honest numbers look like.

All scripts, raw JSONs, and 1-click Colab T4 notebooks:
https://github.com/Cyrax321/model-evaluation

Series recap: Calibron ✅ exact · MIEU-Nano ✅ retrieves (mixed subsets) · MIEU-Mini ✅ 5/5 structured · RIEA ⚠️ export caveat documented.

What model should I benchmark (or re-benchmark properly) next?

#MachineLearning #Reproducibility #AIResearch #BuildInPublic

### X
4 models benchmarked. 4 lessons:

1. Use authors' eval code first (920 → 3574)
2. Exports omit heads (0.55 → 0.04)
3. Token budget = silent failure (160 → ∅, 512 → perfect)
4. Publish the embarrassing subset

Full data: github.com/Cyrax321/model-evaluation

---

## DAY 7 — What's next (LinkedIn + X)

### LinkedIn
**What's next in this series**

Two follow-ups I owe the numbers above:
1. **RIEA via the full Python API** (`RIAEmbedder`: MS-SWP + projection + Matryoshka) — the fair test of the card's 0.555 claim.
2. **Calibron open-loop** (MSE/NLL on Minari test windows) — closed-loop reproduced exactly; open-loop needs the dataset download flag fixed.

I'll post both, whatever they show.

If you run either benchmark on your own machine/T4, send me your numbers — independent reruns are the point.

Repo: https://github.com/Cyrax321/model-evaluation

#OpenSource #Benchmarking #Reproducibility

### X
What's next:
1. RIEA fair rerun (full Python API, not bare ONNX)
2. Calibron open-loop MSE/NLL

Posting both, whatever they show. Run them yourself meanwhile 👇
github.com/Cyrax321/model-evaluation

---

## Posting mechanics (do these, they matter at zero followers)

- **One model per day, same time.** Series > one-off rant. Days 1–7 above.
- **LinkedIn:** attach 1 image per post (REPORT.md table crop / Colab T4 screenshot). Add repo link in Featured after Day 1.
- **X:** post thread, then pin tweet #1. Reply to your own thread with repo link if link reach is throttled.
- **Engagement loop:** comment thoughtfully on 5 posts/day in ML/open-source (benchmarks, T4/Colab, retrieval). Early reach comes from comments, not posts.
- **Never:** claim RIEA 0.038 as "the model score" without "bare ONNX export" in the same sentence.
- **After Day 7:** pin the Day-6 lessons post; repost Day-5 (RIEA honesty) once when the Python rerun lands.

## Links block (paste everywhere)
- Benchmarks: https://github.com/Cyrax321/model-evaluation
- Models: https://huggingface.co/Cyrax321
- Calibron: https://github.com/Cyrax321/calibron
- MIEU: https://github.com/Cyrax321/mieu
- RIEA: https://github.com/Cyrax321/riea
