# Post Pack — Cyrax321 Model Benchmarks (All Data)

> Copy-paste ready. Numbers = Colab T4 + local M1, unquantized. Links at bottom.
> Rule: never claim RIEA ONNX numbers as the model score — say "bare ONNX export".

---

## X (Twitter) — Thread (post as thread, 9 posts)

**1/9 🧵**
I benchmarked 4 of my open models — locally (Apple M1) AND on a Colab T4.

Real public benchmarks. Full corpora. No toy prompts.

Results + honest failures. 👇

**2/9 — Calibron (offline RL, Hopper-v5)**
Published: 3574.14 ± 14.35
T4 rerun: **3574.14 ± 14.35** — exact reproduction.
Nano (348k params): 3462.80 ± 289.91 vs published 3462.99.
Same protocol, same seeds. This is what reproducibility should look like.

**3/9 — why it *almost* failed first**
My first rollout scored ~920. Bug was mine: I fed zero previous-actions.
The model was trained with real action history. Fix the harness → exact match.
Lesson: most "model failures" are eval bugs. Audit the harness first.

**4/9 — MIEU-M1-Nano retrieval (BEIR SciFact, 300q / 5183 docs)**
nDCG@10 **0.683** · Recall@10 **0.794** · Recall@1 **0.554**
256-d embeddings, 4ms/query on T4. The memory gatekeeper actually retrieves.

**5/9 — MIEU-M1-Nano weak spot**
NFCorpus: nDCG@10 0.285. And conflict head: contradiction ranked #1 in only 1/3 probe cases.
Publishing the weak numbers too — that's the point of benchmarking your own models.

**6/9 — MIEU-M1-Mini (0.6B consolidator)**
Schema-valid JSON: **5/5** on T4 (~21 tok/s)
Correctly: Austin → Seattle, old fact marked superseded.
Caveat: needs ≥512 tokens (its <think> block eats ~270) and wraps output as `[{...}]`.

**7/9 — RIEA-r1-small: the uncomfortable one**
Bare ONNX FP32 export: SciFact nDCG@10 **0.038**
Not the model — the export graph lacks MS-SWP pooling + projection.
Judging a model by a stripped export is like judging a car by its chassis photo. Python API run is next.

**8/9 — What I learned**
1. Reproduce with the *authors' own* eval code, not your reimplementation
2. Quantized vs FP32 is rarely the issue — pooling/heads are
3. Always publish the subset that embarrasses you

**9/9**
All numbers, scripts + 1-click Colab T4 notebooks:
🔗 github.com/Cyrax321/model-evaluation
Models: huggingface.co/Cyrax321
Code: github.com/Cyrax321/{calibron,mieu,riea}
Reproduce it yourself — that's the whole point. ⭐ if useful!

---

## X — Single posts (for alt days / quote-tweets)

**Option A (Calibron flex)**
3574.14 ± 14.35 published.
3574.14 ± 14.35 reproduced on a free Colab T4, months later, different machine.
Exact match to 2 decimal places.

That's the standard. Reproduce me: github.com/Cyrax321/model-evaluation

**Option B (failure post — performs best)**
My RIEA ONNX export scored nDCG@10 = 0.038 on BEIR.
Model card claims 0.555.

Turns out the export is missing its pooling head. The "failure" was my eval path, not the model.

Publishing broken-looking numbers > hiding them. Full thread 👇

**Option C (short)**
Benchmarked my own models like a stranger would:
• Calibron: reproduces exactly ✅
• MIEU-Nano: SciFact nDCG@10 0.683 ✅
• MIEU-Mini: 5/5 valid JSON ✅
• RIEA ONNX: 0.038 ❌ (export issue, fix documented)

All reproducible: github.com/Cyrax321/model-evaluation

---

## LinkedIn — Main post (copy-paste)

I benchmarked four of my open-source models the way I’d want anyone else to: frozen public benchmarks, full corpora, official metrics — on both my Apple M1 and a Colab T4.

**Calibron (offline RL, Hopper-v5) — exact reproduction**
• d1-small (2.27M params): 3574.14 ± 14.35 — identical to the published number, to two decimal places
• d1-nano (348K params): 3462.80 ± 289.91 vs published 3462.99 ± 289.96

My first local rollout scored ~920. The bug was in my harness (missing previous-action history), not the model. Fixing it to use the authors’ own rollout protocol gave an exact match — a useful reminder that most “model failures” are evaluation bugs.

**MIEU-M1-Nano (agent-memory bi-encoder, BEIR)**
• SciFact (300 queries / 5,183 docs): nDCG@10 0.683 · Recall@10 0.794 · Recall@1 0.554
• NFCorpus: nDCG@10 0.285 — weaker here, reported as-is
• Conflict head: 1/3 on a small ordering probe (no labelled set ships with the model — flagged honestly)

**MIEU-M1-Mini (0.6B bi-temporal consolidator)**
• Structured JSON validity: 5/5 on T4
• Correctly consolidates “moved from Austin to Seattle” and supersedes the old fact
• Practical notes documented: needs ≥512-token budget; wraps output in a list

**RIEA-r1-small (multilingual retrieval embeddings)**
• Bare ONNX FP32 export: SciFact nDCG@10 0.038, NFCorpus 0.029
• Important caveat: that export lacks the MS-SWP pooling/projection stages, so this measures the export, not the model. The supported path is the Python `RIAEmbedder` API — re-benchmarking that way is next.

Three takeaways I’m taking into every future release:
1. Reproduce with the authors’ own evaluation code before trusting your own harness.
2. Check pooling/heads/exports before blaming quantization or weights.
3. Publish the embarrassing subset. Credibility compounds.

Everything is reproducible — one-click Colab (T4) notebooks, scripts, and raw JSON results:

🔗 Code & benchmarks: https://github.com/Cyrax321/model-evaluation
🤗 Models: https://huggingface.co/Cyrax321
💻 Calibron: https://github.com/Cyrax321/calibron
💻 MIEU: https://github.com/Cyrax321/mieu
💻 RIEA: https://github.com/Cyrax321/riea

Would love feedback — especially a proper Python-API RIEA run from someone else’s machine.

#MachineLearning #AIResearch #OpenSource #Benchmarking #LLM #PyTorch #Reproducibility

---

## LinkedIn — Short version (if long feels too much)

Benchmarked my own open models on public benchmarks (M1 + Colab T4):

✅ Calibron: reproduces published Hopper returns exactly (3574.14 ± 14.35)
✅ MIEU-Nano: BEIR SciFact nDCG@10 0.683
✅ MIEU-Mini: 5/5 valid structured JSON, correct temporal superseding
⚠️ RIEA bare ONNX export: 0.038 — export lacks pooling head; Python API is the supported path (documented, not hidden)

Full reproducible results + 1-click T4 notebooks:
https://github.com/Cyrax321/model-evaluation

#OpenSource #AI #Benchmarking

---

## 7-Day Posting Calendar (copy-paste each day)

| Day | X | LinkedIn |
|---|---|---|
| 1 (today) | Thread 1/9 → 9/9 | Main post (long version) + attach REPORT.md screenshot/table |
| 2 | Option A (Calibron flex) | — |
| 3 | Option B (RIEA failure) | Short version |
| 4 | 4/9 standalone: MIEU-Nano SciFact 0.683 | — |
| 5 | 6/9 standalone: Mini 5/5 JSON | — |
| 6 | Option C (short summary) | Repost Day-1 post with “7 days later: still reproducible” angle |
| 7 | “What’s next” post: RIEA Python-API rerun + Calibron open-loop | “What’s next” post |

**Hashtags:** #MachineLearning #AIResearch #OpenSource #Benchmarking #LLM #PyTorch #Reproducibility #BuildInPublic
**Pin:** Day 1 thread (X) / Day 1 main post (LinkedIn featured section)

---

## Image / Screenshot suggestions (attach to posts)

1. REPORT.md table screenshot (Day 1 LinkedIn + X 1/9)
2. Calibron numbers side-by-side: Published vs T4 (identical) — your strongest visual
3. Bar chart: Nano SciFact 0.683 vs RIEA ONNX 0.038 (caption: “different export paths — see thread”)
4. Colab screenshot: `Tesla T4 | cuda: True` + green checks (proof it’s T4)

Never post the RIEA 0.038 without the pooling-head caveat in the same breath.
