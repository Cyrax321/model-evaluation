# Content Strategy (Permanent) + Post 01 — Calibron

> Rule from owner: **No intro posts. One model at a time. Image first, then copy. Every post must give value + one specific CTA.**
> Workflow: Material (image + copy) → owner approves → post → next model. Never make all posts at once.

---

## THE STRATEGY — follow this for every post, forever

### 1. No intro posts
"Nobody follows an introduction. They follow value." First line = result or lesson, never "Hi, I'm..."

### 2. One model = one post = one lesson
Each post answers exactly 3 questions:
- **What did I make?** (capability in 1 line — what it *does*, not architecture jargon)
- **What did I learn?** (one specific, reusable lesson — a bug, a trap, a measurement)
- **Why should YOU care?** (something the reader can do differently today)

### 3. Copy formula (in this order)
1. **Hook** — the proof number or the failure, in the first 2 lines. No preamble.
2. **What I made** — 2 lines max. Capability first, parameters second.
3. **What I learned** — the italic lesson. Specific (e.g. "missing action history", not "debugging is important").
4. **Proof** — 3 numbers max, with protocol (benchmark, episodes, hardware). Honest caveats included.
5. **Specific CTA** — ONE action only: run this command / clone this repo / try this prompt / reply with your number. Never "check out my work".
6. **Follow-along closer** — tease the *next specific post* + who it's for:
   *"Next: [model] — [one-line curiosity]. Follow along if you're building [audience]."*

### 4. Image first (the poster)
- 1080×1080, same template every time (recognisable series)
- Kicker `POST N · TOPIC` → Model name → Capability subtitle → 3 proof rows → **"I learned..." italic** → trap footnote → CTA pill → handle
- Must be readable at feed size: max 3 numbers, nothing else competes
- Generate with: `.venv/bin/python posts/make_posters.py <key>`
- Approve the image visually BEFORE writing/pushing the post

### 5. Links go in comments (LinkedIn) / reply (X)
Post body stays clean. First comment = repo + model + reproduce command. This also protects reach.

### 6. Value test (fail = don't post)
After reading, can the reader *do* something new? (fix a harness, run a benchmark, avoid a trap, copy a prompt)
If not → rewrite. Inspiration without utility is waste.

### 7. Cadence
Material → approve → post → next material. One at a time, always.

---

## POST 01 — CALIBRON (ready to post)

**Image:** `posts/images/calibron.png` (attach to both LinkedIn + X)
**Links go in first comment/reply (text below).**

### LinkedIn (copy-paste)

3574.14 — reproduced exactly.

Not approximately. The identical published Hopper return for my Calibron-d1-small, rerun months later on a free Colab T4.

**What I made:** Calibron-d1, a 2.3M-parameter decision model for offline RL. It fuses state + return + previous action into one token per step instead of three — same job, a third of the sequence.

**What I learned:** my first run scored ~920, not 3574.
The model was fine. My harness fed it zero previous-actions — history it never saw in training. Thread the real action history + clip to env bounds (the authors' `evaluate_rollout` protocol) and the number snapped to exact.

If your RL eval is 4× off, audit the harness before retraining the model.

Proof (10 closed-loop episodes, target return 3600):
• d1-small (2.27M): **3574.14 ± 14.35** — published 3574.14 ± 14.35
• d1-nano (348K): **3462.80 ± 289.91** — published 3462.99 ± 289.96

**Do this (2 min):** clone the repo below, run the rollout snippet in the first comment, reply with your mean return. Compare it to 3574.14.

Next: MIEU-M1-Nano — a 149M model that decides what an AI agent should remember. Its retrieval number surprised me in both directions. Follow along if you're building agents.

#OfflineRL #ReinforcementLearning #Reproducibility

### LinkedIn first comment (paste immediately after posting)

Reproduce it yourself:
Code: https://github.com/Cyrax321/calibron
Benchmark (1-click T4): https://github.com/Cyrax321/model-evaluation
Models: https://huggingface.co/Cyrax321/calibron-d1-small

Snippet:
```python
from huggingface_hub import snapshot_download
from calibron.inference import DecisionPredictor
from calibron.evaluation import evaluate_rollout

p = DecisionPredictor.from_pretrained(snapshot_download("Cyrax321/calibron-d1-small"))
print(evaluate_rollout(p.model, env_id="Hopper-v5", state_dim=11, action_dim=3,
      context_len=20, is_discrete=False, device=p.device, scaler=p.scaler,
      n_episodes=10, target_return=3600.0, return_scale=1000.0, seed=42))
```
Expect ≈ 3574.14 ± 14.35. Got a different number? Paste it — harness diffs are the interesting part.

### X (copy-paste, thread of 3)

**1/3** 3574.14 ± 14.35 — published.
3574.14 ± 14.35 — reproduced exactly on a free Colab T4.

Calibron-d1-small (2.27M params), Hopper offline RL. 🧵

**2/3** My first run scored ~920.

Bug wasn't the model — my harness fed zero previous-actions. Thread real history + clip actions (authors' protocol) → exact match.

Audit your eval before blaming your model.

**3/3** Reproduce it in 2 min — commands in reply 👇
Next: MIEU-M1-Nano, the 149M memory gatekeeper. Follow along if you build agents.

### X reply (paste immediately after posting thread)

```bash
git clone https://github.com/Cyrax321/calibron && cd calibron
pip install -e ".[mujoco]"
```
```python
from huggingface_hub import snapshot_download
from calibron.inference import DecisionPredictor
from calibron.evaluation import evaluate_rollout
p = DecisionPredictor.from_pretrained(snapshot_download("Cyrax321/calibron-d1-small"))
print(evaluate_rollout(p.model, "Hopper-v5", 11, 3, 20, False, p.device, scaler=p.scaler))
```
Full benchmarks: github.com/Cyrax321/model-evaluation

---

## Next material (only after Post 01 is approved/posted)
Post 02 — MIEU-M1-Nano poster (`posts/make_posters.py mieu-nano` already defined) + copy in same formula. Value: BEIR numbers + honest weak subset. CTA: run SciFact eval from repo. Tease: Mini.
