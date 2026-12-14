"""Build REPORT.md from results/deep/*.json — the company-style writeup.

One section per model: what was tested, on what frozen data, with which
metrics, vs. which published reference, plus hardware/latency. Run after
any deep eval; safe to re-run (reads whatever JSON exists).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DEEP = ROOT / "results" / "deep"


def load(name):
    p = DEEP / name
    return json.loads(p.read_text()) if p.exists() else None


def metric_table(m):
    if not m or "error" in m:
        return f"  - error: {m.get('error') if m else 'not run'}"
    keys = ["recall@1", "recall@5", "recall@10", "ndcg@10", "mrr@10",
            "map@10", "precision@10", "n_queries", "n_corpus", "emb_dim"]
    lines = ["  | metric | value |", "  |---|---|"]
    for k in keys:
        if k in m:
            lines.append(f"  | {k} | {m[k]} |")
    return "\n".join(lines)


def main():
    L = ["# Deep evaluation report — Cyrax321 models (unquantized)",
         "",
         "Protocol: frozen public benchmarks, full-corpus retrieval / closed-loop",
         "rollouts, official metrics, baselines from the model cards.",
         "Latest runs: Colab Tesla T4 (CUDA) — see `device` field in each JSON.",
         "Earlier local baselines: Apple M1 · 8 GB · CPU. Quantized exports excluded;",
         "Twinkie and all QwerySmith/tui-voice models excluded per request.",
         ""]

    riea = load("riea.json")
    if riea:
        L += ["## riea-r1-small (multilingual retrieval embeddings)", ""]
        L.append("Benchmarks: BEIR SciFact / NFCorpus (NanoBEIR-en subsets), full corpus.")
        for sub, m in riea.get("subsets", {}).items():
            L += [f"", f"### {sub}", metric_table(m), ""]
            if m.get("peak_rss_mb"):
                L.append(f"  peak RSS {m['peak_rss_mb']} MB · "
                         f"doc encode {m.get('doc_latency', {})} · "
                         f"query encode {m.get('query_latency', {})}")
        L += ["", "Published card reference (NanoBEIR-en avg, fp32 384d): "
              "recall@1 0.3566 · recall@10 0.6862 · ndcg@10 0.5552 (see README).",
              "Note: subset numbers here are per-subset, not the 13-subset mean.", ""]

    nano = load("mieu_nano.json")
    if nano:
        L += ["## MIEU-M1-Nano (memory gatekeeper / bi-encoder / conflict reranker)", ""]
        for sub, m in nano.get("retrieval", {}).items():
            L += [f"### Retrieval — {sub}", metric_table(m), ""]
        cp = nano.get("conflict_probe") or {}
        L.append(f"Conflict probe: contradiction scored highest in "
                 f"{cp.get('contradiction_wins')}/{cp.get('n_cases')} constructed cases "
                 f"(ordering probe; no labelled conflict set ships with the model).")
        L.append("")

    cal = load("calibron.json")
    if cal:
        L += ["## Calibron (offline RL, Hopper)", ""]
        if "error" in cal:
            L += [f"Not run: {cal['error']}", f"Fix: {cal.get('fix','')}", ""]
        else:
            L.append(f"Protocol: {cal.get('protocol')} · windows: {cal.get('windows_evaluated')}")
            for name, rec in (cal.get("models") or {}).items():
                L += [f"", f"### {name}"]
                for k in ("open_loop_clean", "open_loop_noisy_sigma0.1",
                          "closed_loop", "closed_loop_authors_protocol"):
                    if k in rec:
                        L.append(f"- {k}: `{json.dumps(rec[k])}`")
                pub = rec.get("published_reference") or {}
                if pub:
                    L.append(f"- published (CUDA): return {pub.get('rollout_mean_return')} "
                             f"± {pub.get('rollout_std_return')} · NLL {pub.get('nll')} · "
                             f"MSE {pub.get('mse')} · noisy MSE {pub.get('noisy_mse')}")
            L.append("")

    mini = load("mieu_mini.json")
    if mini:
        L += ["## MIEU-M1-Mini (bi-temporal JSON consolidator, Qwen3-0.6B)", ""]
        if "error" in mini:
            L += [f"{mini['error']} — {mini.get('fix','')}", ""]
        else:
            L.append(f"Summary: `{json.dumps(mini.get('summary'))}`")
            for c in mini.get("cases", []):
                L.append(f"- {c['case']}: {len(c['samples'])} sample(s); "
                         f"first output head: `{str(c['samples'][0].get('output_head',''))[:160]}`")
            L.append("")

    L += ["## How to re-run", "",
          "```bash",
          ".venv/bin/python scripts/deep/eval_riea.py --subsets SciFact,NFCorpus",
          ".venv/bin/python scripts/deep/eval_mieu_nano.py --subsets SciFact,NFCorpus",
          ".venv/bin/python scripts/deep/eval_calibron.py   # needs calibron pkg + mujoco/minari",
          ".venv/bin/python scripts/deep/eval_mieu_mini.py  # needs FP16 safetensors download",
          ".venv/bin/python scripts/deep/report.py",
          "```", ""]
    out = DEEP / "REPORT.md"
    out.write_text("\n".join(L))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
