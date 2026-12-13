"""Deep eval for MIEU-M1-Nano: retrieval + its two real heads.

This is what a company would do for a memory-gatekeeper model:
  1. Retrieval: BEIR subsets (SciFact/NFCorpus), same metrics as RIEA,
     using the shipped FP32 ONNX encoder's `embedding` output (256-d).
     Also reports the `admission_logit` distribution (Stage 1a salience).
  2. Conflict head: pairwise sanity on constructed contradiction pairs
     (a turn vs. a matching memory and a contradicting memory) — checks
     ordering, not absolute calibration.
  3. State gate: tiny ONNX expects a 4-d state vector
     [salience, max_sim, max_conf, sim_gap]; we sweep it and verify the
     output is a sane monotone probability in [0,1].

No ground-truth labels ship with the model for (2)/(3), so we report
behavioural probes and say so plainly in the report.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from metrics import latency_stats, retrieval_metrics  # noqa: E402
from _env import default_batch, ensure_local_file, ort_providers, ort_session  # noqa: E402
from eval_riea import load_beir_hf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results" / "deep"
RESULTS.mkdir(parents=True, exist_ok=True)
NANO = ROOT / "models" / "MIEU-M1-Nano"


def encode_all(sess, tok, texts, max_len=512, batch=None):
    batch = batch or default_batch()
    pad_id = tok.token_to_id("[PAD]") or tok.token_to_id("<pad>") or 0
    names = {i.name for i in sess.get_inputs()}
    embs, logits, lat = [], [], []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        enc = tok.encode_batch(chunk)
        L = max(min(len(e.ids), max_len) for e in enc)
        ids = np.full((len(chunk), L), pad_id, dtype=np.int64)
        attn = np.zeros((len(chunk), L), dtype=np.int64)
        for r, e in enumerate(enc):
            n = min(len(e.ids), max_len)
            ids[r, :n] = e.ids[:n]
            attn[r, :n] = 1
        feed = {"input_ids": ids}
        if "attention_mask" in names:
            feed["attention_mask"] = attn
        t0 = time.perf_counter()
        outs = sess.run(None, feed)
        lat.append((time.perf_counter() - t0) * 1000 / len(chunk))
        for o in outs:
            if isinstance(o, np.ndarray) and o.ndim == 2:
                embs.append(o.astype(np.float32))
            elif isinstance(o, np.ndarray) and o.ndim == 1 and o.shape[0] == len(chunk):
                logits.append(o.astype(np.float32))
    E = np.vstack(embs) if embs else np.zeros((len(texts), 0))
    lg = np.concatenate(logits) if logits else np.array([])
    if E.size:
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    return E.astype(np.float32), lg, lat


def retrieval(name, limit_queries=None):
    tok = Tokenizer.from_file(str(NANO / "tokenizer.json"))
    tok.enable_padding()
    sess = ort_session(NANO / "onnx-int8" / "mieu_m1_nano_encode_fp32.onnx")
    corpus, queries, qrels = load_beir_hf(name)
    doc_ids = list(corpus.keys())
    t0 = time.time()
    demb, dlog, dlat = encode_all(sess, tok, [corpus[d] for d in doc_ids])
    doc_s = time.time() - t0
    qids = [q for q in qrels if q in queries]
    if limit_queries:
        qids = qids[:limit_queries]
    qemb, qlog, qlat = encode_all(sess, tok, [queries[q] for q in qids])
    sims = qemb @ demb.T
    rankings = {}
    for qi, qid in enumerate(qids):
        idx = np.argpartition(-sims[qi], 100)[:100]
        idx = idx[np.argsort(-sims[qi][idx])]
        rankings[qid] = [doc_ids[j] for j in idx]
    m = retrieval_metrics(rankings, {q: qrels[q] for q in qids})
    m.update({
        "subset": name, "n_corpus": len(doc_ids), "emb_dim": int(demb.shape[1]),
        "doc_encode_s": round(doc_s, 2),
        "doc_latency": latency_stats(dlat), "query_latency": latency_stats(qlat),
        "admission_logit_query_mean": round(float(qlog.mean()), 3) if qlog.size else None,
        "admission_logit_query_std": round(float(qlog.std()), 3) if qlog.size else None,
    })
    return m


# (turn, matching_memory, contradicting_memory, unrelated_memory)
CONFLICT_CASES = [
    ("I moved from Austin to Seattle last week.",
     "The user lives in Seattle.",
     "The user lives in Austin and has never moved.",
     "The user likes spicy food."),
    ("My favorite color is blue now.",
     "Blue is the user's favorite color.",
     "Red is the user's favorite color.",
     "The user has a dog named Rex."),
    ("I quit smoking in January.",
     "The user stopped smoking in January.",
     "The user still smokes every day.",
     "The user works as a teacher."),
]


def conflict_probe():
    tok = Tokenizer.from_file(str(NANO / "tokenizer.json"))
    tok.enable_padding()
    p = NANO / "onnx-int8" / "mieu_m1_nano_conflict_fp32.onnx"
    if not p.exists():
        return {"status": "conflict ONNX missing"}
    sess = ort_session(p)
    names = {i.name for i in sess.get_inputs()}
    pad_id = tok.token_to_id("[PAD]") or 0

    def score(a, b):
        # pairwise: concatenate as one sequence "a [SEP] b" if single-input,
        # else the export may take two sequences; inspect inputs first.
        pair = f"{a} {b}"
        enc = tok.encode(pair)
        ids = np.array([enc.ids], dtype=np.int64)
        attn = np.ones_like(ids)
        feed = {"input_ids": ids}
        if "attention_mask" in names:
            feed["attention_mask"] = attn
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(ids)
        # two-sequence exports: some take input_ids_a / input_ids_b
        if "input_ids_a" in names or "input_ids_b" in names:
            ea, eb = tok.encode(a), tok.encode(b)
            L = max(len(ea.ids), len(eb.ids))
            ia = np.full((1, L), pad_id, dtype=np.int64); ia[0, :len(ea.ids)] = ea.ids
            ib = np.full((1, L), pad_id, dtype=np.int64); ib[0, :len(eb.ids)] = eb.ids
            feed = {}
            if "input_ids_a" in names: feed["input_ids_a"] = ia
            if "input_ids_b" in names: feed["input_ids_b"] = ib
            ma = np.zeros((1, L), dtype=np.int64); ma[0, :len(ea.ids)] = 1
            mb = np.zeros((1, L), dtype=np.int64); mb[0, :len(eb.ids)] = 1
            if "attention_mask_a" in names: feed["attention_mask_a"] = ma
            if "attention_mask_b" in names: feed["attention_mask_b"] = mb
            if "attention_mask" in names: feed["attention_mask"] = ma
        outs = sess.run(None, feed)
        for o in outs:
            if isinstance(o, np.ndarray) and o.size >= 1:
                return float(o.reshape(-1)[0])
        return None

    cases = []
    for turn, match, contra, unrel in CONFLICT_CASES:
        sm, sc, su = score(turn, match), score(turn, contra), score(turn, unrel)
        cases.append({"turn": turn, "match": sm, "contradiction": sc, "unrelated": su,
                      "contradiction_highest": bool(
                          sc is not None and sm is not None and su is not None and sc > sm and sc > su)})
    return {"status": "ok (ordering probe, no ground-truth labels shipped)", "cases": cases,
            "contradiction_wins": sum(1 for c in cases if c["contradiction_highest"]),
            "n_cases": len(cases)}


def state_gate_probe():
    p = NANO / "onnx-int8" / "mieu_m1_nano_state_gate.onnx"
    if not p.exists():
        return {"status": "state_gate ONNX missing"}
    sess = ort_session(p)
    inp = sess.get_inputs()[0].name
    # sweep single features; z = [salience, max_sim, max_conf, sim_gap]
    base = np.array([[0.0, 0.5, 0.1, 0.2]], dtype=np.float32)
    outs = {}
    for j, nm in enumerate(["salience", "max_sim", "max_conflict", "sim_gap"]):
        vals = []
        for v in (-2.0, -1.0, 0.0, 1.0, 2.0):
            z = base.copy(); z[0, j] = v
            o = sess.run(None, {inp: z})[0]
            vals.append(round(float(np.asarray(o).reshape(-1)[0]), 4))
        outs[nm] = vals
    return {"sweep_by_feature [-2,-1,0,1,2]": outs,
            "note": "write probability should stay in [0,1] and respond monotonically to novelty signals"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", default="SciFact,NFCorpus")
    ap.add_argument("--limit-queries", type=int, default=None)
    ap.add_argument("--skip-retrieval", action="store_true")
    args = ap.parse_args()
    # Colab: auto-download unquantized FP32 exports if missing (local disk is tight).
    for _f in ["tokenizer.json", "tokenizer_config.json", "config.json",
               "onnx-int8/mieu_m1_nano_encode_fp32.onnx",
               "onnx-int8/mieu_m1_nano_conflict_fp32.onnx",
               "onnx-int8/mieu_m1_nano_state_gate.onnx"]:
        if not (NANO / _f).exists():
            print(f"downloading {_f} ...", flush=True)
            ensure_local_file("Cyrax321/MIEU-M1-Nano", _f, str(NANO))
    from _env import torch_device as _td
    res = {"model": "Cyrax321/MIEU-M1-Nano (ONNX FP32)",
           "device": _td()[1], "providers": ort_providers(), "retrieval": {}}
    if not args.skip_retrieval:
        for s in args.subsets.split(","):
            s = s.strip()
            print(f"== retrieval {s} ==", flush=True)
            try:
                res["retrieval"][s] = retrieval(s, args.limit_queries)
                print(json.dumps(res["retrieval"][s], indent=2)[:1000], flush=True)
            except Exception as e:
                res["retrieval"][s] = {"error": f"{type(e).__name__}: {e}"}
    print("== conflict probe ==", flush=True)
    res["conflict_probe"] = conflict_probe()
    print(json.dumps(res["conflict_probe"], indent=2)[:1500])
    print("== state-gate probe ==", flush=True)
    res["state_gate_probe"] = state_gate_probe()
    print(json.dumps(res["state_gate_probe"], indent=2)[:1200])
    out = RESULTS / "mieu_nano.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
