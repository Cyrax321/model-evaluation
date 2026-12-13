"""Deep retrieval eval for riea-r1-small on real BEIR subsets.

Company-standard approach (sentence-transformers / BEIR / MTEB style):
  * frozen public benchmark (NanoBEIR-en subsets + SciFact + NFCorpus)
  * full-corpus retrieval, no toy pairs
  * official metrics: recall@1/5/10, ndcg@10, mrr@10, map@10, precision@10
  * ONNX FP32 export (unquantized), batched, latency + peak-RSS recorded
  * optional BM25 baseline (rank_bm25) on the same subsets for context

Subsets are downloaded on first use into data/ (git-ignored). NanoBEIR
subsets are capped at <=5k docs by design, which fits this disk/RAM.

Usage:
  .venv/bin/python scripts/deep/eval_riea.py [--subsets scifact,nfcorpus] [--limit-queries N]
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

import sys
sys.path.insert(0, str(Path(__file__).parent))
from metrics import latency_stats, retrieval_metrics  # noqa: E402
from _env import ROOT as _ROOT, default_batch, ensure_local_file, ort_providers, ort_session  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results" / "deep"
RESULTS.mkdir(parents=True, exist_ok=True)

# NanoBEIR-en is built from these 13 BEIR subsets (docs capped ~5k).
NANOBEIR = ["HotpotQA", "FiQA2018", "ArguAna", "DBPedia", "Quora",
            "SCIDOCS", "FEVER", "ClimateFEVER", "SciFact", "NFCorpus",
            "Touche2020", "CQADupStack", "Touché2020v2"]


def load_beir_hf(name):
    """Load a BEIR subset from Hugging Face in BEIR layout."""
    from datasets import load_dataset
    ds = name.lower()
    if name == "SciFact":
        src = "BeIR/scifact"
        corpus = load_dataset(src, "corpus", split="corpus")
        queries = load_dataset(src, "queries", split="queries")
        qrels_ds = load_dataset("BeIR/scifact-qrels", split="test")
    elif name == "NFCorpus":
        src = "BeIR/nfcorpus"
        corpus = load_dataset(src, "corpus", split="corpus")
        queries = load_dataset(src, "queries", split="queries")
        qrels_ds = load_dataset("BeIR/nfcorpus-qrels", split="test")
    else:
        # NanoBEIR-en subset via sentence-transformers mirror if present.
        try:
            corpus = load_dataset("sentence-transformers/NanoBEIR-en",
                                  name, split="corpus")
            queries = load_dataset("sentence-transformers/NanoBEIR-en",
                                   name, split="queries")
            qrels_ds = load_dataset("sentence-transformers/NanoBEIR-en",
                                    name, split="qrels")
        except Exception:
            corpus = load_dataset(f"BeIR/{name.lower()}", "corpus", split="corpus")
            queries = load_dataset(f"BeIR/{name.lower()}", "queries", split="queries")
            qrels_ds = load_dataset(f"BeIR/{name.lower()}-qrels", split="test")
    corpus_map = {r["_id"]: (r.get("title", "") + " " + r.get("text", "")).strip()
                  for r in corpus}
    query_map = {r["_id"]: r.get("text", "") for r in queries}
    qrels = {}
    for r in qrels_ds:
        # qrels rows vary by source; normalize defensively.
        qid = str(r.get("query-id") or r.get("query_id") or r.get("_id") or "")
        did = str(r.get("corpus-id") or r.get("corpus_id") or r.get("doc_id") or "")
        score = r.get("score", r.get("label", 1))
        if qid and did:
            qrels.setdefault(qid, {})[did] = int(score) if score is not None else 1
    keep = [q for q in query_map if q in qrels and any(v > 0 for v in qrels[q].values())]
    return corpus_map, query_map, {q: qrels[q] for q in keep}


class OnnxEmbedder:
    def __init__(self, model_path, tok_path, batch=None):
        # Colab/T4: CUDAExecutionProvider + batch 256. Local M1: CPU + 32.
        self.sess = ort_session(model_path)
        self.tok = Tokenizer.from_file(str(tok_path))
        self.tok.enable_padding()
        self.batch = batch or default_batch()
        self.pad_id = self.tok.token_to_id("[PAD]") or self.tok.token_to_id("<pad>") or 0
        self.names = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts, max_len=512):
        embs, lat = [], []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i:i + self.batch]
            enc = self.tok.encode_batch(chunk)
            L = max(min(len(e.ids), max_len) for e in enc)
            ids = np.full((len(chunk), L), self.pad_id, dtype=np.int64)
            attn = np.zeros((len(chunk), L), dtype=np.int64)
            for r, e in enumerate(enc):
                n = min(len(e.ids), max_len)
                ids[r, :n] = e.ids[:n]
                attn[r, :n] = 1
            feed = {}
            if "input_ids" in self.names:
                feed["input_ids"] = ids
            if "attention_mask" in self.names:
                feed["attention_mask"] = attn
            if "token_type_ids" in self.names:
                feed["token_type_ids"] = np.zeros_like(ids)
            t0 = time.perf_counter()
            outs = self.sess.run(None, feed)
            lat.append((time.perf_counter() - t0) * 1000 / len(chunk))
            emb = None
            for o in outs:
                if isinstance(o, np.ndarray) and o.ndim == 2:
                    emb = o.astype(np.float32)
                    break
            if emb is None:
                for o in outs:
                    if isinstance(o, np.ndarray) and o.ndim == 3:
                        emb = o.mean(axis=1).astype(np.float32)
                        break
            if emb is None:
                raise RuntimeError("no embedding-like output")
            embs.append(emb)
        E = np.vstack(embs)
        n = np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
        return (E / n).astype(np.float32), lat


def run_subset(embedder, name, limit_queries=None, topk=100):
    corpus, queries, qrels = load_beir_hf(name)
    doc_ids = list(corpus.keys())
    texts = [corpus[d] for d in doc_ids]
    t0 = time.time()
    dim_embs, clat = embedder.encode(texts)
    doc_time = time.time() - t0
    qids = [q for q in qrels if q in queries]
    if limit_queries:
        qids = qids[:limit_queries]
    qtexts = [queries[q] for q in qids]
    t0 = time.time()
    q_embs, qlat = embedder.encode(qtexts)
    q_time = time.time() - t0
    # exact cosine search (corpus is NanoBEIR-capped / SciFact-scale)
    sims = q_embs @ dim_embs.T
    rankings = {}
    for qi, qid in enumerate(qids):
        idx = np.argpartition(-sims[qi], topk)[:topk]
        idx = idx[np.argsort(-sims[qi][idx])]
        rankings[qid] = [doc_ids[j] for j in idx]
    m = retrieval_metrics(rankings, {q: qrels[q] for q in qids})
    m.update({
        "subset": name, "n_corpus": len(doc_ids), "n_queries_total": len(qids),
        "emb_dim": int(dim_embs.shape[1]),
        "doc_encode_s": round(doc_time, 2), "query_encode_s": round(q_time, 2),
        "doc_latency": latency_stats(clat), "query_latency": latency_stats(qlat),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    })
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", default="SciFact,NFCorpus")
    ap.add_argument("--limit-queries", type=int, default=None)
    args = ap.parse_args()
    model_dir = ROOT / "models" / "riea-r1-small"
    model = model_dir / "onnx" / "riea-r1-small-fp32.onnx"
    tok = model_dir / "tokenizer.json"
    if not model.exists():
        print(f"downloading unquantized RIEA FP32 ONNX from HF ...", flush=True)
        ensure_local_file("Cyrax321/riea-r1-small",
                          "onnx/riea-r1-small-fp32.onnx", str(model_dir))
    if not tok.exists():
        ensure_local_file("Cyrax321/riea-r1-small", "tokenizer.json", str(model_dir))
        ensure_local_file("Cyrax321/riea-r1-small", "tokenizer_config.json", str(model_dir))
        ensure_local_file("Cyrax321/riea-r1-small", "ria_config.json", str(model_dir))
    if not model.exists():
        print(f"MISSING {model} — download failed")
        return
    emb = OnnxEmbedder(model, tok)
    _, dev_kind = __import__("_env").torch_device()
    results = {"model": "Cyrax321/riea-r1-small (ONNX FP32)", "device": dev_kind,
               "providers": ort_providers(), "subsets": {}}
    for s in args.subsets.split(","):
        s = s.strip()
        print(f"== {s} ==", flush=True)
        try:
            results["subsets"][s] = run_subset(emb, s, args.limit_queries)
            print(json.dumps(results["subsets"][s], indent=2)[:1200], flush=True)
        except Exception as e:
            results["subsets"][s] = {"error": f"{type(e).__name__}: {e}"}
            print("ERROR", results["subsets"][s], flush=True)
    out = RESULTS / "riea.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
