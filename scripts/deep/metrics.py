"""Shared deep-eval helpers: BEIR-style metrics, reproduced exactly.

Used by both embedding models. Metrics match BEIR / pytrec_eval
conventions as reported on model cards (RIEA's own table uses
recall@1/5/10, ndcg@10, mrr@10, map@10, precision@10).
"""
import math
from collections import defaultdict


def retrieval_metrics(rankings, qrels, ks=(1, 5, 10)):
    """rankings: qid -> [docid,...] best-first. qrels: qid -> {docid: grade}.

    Returns per-k recall/precision, plus ndcg@10, mrr@10, map@10 averaged
    over queries that have at least one relevant doc (grade > 0).
    """
    out = {}
    n_q = 0
    agg = defaultdict(float)
    for qid, rels in qrels.items():
        ranked = rankings.get(qid, [])
        n_rel = sum(1 for g in rels.values() if g > 0)
        if n_rel == 0:
            continue
        n_q += 1
        hits = 0
        dcg = 0.0
        idcg = 0.0
        ideal = sorted((g for g in rels.values() if g > 0), reverse=True)
        for i, g in enumerate(ideal[:10]):
            idcg += g / math.log2(i + 2)
        ap_sum = 0.0
        for rank, doc in enumerate(ranked, start=1):
            g = rels.get(doc, 0)
            hits += 1 if g > 0 else 0
            if rank <= 10:
                dcg += g / math.log2(rank + 1) if g else 0.0
                if g > 0:
                    ap_sum += hits / rank
            if rank in ks:
                agg[f"recall@{rank}"] += hits / n_rel
                agg[f"precision@{rank}"] += hits / rank
            if rank == 10 and g == 0 and hits == 0:
                pass
            if g > 0 and rank <= 10 and agg.get(f"_mrr_{qid}") is None:
                agg["mrr@10"] += 1.0 / rank
                agg[f"_mrr_{qid}"] = 1
        agg["ndcg@10"] += dcg / idcg if idcg > 0 else 0.0
        retrieved_relevant = sum(1 for d in ranked[:10] if rels.get(d, 0) > 0)
        agg["map@10"] += (ap_sum / max(1, retrieved_relevant)) if retrieved_relevant else 0.0
    if n_q == 0:
        return {"n_queries": 0}
    res = {k: round(v / n_q, 4) for k, v in agg.items() if not k.startswith("_")}
    for k in ks:
        res.setdefault(f"recall@{k}", 0.0)
        res.setdefault(f"precision@{k}", 0.0)
    res.setdefault("mrr@10", 0.0)
    res.setdefault("ndcg@10", 0.0)
    res.setdefault("map@10", 0.0)
    res["n_queries"] = n_q
    return res


def latency_stats(samples_ms):
    if not samples_ms:
        return {}
    s = sorted(samples_ms)
    def pct(p):
        return round(s[min(len(s) - 1, int(p * len(s)))], 2)
    return {"mean_ms": round(sum(s) / len(s), 2), "p50_ms": pct(0.5),
            "p95_ms": pct(0.95), "n": len(s)}
