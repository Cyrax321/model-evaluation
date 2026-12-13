"""ONNX embedding eval for riea-r1-small and MIEU-M1-Nano.

No custom library code exists in either HF repo (riea) / needed heads are
simple linear probes (MIEU-Nano), so we drive the ONNX exports directly:
tokenize with the shipped tokenizer.json, run encoder, inspect outputs
(shape, finiteness, norms), check cosine separation on a tiny relevance
set, pool if needed, and time it.
"""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

TEXTS = [
    "How does adaptive token compression work?",
    "Mid-layer compression retains high-salience entities after layer 6.",
    "The cat sat on the warm windowsill all afternoon.",
    "Photosynthesis converts sunlight into chemical energy in plants.",
    "quantum computing qubits superposition entanglement explained simply",
]
# (query_idx, relevant_doc_idx)
PAIRS = [(0, 1), (4, 3)]


def probe_onnx(path):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionPolicy"] if False else ["CPUExecutionProvider"])
    inputs = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    outputs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    return sess, inputs, outputs


def encode_with(sess, tok, texts, max_len=128):
    enc = tok.encode_batch(texts)
    ids = np.array([e.ids[:max_len] for e in enc], dtype=np.int64)
    # pad to longest
    L = max(len(x) for x in ids)
    pad_id = tok.token_to_id("[PAD]") or tok.token_to_id("<pad>") or 0
    input_ids = np.full((len(texts), L), pad_id, dtype=np.int64)
    attn = np.zeros((len(texts), L), dtype=np.int64)
    for r, e in enumerate(enc):
        n = min(len(e.ids), max_len)
        input_ids[r, :n] = e.ids[:n]
        attn[r, :n] = 1
    feed = {}
    names = {i.name for i in sess.get_inputs()}
    if "input_ids" in names:
        feed["input_ids"] = input_ids
    if "attention_mask" in names:
        feed["attention_mask"] = attn
    if "token_type_ids" in names:
        feed["token_type_ids"] = np.zeros_like(input_ids)
    t0 = time.perf_counter()
    outs = sess.run(None, feed)
    dt = (time.perf_counter() - t0) * 1000 / len(texts)
    return outs, dt


def pool(outs, attn_first=True):
    """Pick the most embedding-like output and mean-pool if 3D."""
    for o in outs:
        if isinstance(o, np.ndarray) and o.ndim == 2 and o.shape[0] == len(TEXTS):
            return o.astype(np.float32)
    for o in outs:
        if isinstance(o, np.ndarray) and o.ndim == 3:
            return o.mean(axis=1).astype(np.float32)
    return None


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def eval_model(name, onnx_rel, tokenizer_rel):
    base = ROOT / "models" / name
    result = {"model": name, "onnx": onnx_rel}
    p = base / onnx_rel
    if not p.exists():
        result["error"] = f"missing {p}"
        return result
    sess, ins, outs_meta = probe_onnx(p)
    result["inputs"] = [{"name": n, "shape": s, "type": t} for n, s, t in ins]
    result["outputs_meta"] = [{"name": n, "shape": s, "type": t} for n, s, t in outs_meta]
    tok_path = base / tokenizer_rel
    tok = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None
    if tok is None:
        result["error"] = "no tokenizer.json"
        return result
    tok.enable_padding()
    outs, ms_per_text = encode_with(sess, tok, TEXTS)
    result["raw_output_shapes"] = [list(o.shape) if isinstance(o, np.ndarray) else type(o).__name__ for o in outs]
    result["finite"] = bool(all(np.isfinite(o).all() for o in outs if isinstance(o, np.ndarray)))
    result["ms_per_text"] = round(ms_per_text, 2)
    emb = pool(outs)
    if emb is None:
        result["error"] = "no poolable 2D/3D output"
        return result
    result["embedding_dim"] = int(emb.shape[1])
    result["norms"] = [round(float(np.linalg.norm(v)), 4) for v in emb]
    sims = {}
    for q, d in PAIRS:
        sims[f"q{q}-doc{d}"] = round(cosine(emb[q], emb[d]), 4)
    # negative control: query vs unrelated text
    sims["q0-cat"] = round(cosine(emb[0], emb[2]), 4)
    sims["q4-cat"] = round(cosine(emb[4], emb[2]), 4)
    result["cosines"] = sims
    result["relevant_beats_unrelated"] = bool(
        sims.get("q0-doc1", -9) > sims.get("q0-cat", 9)
    )
    # truncation behaviour at Matryoshka dims if dim >= 384
    if emb.shape[1] >= 384:
        for dim in (384, 256, 128):
            if dim <= emb.shape[1]:
                sub = emb[:, :dim]
                sims[f"q0-doc1@{dim}"] = round(cosine(sub[0], sub[1]), 4)
        result["cosines"] = sims
    return result


def main():
    results = {}
    results["riea-r1-small"] = eval_model(
        "riea-r1-small", "onnx/riea-r1-small-fp32.onnx", "tokenizer.json")
    results["MIEU-M1-Nano"] = eval_model(
        "MIEU-M1-Nano", "onnx-int8/mieu_m1_nano_encode_fp32.onnx", "tokenizer.json")

    # MIEU-Nano extra heads: probe shapes only (tiny gate + conflict head)
    nano = ROOT / "models" / "MIEU-M1-Nano"
    extras = {}
    for rel in ["onnx-int8/mieu_m1_nano_conflict_fp32.onnx",
                "onnx-int8/mieu_m1_nano_state_gate.onnx"]:
        p = nano / rel
        if p.exists():
            _, ins, outs = probe_onnx(p)
            extras[rel] = {"inputs": [i[0] for i in ins], "outputs": [o[0] for o in outs]}
    results["MIEU-M1-Nano-extra-heads"] = extras

    out = OUT / "embeddings.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
