"""Deep eval for MIEU-M1-Mini (Qwen3-0.6B bi-temporal JSON consolidator).

A company would NOT grade a 0.6B chat model on MMLU-style trivia here —
this model's job (per its card) is structured consolidation: turn +
retrieved memories -> E-R-V-T JSON atoms. So we test that job:

  1. Structured-output validity: given a fixed consolidation prompt with
     a schema, does it emit parseable JSON with the required fields?
  2. Schema adherence over N samples: field presence, types, enum values.
  3. Memory-consistency probes: does the output respect a contradicting
     prior memory (mark superseded / temporal validity) vs. ignore it?
  4. General chat sanity + arithmetic (control), latency / tok-s.

Run with transformers on CPU (FP16 weights, MPS off — 0.6B is fast on CPU
and avoids MPS dtype surprises). Requires the FP16 safetensors download
(1.19 GB) — see download_unquantized.py; skipped cleanly if absent.
"""
import argparse
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results" / "deep"
RESULTS.mkdir(parents=True, exist_ok=True)
MODEL_DIR = ROOT / "models" / "MIEU-M1-Mini"

SCHEMA_PROMPT = """You are a memory consolidator. Given a new user turn and retrieved memories, output ONE JSON object (no prose) describing the memory atom to store, with keys: subject, predicate, object, valid_from, valid_to, status. status must be one of: active, superseded, contradicted. Use ISO dates; valid_to is null if still true.

Retrieved memories:
- {"subject": "user", "predicate": "lives_in", "object": "Austin", "valid_from": "2024-01-01", "valid_to": null, "status": "active"}

New turn (2026-01-15): "I moved from Austin to Seattle last week."

JSON:"""

CASES = [
    {"name": "schema_validity_x3", "prompt": SCHEMA_PROMPT, "repeat": 3},
    {"name": "general_chat", "prompt": "Explain quantum computing in simple terms in two sentences.", "repeat": 1},
    {"name": "arithmetic", "prompt": "What is 84 * 3 / 2? Answer with just the number.", "repeat": 1},
    {"name": "identity", "prompt": "Hi, what can you help me with?", "repeat": 1},
]

REQUIRED_KEYS = ["subject", "predicate", "object", "valid_from", "valid_to", "status"]
STATUS_ENUM = {"active", "superseded", "contradicted"}


def extract_json(text):
    # find first balanced {...} block
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except Exception:
                    return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--repeat-schema", type=int, default=3)
    args = ap.parse_args()
    weights = MODEL_DIR / "model.safetensors"
    if not weights.exists():
        msg = {"error": "MIEU-M1-Mini FP16 safetensors missing (1.19 GB)",
               "fix": ".venv/bin/python scripts/download_unquantized.py MIEU-M1-Mini"}
        print(json.dumps(msg, indent=2))
        (RESULTS / "mieu_mini.json").write_text(json.dumps(msg, indent=2))
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent))
    from _env import ensure_local_file, torch_device, torch_dtype  # noqa: E402

    # Auto-download unquantized FP16 weights if missing (Colab fresh VMs).
    if not weights.exists():
        print("downloading MIEU-Mini FP16 safetensors from HF ...", flush=True)
        for f in ["model.safetensors", "config.json", "generation_config.json",
                  "chat_template.jinja", "tokenizer.json", "tokenizer_config.json"]:
            ensure_local_file("Cyrax321/MIEU-M1-Mini", f, str(MODEL_DIR))
    if not weights.exists():
        msg = {"error": "MIEU-M1-Mini FP16 safetensors still missing after download"}
        print(json.dumps(msg, indent=2))
        (RESULTS / "mieu_mini.json").write_text(json.dumps(msg, indent=2))
        return

    device, kind = torch_device()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch_dtype(kind)).eval().to(device)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def generate(prompt):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=args.max_new,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        dt = time.perf_counter() - t0
        gen = out[0][ids["input_ids"].shape[1]:]
        return tok.decode(gen, skip_special_tokens=True), dt, int(gen.shape[0])

    results = {"model": "Cyrax321/MIEU-M1-Mini (FP16 weights)", "device": kind, "cases": []}
    cases = [dict(c) for c in CASES]
    cases[0]["repeat"] = args.repeat_schema
    for case in cases:
        rec = {"case": case["name"], "samples": []}
        for _ in range(case["repeat"]):
            try:
                txt, dt, ntok = generate(case["prompt"])
            except Exception as e:
                rec["samples"].append({"error": f"{type(e).__name__}: {e}"})
                continue
            s = {"output_head": txt[:600], "seconds": round(dt, 2),
                 "tokens": ntok, "tok_per_s": round(ntok / dt, 1) if dt > 0 else None}
            if case["name"].startswith("schema"):
                obj = extract_json(txt)
                s["json_parsed"] = obj is not None
                if obj is not None:
                    s["parsed"] = obj
                    s["keys_present"] = {k: (k in obj) for k in REQUIRED_KEYS}
                    s["all_keys"] = all(k in obj for k in REQUIRED_KEYS)
                    s["status_in_enum"] = obj.get("status") in STATUS_ENUM
                    s["respects_move"] = (
                        str(obj.get("object", "")).lower().find("seattle") >= 0)
                    s["supersedes_austin"] = (
                        obj.get("status") in ("superseded", "contradicted")
                        or obj.get("valid_to") is not None)
            rec["samples"].append(s)
        results["cases"].append(rec)
        print(f"== {case['name']} ==")
        print(json.dumps(rec, indent=2)[:1800])

    schema = next((c for c in results["cases"] if c["case"].startswith("schema")), None)
    if schema:
        parsed = [s for s in schema["samples"] if s.get("json_parsed")]
        results["summary"] = {
            "schema_valid_rate": round(len(parsed) / max(1, len(schema["samples"])), 3),
            "n_schema_samples": len(schema["samples"]),
            "any_respects_move": any(s.get("respects_move") for s in parsed),
            "any_supersedes_austin": any(s.get("supersedes_austin") for s in parsed),
        }
    (RESULTS / "mieu_mini.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {RESULTS / 'mieu_mini.json'}")
    print("SUMMARY:", json.dumps(results.get("summary")))


if __name__ == "__main__":
    main()
