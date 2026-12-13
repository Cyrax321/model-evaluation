"""Calibron eval: config/weight audit + open-loop probe.

Full closed-loop Hopper rollout needs the `calibron` package from
https://github.com/Cyrax321/calibron plus gymnasium+mujoco; if available
we run DecisionPredictor closed-loop, otherwise we audit the safetensors
weights against config.json and report parameter counts / scaler stats.
Published eval JSONs shipped in calibron-d1-small are copied into results
for comparison with what we can reproduce locally.
"""
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def audit(name):
    base = ROOT / "models" / name
    res = {"model": name}
    cfg_p, w_p, sc_p = base / "config.json", base / "model.safetensors", base / "scaler.json"
    if not w_p.exists():
        res["error"] = "model.safetensors missing (download first)"
        return res
    if cfg_p.exists():
        res["config"] = json.loads(cfg_p.read_text())
    if sc_p.exists():
        res["scaler_keys"] = list(json.loads(sc_p.read_text()).keys())
    total = 0
    shapes, dtypes = {}, {}
    with safe_open(str(w_p), framework="numpy") as f:
        for k in f.keys():
            t = f.get_slice(k)
            shapes[k] = t.get_shape()
            dtypes[k] = str(t.get_dtype())
            total += int(np.prod(t.get_shape())) if t.get_shape() else 1
    res["num_tensors"] = len(shapes)
    res["total_params_from_weights"] = total
    res["tensor_keys_sample"] = list(shapes)[:12]
    res["dtypes_seen"] = sorted(set(dtypes.values()))
    res["open_loop_probe"] = "needs calibron package + torch (see README)"
    # shipped published eval (small repo only)
    pub = base / "runs" / "eval_calibron.json"
    if pub.exists():
        res["published_eval_calibron"] = json.loads(pub.read_text())
    return res


def closed_loop_if_possible():
    """Try the real thing: calibron DecisionPredictor + Hopper-v5."""
    try:
        import gymnasium as gym  # noqa
        import torch  # noqa
        from calibron.inference import DecisionPredictor  # noqa
    except Exception as e:
        return {"closed_loop": f"unavailable: {type(e).__name__}: {e}"}
    out = {}
    for name in ["calibron-d1-nano", "calibron-d1-small"]:
        base = ROOT / "models" / name
        if not (base / "model.safetensors").exists():
            continue
        try:
            pred = DecisionPredictor.from_pretrained(str(base))
            env = gym.make("Hopper-v5")
            returns = []
            for ep in range(3):
                obs, _ = env.reset(seed=42 + ep)
                done, total = False, 0.0
                hist_states, hist_actions, hist_rtg = [], [], []
                rtg = 3600.0
                while not done:
                    hist_states.append(obs)
                    hist_rtg.append([rtg / 1000.0])
                    st = np.array(hist_states[-20:], dtype=np.float32)
                    rt = np.array(hist_rtg[-20:], dtype=np.float32)
                    r = pred.predict(states=st, returns_to_go=rt)
                    act = np.array(r["action"] if isinstance(r, dict) else r, dtype=np.float32).reshape(-1)
                    obs, rew, term, trunc, _ = env.step(act)
                    hist_actions.append(act)
                    total += rew
                    rtg -= rew
                    done = term or trunc
                returns.append(total)
            out[name] = {"episodes": 3, "mean_return": float(np.mean(returns)), "returns": returns}
        except Exception as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return {"closed_loop": out}


def main():
    results = {n: audit(n) for n in ["calibron-d1-nano", "calibron-d1-small"]}
    results.update(closed_loop_if_possible())
    (OUT / "calibron.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps(results, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
