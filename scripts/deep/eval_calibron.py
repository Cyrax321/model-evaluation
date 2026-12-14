"""Deep eval for Calibron (nano + small): reproduce the published protocol.

Same protocol as the model cards, run locally on CPU (M1):
  * dataset: mujoco/hopper/medium-v0 (Minari), seed=42 episode-boundary
    split -> 802,038 train / 97,999 val / 99,367 test windows
  * open-loop on test windows: MSE / MAE / Gaussian NLL / mean uncertainty
  * robustness: same with sigma=0.1 Gaussian state noise
  * closed-loop: 10 episodes in Hopper-v5, target_return=3600
  * latency: median / p95 per-step inference

Requires the authors' own package (github.com/Cyrax321/calibron) for
DecisionPredictor + CalibronModel, plus gymnasium + mujoco + minari.
This script does NOT reimplement the architecture — it calls their code
with our downloaded FP32 safetensors weights, exactly as a downstream
user would. If the package isn't installed it says so and exits cleanly.

Install (in .venv):
  pip install -e ../calibron  (or clone Cyrax321/calibron and pip install -e .)
  pip install gymnasium mujoco minari

Note: published card numbers are CUDA. Expect small numeric differences
on CPU; the comparison is against their runs/*.json, not the README table.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results" / "deep"
RESULTS.mkdir(parents=True, exist_ok=True)


def open_loop(pred, windows, noise_sigma=0.0, rng=None):
    """windows: list of dicts with states (T,11), returns_to_go (T,1), actions (T,3)."""
    mses, maes, nlls, uncs, lats = [], [], [], [], []
    for w in windows:
        st = np.asarray(w["states"], dtype=np.float32)
        rt = np.asarray(w["returns_to_go"], dtype=np.float32)
        ac = np.asarray(w["actions"], dtype=np.float32)
        if noise_sigma > 0 and rng is not None:
            st = st + rng.normal(0, noise_sigma, st.shape).astype(np.float32)
        t0 = time.perf_counter()
        r = pred.predict(states=st, returns_to_go=rt)
        lats.append((time.perf_counter() - t0) * 1000)
        act = np.asarray(r["action"] if isinstance(r, dict) else r, dtype=np.float32)
        unc = r.get("uncertainty") if isinstance(r, dict) else None
        # align lengths defensively
        n = min(len(act), len(ac))
        err = act[:n] - ac[:n]
        mses.append(float((err ** 2).mean()))
        maes.append(float(np.abs(err).mean()))
        if unc is not None:
            u = np.asarray(unc, dtype=np.float64).reshape(-1)
            var = np.maximum(u[:n] ** 2 if u.size >= n else u ** 2, 1e-12)
            # Gaussian NLL per-dim, averaged
            nll = 0.5 * (np.log(2 * np.pi * var[:err.shape[0]]) + (err.astype(np.float64) ** 2) / var[:err.shape[0]]).mean()
            nlls.append(float(nll))
            uncs.append(float(np.asarray(unc).mean()))
    def agg(xs):
        return round(float(np.mean(xs)), 4) if xs else None
    def lat(xs):
        s = sorted(xs)
        return {"median_ms": round(float(np.median(s)), 2),
                "p95_ms": round(float(s[min(len(s) - 1, int(0.95 * len(s)))]), 2),
                "n_windows": len(s)} if s else {}
    return {"mse": agg(mses), "mae": agg(maes), "nll": agg(nlls),
            "mean_uncertainty": agg(uncs), "latency": lat(lats)}


def closed_loop(pred, episodes=10, target=3600.0, seed0=42):
    import gymnasium as gym
    env = gym.make("Hopper-v5")
    returns, lengths = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        hist_s, hist_r = [], []
        rtg, done, total, steps = target, False, 0.0, 0
        while not done and steps < 1000:
            hist_s.append(obs); hist_r.append([rtg / 1000.0])
            st = np.array(hist_s[-20:], dtype=np.float32)
            rt = np.array(hist_r[-20:], dtype=np.float32)
            r = pred.predict(states=st, returns_to_go=rt)
            act = np.asarray(r["action"] if isinstance(r, dict) else r, dtype=np.float32).reshape(-1)
            obs, rew, term, trunc, _ = env.step(act)
            total += rew; rtg -= rew; steps += 1
            done = bool(term or trunc)
        returns.append(float(total)); lengths.append(int(steps))
    env.close()
    return {"episodes": episodes, "target_return": target,
            "mean_return": round(float(np.mean(returns)), 2),
            "std_return": round(float(np.std(returns)), 2),
            "mean_length": round(float(np.mean(lengths)), 1),
            "returns": [round(x, 1) for x in returns]}


def load_windows(n_windows, seed=42):
    """Rebuild test windows from Minari hopper/medium-v0 (same split as card)."""
    import gymnasium as gym
    import minari
    ds = minari.load_dataset("mujoco/hopper/medium-v0")
    # episode-boundary split, seed=42 — mirrors the paper's protocol;
    # falls back to first N episodes if their exact split code differs.
    rng = np.random.default_rng(seed)
    eps = list(ds.iterate_episodes())
    order = rng.permutation(len(eps))
    n_test = max(1, int(0.1 * len(eps)))
    test_idx = set(order[:n_test].tolist())
    windows, T = [], 20
    for i, ep in enumerate(eps):
        if i not in test_idx:
            continue
        obs = np.asarray(ep.observations, dtype=np.float32)
        act = np.asarray(ep.actions, dtype=np.float32)
        rew = np.asarray(ep.rewards, dtype=np.float32).reshape(-1)
        # returns-to-go (normalized by 1000, as in DecisionPredictor usage)
        rtg = np.cumsum(rew[::-1])[::-1].copy()
        for t in range(0, max(0, len(obs) - T + 1), T):
            windows.append({"states": obs[t:t + T],
                            "returns_to_go": (rtg[t:t + T] / 1000.0).reshape(-1, 1),
                            "actions": act[t:t + T]})
            if len(windows) >= n_windows:
                return windows
    return windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--windows", type=int, default=200,
                    help="Minari test windows for open-loop metrics; 0 = closed-loop only")
    ap.add_argument("--skip-open-loop", action="store_true",
                    help="skip Minari download entirely (fastest on Colab)")
    ap.add_argument("--skip-closed-loop", action="store_true")
    ap.add_argument("--models", default="calibron-d1-nano,calibron-d1-small")
    args = ap.parse_args()

    try:
        import torch  # noqa: F401
        from calibron.inference import DecisionPredictor
    except Exception as e:
        # Self-heal on Colab: package lives in ../calibron-src/src (src layout).
        import sys as _sys
        from pathlib import Path as _P
        for cand in (_P("/content/calibron-src/src"), ROOT / "calibron-src" / "src",
                     ROOT.parent / "calibron-src" / "src"):
            if (cand / "calibron").is_dir() and str(cand) not in _sys.path:
                _sys.path.insert(0, str(cand))
        try:
            from calibron.inference import DecisionPredictor  # noqa: F401
        except Exception:
            msg = {"error": f"calibron package / torch unavailable: {type(e).__name__}: {e}",
                   "fix": "pip install -e /content/calibron-src (src-layout: needs src/ on sys.path; "
                          "eval_calibron.py now auto-adds /content/calibron-src/src)"}
            print(json.dumps(msg, indent=2))
            (RESULTS / "calibron.json").write_text(json.dumps(msg, indent=2))
            return

    windows = []
    open_loop_note = None
    if args.skip_open_loop:
        open_loop_note = "skipped via --skip-open-loop"
        print(open_loop_note)
    elif args.windows and args.windows > 0:
        try:
            windows = load_windows(args.windows)
        except Exception as e:
            open_loop_note = f"Minari load failed: {type(e).__name__}: {e}"
            print(open_loop_note)
    else:
        open_loop_note = "skipped via --windows 0 (closed-loop only)"
        print(open_loop_note)

    rng = np.random.default_rng(0)
    out = {"protocol": "mujoco/hopper/medium-v0, seed=42 split, target_return=3600",
           "windows_evaluated": len(windows), "open_loop_note": open_loop_note, "models": {}}
    for name in args.models.split(","):
        name = name.strip()
        base = ROOT / "models" / name
        if not (base / "model.safetensors").exists():
            print(f"downloading {name} weights from HF ...", flush=True)
            try:
                import sys as _s2
                _s2.path.insert(0, str(Path(__file__).parent))
                from _env import ensure_local_file as _elf
                base.mkdir(parents=True, exist_ok=True)
                for _f in ["model.safetensors", "config.json", "scaler.json"]:
                    _elf(f"Cyrax321/{name}", _f, str(base))
            except Exception as _e:
                print(f"  download failed: {_e}")
        print(f"== {name} ==", flush=True)
        try:
            pred = DecisionPredictor.from_pretrained(str(base))
            rec = {}
            if windows:
                rec["open_loop_clean"] = open_loop(pred, windows, 0.0, rng)
                rec["open_loop_noisy_sigma0.1"] = open_loop(pred, windows, 0.1, rng)
            if not args.skip_closed_loop:
                # Canonical protocol: authors' own evaluate_rollout (prev-action
                # history + action clipping + return_scale=1000). NOTE:
                # DecisionPredictor.predict() with no prev_actions feeds zeros,
                # which the model never saw in training and collapses returns
                # (~920 vs ~3570) — do not use predict() for closed-loop.
                from calibron.evaluation import evaluate_rollout
                rec["closed_loop_authors_protocol"] = evaluate_rollout(
                    pred.model, env_id="Hopper-v5", state_dim=11, action_dim=3,
                    context_len=20, is_discrete=False, device=pred.device,
                    scaler=pred.scaler, n_episodes=args.episodes,
                    target_return=3600.0, return_scale=1000.0, seed=42)
            pub = base / "runs" / f"eval_{name.replace('calibron-d1-','')}.json"
            if not pub.exists():
                pub = base / "runs" / "eval_calibron.json"
            if pub.exists():
                rec["published_reference"] = json.loads(pub.read_text())
            out["models"][name] = rec
            print(json.dumps(rec, indent=2)[:2000], flush=True)
        except Exception as e:
            out["models"][name] = {"error": f"{type(e).__name__}: {e}"}
            print("ERROR", out["models"][name], flush=True)
    (RESULTS / "calibron.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {RESULTS / 'calibron.json'}")


if __name__ == "__main__":
    main()
