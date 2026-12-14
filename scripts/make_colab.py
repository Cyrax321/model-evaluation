#!/usr/bin/env python3
"""Generate one-click Colab notebook(s) for the deep benchmarks.

Outputs:
  colab/Run_All_Benchmarks.ipynb  — clone repo (or copy scripts), install, run all
  colab/Run_RIEA.ipynb
  colab/Run_MIEU_Nano.ipynb
  colab/Run_MIEU_Mini.ipynb
  colab/Run_Calibron.ipynb

Each notebook: Runtime > Change runtime type > T4 GPU, then Run all.
It auto-detects CUDA (scripts in scripts/deep/* use _env.py), downloads
unquantized weights when missing, and writes results/deep/*.json +
REPORT.md. Download REPORT.md / results from the Files pane afterwards.

Usage: .venv/bin/python scripts/make_colab.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "colab"
OUT.mkdir(exist_ok=True)

SETUP = r"""#@title 1) Setup — GPU check + install (run first)
!pip install -q datasets tokenizers onnxruntime-gpu transformers safetensors huggingface_hub numpy
try:
    import torch
    print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(),
          "| device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    assert torch.cuda.is_available(), "No GPU! Runtime -> Change runtime type -> T4 GPU, then restart."
except Exception as e:
    print("GPU CHECK FAILED:", e)
import subprocess, sys
print(subprocess.run([sys.executable, "-c", "import onnxruntime as ort; print('ORT providers:', ort.get_available_providers())"], capture_output=True, text=True).stdout)
"""

CLONE = r"""#@title 0) Get the code into /content/eval (run this first)
import os, subprocess

REPO = "https://github.com/Cyrax321/model-evaluation.git"
DEST = "/content/eval"
# IMPORTANT: never rm -rf the cwd while the kernel sits inside it
# (getcwd then fails and git clone dies silently). Move out first.
os.chdir("/content")
if not os.path.exists(os.path.join(DEST, "scripts/deep/eval_riea.py")):
    subprocess.run(["rm", "-rf", DEST], check=False)
    r = subprocess.run(["git", "clone", "--depth", "1", REPO, DEST],
                       capture_output=True, text=True)
    print(r.stdout); print(r.stderr); print("clone RC:", r.returncode)
os.chdir(DEST)
print("cwd:", os.getcwd())
print("scripts exists:", os.path.exists("scripts/deep/eval_riea.py"))
assert os.path.exists("scripts/deep/eval_riea.py"), "Clone failed — check network / repo name."
# Weights (HF) + BEIR/Minari datasets download automatically on first run.
"""

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)}

def notebook(cells):
    return {"cells": cells, "metadata": {"accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}

RUNS = {
    "Run_RIEA": ("RIEA retrieval — BEIR SciFact + NFCorpus (ONNX FP32, same protocol as local baseline)",
                 "#@title 2) RIEA deep eval (SciFact + NFCorpus)\n"
                 "%run scripts/deep/eval_riea.py --subsets SciFact,NFCorpus\n"),
    "Run_MIEU_Nano": ("MIEU-Nano — retrieval + conflict + state-gate",
                     "#@title 2) MIEU-Nano deep eval\n"
                     "%run scripts/deep/eval_mieu_nano.py --subsets SciFact,NFCorpus\n"),
    "Run_MIEU_Mini": ("MIEU-Mini — structured JSON consolidation",
                     "#@title 2) MIEU-Mini deep eval (512-token budget)\n"
                     "%run scripts/deep/eval_mieu_mini.py --max-new 512 --repeat-schema 5\n"),
    "Run_Calibron": ("Calibron — closed-loop Hopper rollouts + open-loop (authors' protocol)",
                    "#@title 2) Calibron setup + eval\n"
                    "!pip install -q gymnasium mujoco minari imageio imageio-ffmpeg\n"
                    "!git clone --depth 1 https://github.com/Cyrax321/calibron /content/calibron-src 2>/dev/null; pip install -q -e /content/calibron-src\n"
                    "%run scripts/deep/eval_calibron.py --episodes 10 --windows 500\n"),
}

def write(name, cells):
    p = OUT / f"{name}.ipynb"
    p.write_text(json.dumps(notebook(cells), indent=1))
    print("wrote", p)

def main():
    for name, (title, run_cell) in RUNS.items():
        write(name, [
            md(f"# {title}\n\n**Runtime → Change runtime type → T4 GPU**, then Run all.\n"
               "Weights download automatically if missing. Results land in `results/deep/`.\n"),
            code(CLONE),
            code(SETUP),
            code(run_cell),
            code("#@title 3) Report\n%run scripts/deep/report.py\n"
                 "from google.colab import files\n"
                 "import glob\n"
                 "for f in sorted(glob.glob('results/deep/*.json')+glob.glob('results/deep/*.md')):\n    files.download(f)\n"),
        ])
    # All-in-one
    all_runs = "\n".join(f"!echo '===== {n} =====' \n%run scripts/deep/{s} {a}\n" for n, s, a in [
        ("RIEA", "eval_riea.py", "--subsets SciFact,NFCorpus"),
        ("MIEU-NANO", "eval_mieu_nano.py", "--subsets SciFact,NFCorpus"),
        ("MIEU-MINI", "eval_mieu_mini.py", "--max-new 512 --repeat-schema 5"),
        ("CALIBRON (needs its own setup cell)", "eval_calibron.py", "--episodes 10 --windows 500"),
    ])
    write("Run_All_Benchmarks", [
        md("# Run ALL deep benchmarks (T4)\n\nRuntime → T4 GPU → Run all. "
           "Calibron cell installs its package first. Downloads REPORT.md at the end.\n"),
        code(CLONE),
        code(SETUP + "\n!pip install -q gymnasium mujoco minari imageio imageio-ffmpeg\n"
             "!git clone --depth 1 https://github.com/Cyrax321/calibron /content/calibron-src 2>/dev/null; pip install -q -e /content/calibron-src\n"),
        code("#@title 2) Run every benchmark\n" + all_runs),
        code("#@title 3) Report + download\n%run scripts/deep/report.py\n"
             "from google.colab import files\nimport glob\n"
             "for f in sorted(glob.glob('results/deep/*.json')+glob.glob('results/deep/*.md')):\n    files.download(f)\n"),
    ])

if __name__ == "__main__":
    main()
