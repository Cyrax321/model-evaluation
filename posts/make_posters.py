#!/usr/bin/env python3
"""Generate one LinkedIn/X poster per model (1080x1080 PNG, dark theme).

One poster = one model = one value claim + one proof number.
Usage: .venv/bin/python posts/make_posters.py [calibron|mieu-nano|mieu-mini|riea]
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "images"
OUT.mkdir(exist_ok=True)

W, H = 1080, 1080
BG = (13, 17, 23)
CARD = (22, 27, 34)
BORDER = (48, 54, 61)
WHITE = (230, 237, 243)
MUTED = (139, 148, 158)
GREEN = (63, 185, 80)
BLUE = (88, 166, 255)
AMBER = (210, 153, 34)
RED = (248, 81, 73)

FONT_DIR = "/System/Library/Fonts/Supplemental"


def font(name, size):
    try:
        return ImageFont.truetype(f"{FONT_DIR}/{name}.ttf", size)
    except Exception:
        return ImageFont.load_default()


def wrap(draw, text, fnt, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=fnt) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


POSTERS = {
    "calibron": {
        "kicker": "POST 1  ·  OFFLINE RL",
        "accent": GREEN,
        "title": "Calibron-d1",
        "sub": "A 2.3M-parameter decision model that\nhits 3574 on Hopper.",
        "learned": "I built it. Then I reproduced\nmy own published number — exactly.",
        "rows": [
            ("d1-small return", "3574.14 ± 14.35", GREEN),
            ("published", "3574.14 ± 14.35", WHITE),
            ("d1-nano (348K)", "3462.80 ± 289.91", WHITE),
        ],
        "foot": "My first run scored ~920.\nBug: missing action history, not the model.",
        "cta": "Reproduce it — link in comments",
        "handle": "@Cyrax321",
    },
    "mieu-nano": {
        "kicker": "POST 2  ·  AGENT MEMORY",
        "accent": BLUE,
        "title": "MIEU-M1-Nano",
        "sub": "A 149M gatekeeper that decides\nwhat an agent should remember.",
        "learned": "I built the retriever. SciFact\nsays it genuinely works.",
        "rows": [
            ("SciFact nDCG@10", "0.683", BLUE),
            ("Recall@10", "0.794", WHITE),
            ("NFCorpus nDCG@10", "0.285  (weak — published anyway)", AMBER),
        ],
        "foot": "4 ms/query on a free T4.\n256-d embeddings, conflict reranker included.",
        "cta": "Full BEIR numbers + code — link in comments",
        "handle": "@Cyrax321",
    },
    "mieu-mini": {
        "kicker": "POST 3  ·  STRUCTURED MEMORY",
        "accent": BLUE,
        "title": "MIEU-M1-Mini",
        "sub": "A 0.6B model that turns conversations\ninto reliable, dated facts.",
        "learned": "I tested the job it was built for:\n\"Austin → Seattle\" consolidation.",
        "rows": [
            ("Schema-valid JSON", "5 / 5", BLUE),
            ("Supersedes old fact", "correct", GREEN),
            ("Speed on free T4", "~21 tok/s", WHITE),
        ],
        "foot": "Trap found: <512 tokens = empty output.\nIts <think> block eats ~270 tokens first.",
        "cta": "Prompt + results inside — link in comments",
        "handle": "@Cyrax321",
    },
    "riea": {
        "kicker": "POST 4  ·  RETRIEVAL (HONEST)",
        "accent": RED,
        "title": "RIEA-r1-small",
        "sub": "A multilingual embedder.\nMy export scored 0.038. Here's why.",
        "learned": "I benchmarked the bare ONNX\nbefore the full Python API.",
        "rows": [
            ("Bare ONNX SciFact", "0.038  nDCG@10", RED),
            ("Card claim (full API)", "0.555  NanoBEIR avg", MUTED),
            ("Missing in export", "pooling + projection", AMBER),
        ],
        "foot": "Export ≠ model. Fair Python rerun is next.\nPublishing it either way.",
        "cta": "Follow the rerun — link in comments",
        "handle": "@Cyrax321",
    },
}


def draw_poster(key, cfg):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    accent = cfg["accent"]
    # top accent bar
    d.rectangle([0, 0, W, 10], fill=accent)
    # card
    d.rounded_rectangle([56, 56, W - 56, H - 56], radius=28, fill=CARD, outline=BORDER, width=2)
    x0 = 110
    y = 120
    f_kick = font("Arial Bold", 30)
    d.text((x0, y), cfg["kicker"], font=f_kick, fill=accent)
    y += 64
    f_title = font("Arial Black", 92)
    d.text((x0, y), cfg["title"], font=f_title, fill=WHITE)
    y += 128
    f_sub = font("Arial", 40)
    for line in cfg["sub"].split("\n"):
        d.text((x0, y), line, font=f_sub, fill=MUTED)
        y += 52
    y += 18
    d.line([x0, y, W - 110, y], fill=BORDER, width=2)
    y += 34
    f_lab = font("Arial", 36)
    f_lab_b = font("Arial Bold", 36)
    for label, val, col in cfg["rows"]:
        d.text((x0, y), label, font=f_lab, fill=MUTED)
        tw = d.textlength(val, font=f_lab_b)
        d.text((W - 110 - tw, y), val, font=f_lab_b, fill=col)
        y += 58
        d.line([x0, y - 8, W - 110, y - 8], fill=(30, 36, 44), width=1)
    y += 26
    f_learn = font("Arial Bold Italic", 38)
    for line in cfg["learned"].split("\n"):
        d.text((x0, y), line, font=f_learn, fill=WHITE)
        y += 50
    y += 14
    f_foot = font("Arial Italic", 34)
    for line in cfg["foot"].split("\n"):
        d.text((x0, y), line, font=f_foot, fill=MUTED)
        y += 44
    # CTA pill (left) + handle (right, below pill so they never collide)
    pill_y = H - 220
    f_cta = font("Arial Bold", 32)
    tw = d.textlength(cfg["cta"], font=f_cta)
    px1 = x0
    px2 = px1 + tw + 52
    d.rounded_rectangle([px1, pill_y, px2, pill_y + 68], radius=34, fill=accent)
    d.text((px1 + 26, pill_y + 15), cfg["cta"], font=f_cta, fill=(13, 17, 23))
    f_h = font("Arial Bold", 30)
    hw = d.textlength(cfg["handle"], font=f_h)
    d.text((W - 110 - hw, pill_y + 86), cfg["handle"], font=f_h, fill=MUTED)
    out = OUT / f"{key}.png"
    img.save(out)
    print("wrote", out)


def main():
    keys = sys.argv[1:] or list(POSTERS)
    for k in keys:
        if k in POSTERS:
            draw_poster(k, POSTERS[k])
        else:
            print("unknown:", k, "choices:", ", ".join(POSTERS))


if __name__ == "__main__":
    main()
