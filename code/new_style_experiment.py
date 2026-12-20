"""Does "Train data" mode really help with a NEW handwriting style?

We pretend a new person uses Harf. Their "handwriting" is a font the base
model has NEVER seen (Monotype Corsiva). We:
  1. measure the error on 200 of their lines          (before)
  2. let them "correct" 10 / 30 other lines, fine-tune (like Train mode)
  3. measure the error on the same 200 lines again     (after)
This is the "before vs after adding our own data" experiment from the
project guidelines.

    python new_style_experiment.py
"""
import copy
import json

from config import DOCS_DIR, FONT_DIR
from finetune import finetune
from recognizer import Recognizer
from synth_data import Renderer, random_text
from text_codec import cer, wer

NEW_STYLE = [str(FONT_DIR / "MTCORSVA.TTF")]


def make_lines(n, seed):
    """Raw (not yet normalized) gray line images in the new style + their text."""
    r = Renderer(seed=seed, fonts=NEW_STYLE)
    out = []
    for _ in range(n):
        text = random_text(r.rng)
        out.append((r.render(text), text))
    return out


def score(rec, lines):
    preds = [rec.read_line(img) for img, _ in lines]
    trues = [t for _, t in lines]
    n = len(lines)
    return {"cer": sum(map(cer, preds, trues)) / n, "wer": sum(map(wer, preds, trues)) / n,
            "exact": sum(p == t for p, t in zip(preds, trues)) / n}


def main():
    rec = Recognizer()
    base_model = copy.deepcopy(rec.model)
    test = make_lines(200, seed=777)
    teach_all = make_lines(30, seed=555)
    rows = [{"lines": 0, "steps": 0, **score(rec, test)}]
    print("before:", rows[-1])
    for n_lines, steps in ((10, 60), (30, 120)):
        rec.model = copy.deepcopy(base_model)
        finetune(rec.model, steps=steps, items=teach_all[:n_lines], save=False)
        rows.append({"lines": n_lines, "steps": steps, **score(rec, test)})
        print(f"after {n_lines} corrected lines:", rows[-1])

    md = ["# New handwriting style: before vs after Train mode", "",
          "The base model never saw this style (Monotype Corsiva font). Error is measured on 200 test lines in that style.", "",
          "| Corrected lines given | Practice steps | Char. error (CER) | Word error (WER) | Lines 100% right |",
          "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['lines']} | {r['steps']} | {r['cer']:.1%} | {r['wer']:.1%} | {r['exact']:.0%} |")
    (DOCS_DIR / "new_style_results.md").write_text("\n".join(md), encoding="utf-8")
    (DOCS_DIR / "new_style_results.json").write_text(json.dumps(rows, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
