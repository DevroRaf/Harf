"""Compare model versions, then train the winner longer and save it.

    python run_experiments.py              (about 2 hours on a laptop CPU)
    python run_experiments.py --quick      (a few minutes, just to test)

Experiments (each on the SAME practice data and the SAME validation lines):
  CNN backbone: standard 3x3 conv   vs  depthwise-separable  (LECTURE 9.2)
  RNN type    : LSTM                vs  GRU                  (LECTURE 11.1)
Score: CER (character error rate, lower is better) on 400 validation lines.
"""
import argparse
import json

from config import DOCS_DIR
from train import run

PLAN = [("std", "lstm"), ("std", "gru"), ("light", "lstm"), ("light", "gru")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--compare-steps", type=int, default=800)
    ap.add_argument("--final-steps", type=int, default=4000)
    a = ap.parse_args()
    cmp_steps, final_steps = (60, 100) if a.quick else (a.compare_steps, a.final_steps)

    results = [run(bb, r, steps=cmp_steps, name=f"cmp_{bb}_{r}") for bb, r in PLAN]
    winner = min(results, key=lambda r: r["val_cer"])
    print(f"\nWINNER: {winner['backbone']} + {winner['rnn']}  -> training it for {final_steps} steps")
    final = run(winner["backbone"], winner["rnn"], steps=final_steps,
                name=f"final_{winner['backbone']}_{winner['rnn']}", save_base=True)

    names = {"std": "Standard CNN", "light": "Lightweight CNN (depthwise)"}
    lines = [
        "# Experiment results",
        "",
        f"All models trained for {cmp_steps} steps (batch 32) on computer-made practice lines,",
        "then tested on the same 400 validation lines they never saw. Lower error is better.",
        "",
        "| CNN part | Memory part | Weights | Char. error (CER) | Word error (WER) | Lines 100% right | ms per line |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {names[r['backbone']]} | {r['rnn'].upper()} | {r['params']:,} | "
                     f"{r['val_cer']:.1%} | {r['val_wer']:.1%} | {r['val_line_acc']:.0%} | {r['ms_per_line']} |")
    lines += [
        "",
        f"**Chosen:** {names[winner['backbone']]} + {winner['rnn'].upper()} (lowest character error).",
        "",
        f"**Final model** ({final_steps} steps): CER {final['val_cer']:.1%}, WER {final['val_wer']:.1%}, "
        f"lines 100% right {final['val_line_acc']:.0%}, {final['train_minutes']} minutes of training.",
        "",
        "Note: these numbers are on computer-made (font) handwriting. Real handwriting from",
        "the camera is harder; that is why the app has a \"Train data\" mode.",
    ]
    (DOCS_DIR / "results.md").write_text("\n".join(lines), encoding="utf-8")
    (DOCS_DIR / "results.json").write_text(json.dumps({"compare": results, "final": final}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
