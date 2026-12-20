"""Train one Harf model on practice (synthetic) lines.

    python train.py --backbone std --rnn lstm --steps 6000 --save-base

LECTURE 9.1 / 11.1 training ideas used here:
  * CTC loss          - lets us train with just "image + its text", without
                        marking where each letter is in the image.
  * Adam optimizer    - gradient descent with an adaptive step size.
  * Learning-rate schedule (OneCycle) - start small, go up, then slowly down.
  * Gradient clipping - stops one bad batch from making huge updates
                        (RNNs are known for "exploding gradients", lecture 11.1).
  * Validation set    - fixed lines the model never trains on; we keep the
                        model with the lowest validation error.
"""
import argparse
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import BASE_MODEL, RUNS_DIR
from data import FixedSet, SynthDataset, collate, make_val_set
from model import CRNN, count_params, save_model
from text_codec import BLANK, cer, ctc_greedy_decode, wer


def predict_batch(model, x, input_lens):
    with torch.no_grad():
        scores = model(x)                          # (B, T, classes)
    best = scores.argmax(dim=2)                    # best class per slice
    return [ctc_greedy_decode(best[k, :input_lens[k]]) for k in range(len(best))]


def evaluate(model, loader):
    model.eval()
    preds, trues = [], []
    for x, _, in_lens, _, texts in loader:
        preds += predict_batch(model, x, in_lens)
        trues += texts
    model.train()
    n = max(1, len(trues))
    return {
        "cer": sum(cer(p, t) for p, t in zip(preds, trues)) / n,
        "wer": sum(wer(p, t) for p, t in zip(preds, trues)) / n,
        "line_acc": sum(p == t for p, t in zip(preds, trues)) / n,
        "examples": list(zip(preds[:5], trues[:5])),
    }


def train_steps(model, loader, steps, lr, val_loader=None, eval_every=500, log=print):
    """Shared training loop (also used by finetune.py)."""
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    model.train()
    best, best_state, history, step, t0, running = None, None, [], 0, time.time(), 0.0
    while step < steps:
        for x, targets, in_lens, tgt_lens, _ in loader:
            # forward: scores -> log-probabilities, shape (T, B, classes) for CTCLoss
            log_probs = model(x).log_softmax(2).permute(1, 0, 2)
            loss = ctc(log_probs, targets, in_lens, tgt_lens)
            opt.zero_grad()
            loss.backward()                                    # backpropagation
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # gradient clipping
            opt.step()
            sched.step()
            step += 1
            running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()
            if val_loader is not None and (step % eval_every == 0 or step == steps):
                m = evaluate(model, val_loader)
                history.append({"step": step, "loss": round(running, 4), **{k: m[k] for k in ("cer", "wer", "line_acc")}})
                log(f"step {step:5d}  loss {running:.3f}  val CER {m['cer']:.3f}  WER {m['wer']:.3f}  "
                    f"exact {m['line_acc']:.2f}  ({time.time() - t0:.0f}s)")
                for p, t in m["examples"][:2]:
                    log(f"      true: {t!r}\n      pred: {p!r}")
                if best is None or m["cer"] < best["cer"]:
                    best = {"step": step, **{k: m[k] for k in ("cer", "wer", "line_acc")}}
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if step >= steps:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return best, history


def run(backbone="std", rnn="lstm", steps=6000, batch=32, lr=2e-3, seed=0,
        name=None, save_base=False, workers=3):
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4) - workers))
    name = name or f"{backbone}_{rnn}_s{seed}"
    out = RUNS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    model = CRNN(backbone, rnn)
    print(f"[{name}] parameters: {count_params(model):,}")

    train_loader = DataLoader(SynthDataset(steps * batch, seed=seed), batch_size=batch,
                              collate_fn=collate, num_workers=workers,
                              persistent_workers=workers > 0)
    val_loader = DataLoader(FixedSet(make_val_set()), batch_size=64, collate_fn=collate)

    t0 = time.time()
    best, history = train_steps(model, train_loader, steps, lr, val_loader)
    minutes = (time.time() - t0) / 60

    # speed test: how long does reading one line take on this CPU?
    x = torch.ones(1, 1, 32, 400)
    with torch.no_grad():
        t1 = time.time()
        for _ in range(20):
            model(x)
    ms = (time.time() - t1) / 20 * 1000

    result = {"name": name, "backbone": backbone, "rnn": rnn, "seed": seed, "steps": steps,
              "params": count_params(model), "train_minutes": round(minutes, 1),
              "ms_per_line": round(ms, 1), **{f"val_{k}": v for k, v in best.items() if k != "step"},
              "best_step": best["step"]}
    save_model(model, out / "model.pt", extra=result)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    if save_base:
        save_model(model, BASE_MODEL, extra=result)
        print("saved base model ->", BASE_MODEL)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="std", choices=["std", "light"])
    ap.add_argument("--rnn", default="lstm", choices=["lstm", "gru"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--name")
    ap.add_argument("--save-base", action="store_true", help="also save as models/harf_crnn.pt")
    a = ap.parse_args()
    run(a.backbone, a.rnn, a.steps, a.batch, a.lr, a.seed, a.name, a.save_base, a.workers)
