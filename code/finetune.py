"""Teach the model YOUR handwriting (used by Train data mode).

    python finetune.py --steps 300      (extra practice on all saved lines)

FINE-TUNING (transfer learning): we do NOT start from zero. We take the
model that already reads font-handwriting and train it a little more on the
lines you corrected, with a SMALL learning rate so it keeps what it knew.

Each batch is half your lines, half computer-made lines. The computer-made
half stops the model from forgetting everything else ("catastrophic
forgetting") and from just memorising your few lines.
"""
import argparse
import json
import random
import time
import uuid

import cv2
from torch.utils.data import DataLoader, Dataset

from config import USER_LABELS, USER_MODEL, USER_SAMPLES_DIR
from data import SynthDataset, UserDataset, collate, load_user_samples
from model import save_model
from train import train_steps


def save_sample(gray, text: str):
    """Store one corrected line (image + correct text) on disk."""
    name = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.png"
    cv2.imwrite(str(USER_SAMPLES_DIR / name), gray)
    with open(USER_LABELS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"image": name, "text": text}, ensure_ascii=False) + "\n")


class HalfAndHalf(Dataset):
    def __init__(self, user, synth, length):
        self.user, self.synth, self.length = user, synth, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if i % 2 == 0:
            return self.user[random.randrange(len(self.user))]
        return self.synth[i]


def finetune(model, steps=40, lr=3e-4, batch=16, newest_first=None, log=print,
             items=None, save=True):
    """Train `model` on your saved lines for `steps` steps, then save it.
    (`items`/`save` are used by new_style_experiment.py to test without saving.)"""
    items = load_user_samples() if items is None else list(items)
    if not items:
        log("No saved lines yet.")
        return model
    # lines from this session are shown more often
    if newest_first:
        items = items + newest_first * 3
    n_saved = len(items) - (3 * len(newest_first) if newest_first else 0)
    ds = HalfAndHalf(UserDataset(items, repeats=1),
                     SynthDataset(10**7, seed=random.randrange(10**6)), length=steps * batch)
    loader = DataLoader(ds, batch_size=batch, collate_fn=collate)
    log(f"Learning from {n_saved} saved line(s) for {steps} steps...")
    t0 = time.time()
    train_steps(model, loader, steps, lr, val_loader=None, log=log)
    if save:
        save_model(model, USER_MODEL, extra={"finetuned_lines": len(items), "steps": steps})
        log(f"Done in {time.time() - t0:.0f}s. Saved your model -> {USER_MODEL}")
    return model


if __name__ == "__main__":
    from recognizer import Recognizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()
    rec = Recognizer()
    finetune(rec.model, steps=a.steps)
