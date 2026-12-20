"""Datasets and batching.

- SynthDataset : endless practice lines made by synth_data.Renderer
- UserDataset  : the lines YOU corrected in "Train data" mode
- collate      : puts lines of different widths into one padded batch
"""
import json
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import IMG_H, MAX_TRAIN_W, USER_LABELS, USER_SAMPLES_DIR
from preprocess import normalize_line
from synth_data import Renderer
from text_codec import clean, encode


def fit_width(img: np.ndarray) -> np.ndarray:
    """Squeeze very long lines so they fit MAX_TRAIN_W during training."""
    if img.shape[1] > MAX_TRAIN_W:
        img = cv2.resize(img, (MAX_TRAIN_W, IMG_H), interpolation=cv2.INTER_AREA)
    return img


class SynthDataset(Dataset):
    def __init__(self, size: int, seed: int = 0):
        self.size, self.seed = size, seed
        self.renderer = None

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        if self.renderer is None:   # one renderer per worker process
            self.renderer = Renderer(seed=self.seed * 1_000_003 + i)
        img, text = self.renderer.sample()
        return fit_width(img), text


class FixedSet(Dataset):
    """A fixed list of (image, text) pairs, e.g. the validation set."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_val_set(n=400, seed=12345):
    r = Renderer(seed=seed)
    return [(fit_width(img), text) for img, text in (r.sample() for _ in range(n))]


# ------------------------------------------------------------------ your data
def load_user_samples():
    """Read the lines you corrected: list of (gray crop, text)."""
    items = []
    if USER_LABELS.exists():
        for line in USER_LABELS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            img = cv2.imread(str(USER_SAMPLES_DIR / rec["image"]), cv2.IMREAD_GRAYSCALE)
            if img is not None and clean(rec["text"]):
                items.append((img, rec["text"]))
    return items


class UserDataset(Dataset):
    """Your corrected lines, each shown many times with small random changes
    (LECTURE 9.1 data augmentation) so the model learns your handwriting."""

    def __init__(self, items, repeats: int, seed: int = 0):
        self.items, self.repeats = items, repeats
        self.renderer = Renderer(seed=seed)   # reuse its augment() function

    def __len__(self):
        return len(self.items) * self.repeats

    def __getitem__(self, i):
        gray, text = self.items[i % len(self.items)]
        aug = self.renderer.augment(gray) if random.random() < 0.8 else gray
        return fit_width(normalize_line(aug)), text


# ------------------------------------------------------------------ batching
def collate(batch):
    """Pad all images in a batch to the widest one (pad = white paper)."""
    imgs, texts = zip(*batch)
    W = max(im.shape[1] for im in imgs)
    # round up to a multiple of 64: only a few different batch shapes, which
    # the CPU math library can re-use (much faster than a new shape every time)
    W = (W + 63) // 64 * 64
    x = torch.ones(len(imgs), 1, IMG_H, W)
    for k, im in enumerate(imgs):
        x[k, 0, :, :im.shape[1]] = torch.from_numpy(im)
    targets = [torch.tensor(encode(t), dtype=torch.long) for t in texts]
    target_lens = torch.tensor([len(t) for t in targets], dtype=torch.long)
    # each image produces W/4 time steps (the CNN shrinks width by 4)
    input_lens = torch.tensor([max(1, im.shape[1] // 4) for im in imgs], dtype=torch.long)
    return x, torch.cat(targets) if targets else torch.zeros(0, dtype=torch.long), \
        input_lens, target_lens, list(texts)
