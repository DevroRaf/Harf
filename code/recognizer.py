"""Reading text from an image with the trained model.

    python recognizer.py some_photo.jpg      (test without the camera)
"""
import sys

import cv2
import numpy as np
import torch

from config import BASE_MODEL, USER_MODEL
from memory import CorrectionMemory
from model import load_model
from preprocess import lines_from_frame, normalize_line
from text_codec import ctc_greedy_decode


class Recognizer:
    def __init__(self):
        self.memory = CorrectionMemory()
        self.reload()

    def reload(self):
        # Your personally trained model is used if it exists, else the base one.
        path = USER_MODEL if USER_MODEL.exists() else BASE_MODEL
        if not path.exists():
            sys.exit(f"No model found at {path}. Run: python run_experiments.py")
        self.model, self.info = load_model(path)
        self.model_path = path

    def read_line(self, gray: np.ndarray) -> str:
        """One cropped line image -> raw model text (before memory fixes)."""
        img = normalize_line(gray)
        x = torch.from_numpy(img)[None, None]           # (1, 1, 32, W)
        pad = (-x.shape[3]) % 4
        if pad:
            x = torch.nn.functional.pad(x, (0, pad), value=1.0)
        with torch.no_grad():
            best = self.model(x)[0].argmax(dim=1)       # best character per slice
        return ctc_greedy_decode(best)

    def read_frame(self, frame: np.ndarray):
        """Whole camera frame -> (paper_box, [dict(box, crop, raw, text), ...])."""
        paper, lines = lines_from_frame(frame)
        results = []
        for box, crop in lines:
            raw = self.read_line(crop)
            results.append({"box": box, "crop": crop, "raw": raw, "text": self.memory.apply(raw)})
        return paper, results


if __name__ == "__main__":
    rec = Recognizer()
    for p in sys.argv[1:]:
        img = cv2.imread(p)
        _, res = rec.read_frame(img)
        print(p)
        for r in res:
            print("  ", r["text"])
