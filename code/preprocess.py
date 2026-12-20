"""From a camera photo to clean, same-height text-line images.

Steps:
  1. find_paper()   - find the sheet of paper in the photo (a bounding box)
  2. find_lines()   - cut the paper into one box per line of writing
  3. normalize_line() - make every line image look the same to the model

LECTURE 10.1 Object Detection -> steps 1 and 2 produce BOUNDING BOXES
                                 (x, y, width, height), like a detector does.
                                 We use simple image rules instead of a trained
                                 detector (YOLO), because a page of text has a
                                 very regular layout: dark lines on light paper.
LECTURE 9.1 CNN               -> step 3: images are grids of numbers; a CNN
                                 needs inputs of a fixed height and similar
                                 brightness range.
"""
import cv2
import numpy as np

from config import IMG_H


# ------------------------------------------------------------------ step 3
def normalize_line(gray: np.ndarray) -> np.ndarray:
    """Gray line image (any size) -> float32 array, height IMG_H, values 0..1.

    Dark ink on light background. Brightness is stretched so that the darkest
    ink is near 0 and the paper is near 1, whatever the room lighting was.
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    g = np.clip((g - lo) / max(hi - lo, 1.0), 0, 1)
    h, w = g.shape
    new_w = max(8, int(round(w * IMG_H / max(h, 1))))
    return cv2.resize(g, (new_w, IMG_H), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ helpers
def _ink_mask(gray: np.ndarray) -> np.ndarray:
    """White = ink, black = paper. Adaptive threshold copes with shadows."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 15)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _runs(flags: np.ndarray, min_gap: int, min_len: int):
    """Turn a 0/1 array into (start, end) runs; small gaps are bridged."""
    runs, start, gap = [], None, 0
    for i, f in enumerate(flags):
        if f:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap > min_gap:
                runs.append((start, i - gap + 1))
                start, gap = None, 0
    if start is not None:
        runs.append((start, len(flags) - gap))
    return [(a, b) for a, b in runs if b - a >= min_len]


# ------------------------------------------------------------------ step 1
def find_paper(frame: np.ndarray):
    """Return (x, y, w, h) of the biggest bright area (the paper), or the
    whole frame minus a small border if no paper is found."""
    H, W = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(gray, (W // 4, H // 4))
    _, bright = cv2.threshold(cv2.GaussianBlur(small, (7, 7), 0), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 0.15 * small.shape[0] * small.shape[1]:
            x, y, w, h = cv2.boundingRect(c)
            m = 3  # step inside the paper edge a little
            return (x * 4 + m * 4, y * 4 + m * 4, max(1, w * 4 - 2 * m * 4), max(1, h * 4 - 2 * m * 4))
    m = int(0.04 * min(H, W))
    return (m, m, W - 2 * m, H - 2 * m)


# ------------------------------------------------------------------ step 2
def find_lines(gray: np.ndarray):
    """Return a list of (x, y, w, h) boxes, one per line of writing, top to bottom.

    Idea (a "horizontal projection profile"): count the ink pixels in every
    ROW. Rows with ink belong to a line of text; empty rows are the gaps
    between lines. Then, inside each line, count ink in every COLUMN to find
    where the writing starts and ends.
    """
    mask = _ink_mask(gray)
    H, W = mask.shape
    # ignore tiny specks: keep only connected blobs of a sensible size
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= 12 and h >= 4 and h < 0.5 * H and w < 0.95 * W:
            keep[i] = True
    mask = np.where(keep[labels], 255, 0).astype(np.uint8)

    rows = (mask > 0).sum(axis=1)
    if rows.max() == 0:
        return []
    row_has_ink = rows > max(2, 0.08 * rows.max())
    boxes = []
    for y0, y1 in _runs(row_has_ink, min_gap=3, min_len=8):
        cols = (mask[y0:y1] > 0).sum(axis=0) > 0
        col_runs = _runs(cols, min_gap=max(25, 2 * (y1 - y0)), min_len=4)
        if not col_runs:
            continue
        x0, x1 = col_runs[0][0], col_runs[-1][1]
        pad_y = int(0.25 * (y1 - y0)) + 2
        pad_x = int(0.3 * (y1 - y0)) + 2
        bx0, by0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        bx1, by1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
        if (bx1 - bx0) >= 15 and (by1 - by0) >= 10:
            boxes.append((bx0, by0, bx1 - bx0, by1 - by0))
    return boxes


def lines_from_frame(frame: np.ndarray):
    """Full pipeline for one camera frame.

    Returns (paper_box, [(line_box_in_frame, gray_crop), ...]).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    px, py, pw, ph = find_paper(frame)
    paper = gray[py:py + ph, px:px + pw]
    out = []
    for (x, y, w, h) in find_lines(paper):
        out.append(((px + x, py + y, w, h), paper[y:y + h, x:x + w].copy()))
    return (px, py, pw, ph), out
