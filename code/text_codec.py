"""Turning text into numbers and back, plus the error scores (CER / WER).

LECTURE 12.2 Tokenization  -> encode() / decode(): character-level tokenizer
LECTURE 12   NLP Intro     -> edit_distance(), cer(), wer(): comparing two texts
"""
from config import CHARSET

BLANK = 0                                   # CTC "blank" token (no character here)
CHAR2ID = {c: i + 1 for i, c in enumerate(CHARSET)}
ID2CHAR = {i + 1: c for i, c in enumerate(CHARSET)}
NUM_CLASSES = len(CHARSET) + 1              # +1 for the blank


# ------------------------------------------------------------------ tokenizer
# LECTURE 12.2: a tokenizer maps text -> list of IDs.
# Our "vocabulary" is just the characters in CHARSET (81 tokens + blank).
# Unknown characters (e.g. emoji) are dropped.
def clean(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = " ".join(text.split())          # collapse spaces
    return "".join(c for c in text if c in CHAR2ID)


def encode(text: str) -> list[int]:
    return [CHAR2ID[c] for c in clean(text)]


def decode(ids) -> str:
    return "".join(ID2CHAR.get(int(i), "") for i in ids)


# ------------------------------------------------------------------ CTC decoding
# The model gives one guess per small vertical slice of the image, e.g.
#   "hh-ee-ll-ll-oo"  ( "-" = blank )
# Greedy CTC decoding: 1) merge repeated letters  2) remove blanks  -> "hello"
# The blank between the two "ll" groups is what lets "hello" keep both l's.
def ctc_greedy_decode(best_ids) -> str:
    out, prev = [], None
    for i in best_ids:
        i = int(i)
        if i != prev and i != BLANK:
            out.append(i)
        prev = i
    return decode(out)


# ------------------------------------------------------------------ metrics
# LECTURE 12 NLP: edit (Levenshtein) distance = the smallest number of
# insert / delete / replace steps to turn one sequence into another.
def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1,           # delete
                           cur[j - 1] + 1,        # insert
                           prev[j - 1] + (x != y)))  # replace (free if same)
        prev = cur
    return prev[-1]


def cer(pred: str, true: str) -> float:
    """Character Error Rate: wrong characters / characters in the true text."""
    return edit_distance(pred, true) / max(1, len(true))


def wer(pred: str, true: str) -> float:
    """Word Error Rate: same idea, counted in whole words."""
    return edit_distance(pred.split(), true.split()) / max(1, len(true.split()))


if __name__ == "__main__":
    print(encode("Hi!"), "->", decode(encode("Hi!")))
    h, e, l, o = encode("helo")
    slices = [BLANK, h, h, BLANK, e, l, l, BLANK, l, o, o]   # "-hh-ell-loo"
    print("CTC demo:", slices, "->", ctc_greedy_decode(slices))
    print("CER('helo','hello') =", cer("helo", "hello"))
