"""Shared settings: folders, the character list, image size.

Every other file imports this one, so a value changed here changes it everywhere.
"""
import sys
from pathlib import Path

# Print Unicode safely in the Windows terminal.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ---------------------------------------------------------------- folders
CODE_DIR = Path(__file__).resolve().parent
REPO_DIR = CODE_DIR.parent                 # github_repo/
MODELS_DIR = REPO_DIR / "models"           # base model shipped with the code
DOCS_DIR = REPO_DIR / "docs"

# Personal data (your handwriting, your corrections, your fine-tuned model)
# lives NEXT TO the repo, not inside it, so it is never uploaded by accident.
DATA_DIR = REPO_DIR.parent / "data"
USER_SAMPLES_DIR = DATA_DIR / "user_samples"     # line images you corrected
USER_LABELS = DATA_DIR / "user_labels.jsonl"     # one {"image","text"} per line
CORRECTIONS_FILE = DATA_DIR / "corrections.json" # word memory (wrong -> right)
USER_MODEL = DATA_DIR / "harf_crnn_user.pt"      # model after your training
RUNS_DIR = REPO_DIR.parent / "runs"              # every experiment run

BASE_MODEL = MODELS_DIR / "harf_crnn.pt"

for _d in (MODELS_DIR, DOCS_DIR, DATA_DIR, USER_SAMPLES_DIR, RUNS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- characters
# LECTURE 12.2 Tokenization: we use CHARACTER-level tokens.
# Each character below gets one ID. ID 0 is kept for the CTC "blank".
CHARSET = (
    " "
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    ".,!?'\"-:;()&/+%$#@"
)

# ---------------------------------------------------------------- images
# LECTURE 9.1 CNN: every text line is resized to the same HEIGHT (32 px).
# Width is kept in proportion, so long lines stay long.
IMG_H = 32
MAX_TRAIN_W = 512       # longest line width used during training

# Handwriting-style fonts that come with Windows. They are only used to make
# practice images; they are NOT part of the repository.
FONT_DIR = Path("C:/Windows/Fonts")
HANDWRITING_FONTS = [
    "segoepr.ttf", "segoeprb.ttf", "segoesc.ttf", "segoescb.ttf",  # Segoe Print / Script
    "Inkfree.ttf", "LHANDW.TTF", "BRADHITC.TTF", "ITCKRIST.TTF",     # Ink Free, Lucida Handwriting, Bradley Hand, Kristen
    "comic.ttf", "comici.ttf", "TEMPSITC.TTF", "JUICE___.TTF",       # Comic Sans, Tempus Sans, Juice
    "PRISTINA.TTF", "MISTRAL.TTF", "FRSCRIPT.TTF",                   # Pristina, Mistral, Freestyle Script
]
PRINT_FONTS = ["arial.ttf", "calibri.ttf", "times.ttf", "verdana.ttf"]  # a few printed fonts too


def available_fonts():
    """Return font paths that exist on this PC (missing ones are skipped)."""
    fonts = [FONT_DIR / f for f in HANDWRITING_FONTS + PRINT_FONTS]
    return [str(f) for f in fonts if f.exists()]
