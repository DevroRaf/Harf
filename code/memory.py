"""Correction memory: Harf remembers the words you fixed.

When you correct a line in "Train data" mode, we line up the model's words
with your words. Every word that was wrong is stored, e.g.
        "helo"  -> "hello"   (seen 3 times)
Next time the model reads "helo" (or something very close, like "heIo"),
Scan mode shows "hello" instead.

LECTURE 12 NLP -> words as tokens, edit distance to find "close" words,
                  a tiny dictionary-based post-correction step.
"""
import difflib
import json
from collections import Counter

from config import CORRECTIONS_FILE
from text_codec import edit_distance

PUNCT = ".,!?:;\"'()"


class CorrectionMemory:
    def __init__(self, path=CORRECTIONS_FILE):
        self.path = path
        self.table: dict[str, Counter] = {}
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.table = {w: Counter(r) for w, r in raw.items()}

    def save(self):
        self.path.write_text(json.dumps(self.table, indent=1, ensure_ascii=False), encoding="utf-8")

    def __len__(self):
        return len(self.table)

    # ---------------------------------------------------------------- learn
    def learn(self, predicted: str, correct: str) -> list[tuple[str, str]]:
        """Store word fixes from one line. Returns the new (wrong, right) pairs."""
        p, c = predicted.split(), correct.split()
        pairs = []
        # SequenceMatcher lines up the two word lists (like edit distance)
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=p, b=c, autojunk=False).get_opcodes():
            if op == "replace" and (i2 - i1) == (j2 - j1):
                pairs += list(zip(p[i1:i2], c[j1:j2]))
            elif op == "replace":       # e.g. "hel lo" -> "hello": store the joined form
                pairs.append((" ".join(p[i1:i2]), " ".join(c[j1:j2])))
        # store letters only: punctuation is left to the model, otherwise
        # "world" -> "world," would add a second comma later ("world,,")
        kept = []
        for wrong, right in pairs:
            w, r = wrong.strip(PUNCT), right.strip(PUNCT)
            if w and r and w != r:
                self.table.setdefault(w, Counter())[r] += 1
                kept.append((w, r))
        self.save()
        return kept

    # ---------------------------------------------------------------- apply
    def fix_word(self, word: str) -> str:
        # keep punctuation stuck to the word ("wrld," -> "world,")
        core = word.strip(PUNCT)
        if core and core != word and word not in self.table:
            start = word.find(core)
            return word[:start] + self.fix_word(core) + word[start + len(core):]
        if word in self.table:
            return self.table[word].most_common(1)[0][0]
        if len(word) >= 4:   # a close match: at most 1 character different
            for wrong, rights in self.table.items():
                if " " not in wrong and abs(len(wrong) - len(word)) <= 1 and edit_distance(word, wrong) <= 1:
                    return rights.most_common(1)[0][0]
        return word

    def apply(self, text: str) -> str:
        # first multi-word fixes, then word by word
        for wrong, rights in self.table.items():
            if " " in wrong and wrong in text:
                text = text.replace(wrong, rights.most_common(1)[0][0])
        return " ".join(self.fix_word(w) for w in text.split())
