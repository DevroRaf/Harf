"""Makes practice images of "handwritten" English text lines.

There is no free English handwriting dataset we could use without a
licence/registration, so the BASE model learns from text drawn with the
handwriting-style fonts that come with Windows. Then YOU teach it your own
handwriting in "Train data" mode (see harf.py / finetune.py).

LECTURE 9.1 CNN -> DATA AUGMENTATION: every image is randomly tilted, blurred,
                   made darker/lighter, given noise and shadows, so the CNN
                   learns the SHAPE of letters, not one exact picture.
"""
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import available_fonts
from preprocess import normalize_line

WORDS = """
the of and to a in is you that it he was for on are as with his they I at be
this have from or one had by word but not what all were we when your can said
there use an each which she do how their if will up other about out many then
them these so some her would make like him into time has look two more write
go see number no way could people my than first water been call who oil its now
find long down day did get come made may part over new sound take only little
work know place year live me back give most very after thing our just name good
sentence man think say great where help through much before line right too mean
old any same tell boy follow came want show also around form three small set put
end does another well large must big even such because turn here why ask went men
read need land different home us move try kind hand picture again change off play
spell air away animal house point page letter mother answer found study still
learn should America world high every near add food between own below country
plant last school father keep tree never start city earth eye light thought head
under story saw left few while along might close something seem next hard open
example begin life always those both paper together got group often run important
until children side feet car mile night walk white sea began grow took river four
carry state once book hear stop without second late miss idea enough eat face
watch far Indian really almost let above girl sometimes mountain cut young talk
soon list song being leave family it's Monday Friday Tashkent Inha university
student teacher exam project camera model letter handwriting computer phone
hello world today tomorrow morning evening class lecture network learning deep
neural vision text scan train data correct wrong error test final report demo
""".split()

PUNCT_END = [".", ".", "!", "?", ",", ":", ""]


def random_text(rng: random.Random) -> str:
    """A random line: mostly real words, sometimes numbers or random letters."""
    r = rng.random()
    if r < 0.08:   # random letters, so rare letters (q, z, x...) get practice too
        letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        return " ".join("".join(rng.choice(letters) for _ in range(rng.randint(2, 7)))
                        for _ in range(rng.randint(1, 3)))
    if r < 0.14:   # numbers, dates, prices
        return rng.choice([f"{rng.randint(1, 31)}/{rng.randint(1, 12)}/{rng.randint(1990, 2030)}",
                           f"{rng.randint(1, 999)} {rng.choice(WORDS)}",
                           f"${rng.randint(1, 9999)}", f"{rng.randint(0, 100)}%",
                           f"+998 {rng.randint(90, 99)} {rng.randint(100, 999)} {rng.randint(10, 99)} {rng.randint(10, 99)}"])
    words = [rng.choice(WORDS) for _ in range(rng.randint(1, 6))]
    if rng.random() < 0.5:
        words[0] = words[0].capitalize()
    if rng.random() < 0.08:
        words = [w.upper() for w in words]
    text = " ".join(words) + rng.choice(PUNCT_END)
    if rng.random() < 0.05:
        text = '"' + text + '"'
    return text


class Renderer:
    """Draws text with a random font, then applies random "camera" effects."""

    def __init__(self, seed: int = 0, fonts=None):
        self.rng = random.Random(seed)
        self.fonts = fonts or available_fonts()
        if not self.fonts:
            raise RuntimeError("No fonts found in C:/Windows/Fonts")
        self._cache = {}

    def _font(self, path, size):
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size)
        return self._cache[key]

    def render(self, text: str) -> np.ndarray:
        rng = self.rng
        font = self._font(rng.choice(self.fonts), rng.randint(26, 46))
        l, t, r, b = font.getbbox(text)
        W, H = r - l + 60, b - t + 50
        img = Image.new("L", (W, H), color=rng.randint(200, 255))
        ImageDraw.Draw(img).text((30 - l, 25 - t), text, font=font, fill=rng.randint(0, 70))
        a = np.array(img)

        # crop to the ink with a random margin
        ys, xs = np.where(a < a.max() - 40)
        if len(xs):
            m = rng.randint(2, 10)
            a = a[max(0, ys.min() - m):ys.max() + m, max(0, xs.min() - m):xs.max() + m]
        return self.augment(a)

    # LECTURE 9.1: data augmentation
    def augment(self, a: np.ndarray) -> np.ndarray:
        rng = self.rng
        a = a.astype(np.float32)
        h, w = a.shape
        bg = float(np.percentile(a, 90))
        # small rotation + slant (shear), like a hand-held paper
        ang, shear = rng.uniform(-3, 3), rng.uniform(-0.3, 0.3)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        M[0, 1] += shear
        M[0, 2] -= shear * h / 2
        a = cv2.warpAffine(a, M, (w, h), borderValue=bg)
        # thicker or thinner pen
        if rng.random() < 0.3:
            k = np.ones((2, 2), np.uint8)
            a = cv2.erode(a, k) if rng.random() < 0.6 else cv2.dilate(a, k)
        # uneven light (a shadow gradient across the line)
        if rng.random() < 0.5:
            grad = np.linspace(rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0), w, dtype=np.float32)
            a = a * grad[None, :]
        # low contrast (weak pencil / bad light)
        if rng.random() < 0.3:
            a = bg - (bg - a) * rng.uniform(0.3, 0.8)
        # blur (camera out of focus) and noise (camera sensor)
        if rng.random() < 0.5:
            a = cv2.GaussianBlur(a, (3, 3), rng.uniform(0.3, 1.2))
        a = a + np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(0, 12), a.shape)
        # small low-resolution effect (camera far from paper)
        if rng.random() < 0.3:
            f = rng.uniform(0.4, 0.8)
            a = cv2.resize(cv2.resize(a, (max(8, int(w * f)), max(8, int(h * f)))), (w, h))
        return np.clip(a, 0, 255).astype(np.uint8)

    def sample(self):
        """Return (normalized line image, text)."""
        text = random_text(self.rng)
        return normalize_line(self.render(text)), text


if __name__ == "__main__":
    # Save a few examples so you can SEE what the model practises on.
    from config import DOCS_DIR
    r = Renderer(seed=1)
    rows = []
    for _ in range(8):
        img, text = r.sample()
        img = (img * 255).astype(np.uint8)
        img = cv2.copyMakeBorder(img, 4, 4, 4, max(0, 520 - img.shape[1]), cv2.BORDER_CONSTANT, value=255)[:, :520]
        rows.append(img)
        print(repr(text))
    cv2.imwrite(str(DOCS_DIR / "synthetic_examples.png"), np.vstack(rows))
    print("saved", DOCS_DIR / "synthetic_examples.png")
