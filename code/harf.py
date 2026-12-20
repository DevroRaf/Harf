"""HARF - reads handwritten English text from the laptop camera.

    python harf.py                  (uses the camera)
    python harf.py --image page.jpg (uses a photo instead of the camera)

Menu in the terminal:
  1) Scan text   - show a paper to the camera, press SPACE, see the text.
  2) Train data  - same, but after reading you type the correct text for each
                   line. Harf saves it, remembers your word fixes and
                   re-trains itself a little, so it reads YOUR writing better.
  3) Quit

What happens when you press SPACE (one photo):
  photo -> find paper & lines (preprocess.py, LECTURE 10.1 boxes)
        -> each line: CNN + LSTM reads it (model.py, LECTURES 9.1 / 11.1)
        -> CTC turns slice guesses into letters (text_codec.py, LECTURE 12.2)
        -> correction memory fixes words you taught it (memory.py, LECTURE 12)
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")   # hide noisy camera warnings
import cv2  # noqa: E402

from finetune import finetune, save_sample
from preprocess import lines_from_frame
from recognizer import Recognizer

WIN = "Harf camera  (SPACE = read,  Q = back to menu)"
GREEN, BLUE, RED, WHITE = (60, 200, 60), (230, 140, 40), (40, 40, 220), (255, 255, 255)


# ------------------------------------------------------------------ camera
class Camera:
    """The laptop camera, or a still photo if --image was given."""

    def __init__(self, image_path=None):
        self.still = None
        if image_path:
            self.still = cv2.imread(image_path)
            if self.still is None:
                sys.exit(f"Cannot open image {image_path}")
            return
        print("Turning on the camera...")
        self.cap = None
        for api in (cv2.CAP_DSHOW, cv2.CAP_ANY):     # DSHOW works best on Windows laptops
            cap = cv2.VideoCapture(0, api)
            if not cap.isOpened():
                continue
            # (we keep the camera's default size: asking this laptop camera
            #  for 1280x720 made it stop sending pictures)
            t = time.time()
            while time.time() - t < 5:              # cameras need a moment to wake up
                ok, _ = cap.read()
                if ok:
                    self.cap = cap
                    break
                time.sleep(0.1)
            if self.cap is not None:
                break
            cap.release()
        if self.cap is None:
            sys.exit("Could not get pictures from the camera. Close other apps that use it "
                     "(Zoom, Teams, Camera app) and check Windows Settings > Privacy > Camera.")

    def read(self):
        if self.still is not None:
            return self.still.copy()
        for _ in range(20):
            ok, frame = self.cap.read()
            if ok:
                return frame
            time.sleep(0.05)
        return None

    def flush(self):
        """Throw away old frames that piled up while we waited for typing."""
        if self.still is None:
            for _ in range(5):
                self.cap.grab()

    def release(self):
        if self.still is None:
            self.cap.release()


# ------------------------------------------------------------------ drawing
def draw_label(img, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    y = max(th + 6, y)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 8, y + 2), color, -1)
    cv2.putText(img, text, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)


def draw_boxes(img, paper, boxes, color=GREEN):
    x, y, w, h = paper
    cv2.rectangle(img, (x, y), (x + w, y + h), BLUE, 2)
    for (bx, by, bw, bh) in boxes:
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), color, 2)


def header(img, mode):
    title = "SCAN TEXT" if mode == "scan" else "TRAIN DATA"
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), (40, 40, 40), -1)
    cv2.putText(img, f"HARF - {title}   |   SPACE: read   Q: menu", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2, cv2.LINE_AA)


def result_image(frame, paper, results):
    out = frame.copy()
    draw_boxes(out, paper, [r["box"] for r in results])
    for r in results:
        x, y, _, _ = r["box"]
        draw_label(out, r["text"], x, y - 4, GREEN)
    return out


def show(name, img, max_w=1100):
    if img.shape[1] > max_w:
        img = cv2.resize(img, (max_w, int(img.shape[0] * max_w / img.shape[1])))
    cv2.imshow(name, img)
    cv2.waitKey(1)


# ------------------------------------------------------------------ modes
def do_scan(rec, frame):
    paper, results = rec.read_frame(frame)
    results = [r for r in results if r["text"].strip()]
    print("\n" + "=" * 60)
    if not results:
        print("No writing found. Tips: dark pen, big letters, good light, paper fills the screen.")
    else:
        print("HARF READ:\n")
        for r in results:
            print("   " + r["text"])
    print("=" * 60)
    show("Harf result", result_image(frame, paper, results))


def do_train(rec, frame, cam):
    paper, results = rec.read_frame(frame)
    if not results:
        print("\nNo writing found - try again (dark pen, good light, paper close to camera).")
        return
    show("Harf result", result_image(frame, paper, results))
    print("\n" + "=" * 60)
    print(f"Found {len(results)} line(s). For each line:")
    print("   press ENTER if it is right,")
    print("   or TYPE the correct text and press ENTER,")
    print("   or type  -  to skip a line.")
    print("=" * 60)
    new_items = []
    for k, r in enumerate(results, 1):
        crop = cv2.cvtColor(r["crop"], cv2.COLOR_GRAY2BGR)
        crop = cv2.resize(crop, (min(1000, int(crop.shape[1] * 80 / crop.shape[0])), 80))
        show("Harf - this line", crop)
        print(f"\nLine {k}: Harf read  ->  {r['text'] or '(nothing)'}")
        answer = input("   correct text: ").strip()
        if answer == "-":
            continue
        correct = answer or r["text"]
        if answer and answer != r["text"]:
            fixes = rec.memory.learn(r["raw"], answer)
            if fixes:
                print("   remembered:", ", ".join(f"'{a}' -> '{b}'" for a, b in fixes))
        save_sample(r["crop"], correct)
        new_items.append((r["crop"], correct))
    cv2.destroyWindow("Harf - this line")

    if new_items:
        print()
        finetune(rec.model, steps=40, newest_first=new_items)
        print("\nAfter learning, Harf now reads these lines as:")
        for (crop, correct) in new_items:
            now = rec.memory.apply(rec.read_line(crop))
            mark = "OK " if now == correct else "   "
            print(f"   {mark}{now}")
    cam.flush()


def camera_loop(rec, mode, image_path=None):
    cam = Camera(image_path)
    print("\nCamera is on. Hold the paper in front of it and press SPACE in the camera window.")
    print("Press Q in the camera window to go back to the menu.")
    n, boxes, paper = 0, [], (0, 0, 1, 1)
    while True:
        frame = cam.read()
        if frame is None:
            print("Camera stopped sending pictures.")
            break
        if n % 4 == 0:    # live preview of found lines, every 4th frame
            paper, lines = lines_from_frame(frame)
            boxes = [b for b, _ in lines]
        n += 1
        view = frame.copy()
        draw_boxes(view, paper, boxes)
        header(view, mode)
        show(WIN, view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord(" "):
            if mode == "scan":
                do_scan(rec, frame)
            else:
                do_train(rec, frame, cam)
            print("\nShow the next paper and press SPACE, or Q for the menu.")
        elif key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cam.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Harf - handwriting reader")
    ap.add_argument("--image", help="use a photo instead of the camera")
    ap.add_argument("--reset", action="store_true",
                    help="forget everything learned in Train data mode")
    a = ap.parse_args()

    if a.reset:
        from config import CORRECTIONS_FILE, USER_LABELS, USER_MODEL, USER_SAMPLES_DIR
        if input("Delete your saved lines, word memory and personal model? (yes/no): ").strip() == "yes":
            for p in [CORRECTIONS_FILE, USER_LABELS, USER_MODEL, *USER_SAMPLES_DIR.glob("*.png")]:
                p.unlink(missing_ok=True)
            print("Done. Harf is back to the base model.")
        return

    print(r"""
  _   _    _    ____  _____
 | | | |  / \  |  _ \|  ___|   handwriting reader
 | |_| | / _ \ | |_) | |_      (English)
 |  _  |/ ___ \|  _ <|  _|
 |_| |_/_/   \_\_| \_\_|
""")
    rec = Recognizer()
    print(f"Model: {rec.model_path.name}   |   words in memory: {len(rec.memory)}")
    while True:
        print("\nWhat do you want to do?")
        print("   1) Scan text")
        print("   2) Train data")
        print("   3) Quit")
        choice = input("Choose 1, 2 or 3: ").strip()
        if choice == "1":
            camera_loop(rec, "scan", a.image)
        elif choice == "2":
            camera_loop(rec, "train", a.image)
        elif choice in ("3", "q", "quit", "exit"):
            print("Bye!")
            break
        else:
            print("Please type 1, 2 or 3.")


if __name__ == "__main__":
    main()
