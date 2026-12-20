# Harf: a handwriting reader that learns your writing

Harf turns on the laptop camera, reads handwritten **English** text from a sheet of paper, and shows it as typed text.
If it makes a mistake, you type the right text and Harf learns from it.

*Harf* means "letter" in Uzbek.

Course project for Artificial Intelligence [SOC4040], Inha University in Tashkent, Fall 2026 (solo project).

## How it works
```
camera photo → find paper → find each line → CNN + GRU reads the line → CTC turns it into letters → word memory fixes known mistakes → text
```

## Install (Windows)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy opencv-python pillow
```

## Run
```powershell
cd code
python harf.py
```
A menu appears in the terminal:
```
1) Scan text    show a paper, press SPACE, see the text
2) Train data   same, then type the correct text for each line; Harf learns it
3) Quit
```
In the camera window, **SPACE** reads the paper and **Q** goes back to the menu.

Other commands:
| Command | What it does |
|---|---|
| `python harf.py --image photo.jpg` | Use a photo instead of the camera |
| `python harf.py --reset` | Forget everything learned in Train mode |
| `python run_experiments.py` | Retrain and compare the 4 model versions (about 1.5 hours on a laptop CPU) |
| `python finetune.py --steps 300` | Extra practice on all the lines you corrected |
| `python synth_data.py` | Save example practice images to `docs/synthetic_examples.png` |

Tips for good results: dark pen, large letters, good light, and the paper filling most of the camera view.

## Files
| File | Job | Lecture |
|---|---|---|
| `code/harf.py` | The app: menu, camera, Scan and Train modes | all |
| `code/preprocess.py` | Finds the paper and the lines (boxes); cleans each line image | 10.1, 9.1 |
| `code/model.py` | The CRNN: CNN (standard or lightweight) + bidirectional LSTM/GRU | 9.1, 9.2, 11.1 |
| `code/text_codec.py` | Character tokenizer, CTC decoding, CER/WER | 12.2, 12 |
| `code/synth_data.py` | Makes practice lines with handwriting fonts and augmentation | 9.1 |
| `code/data.py` | Datasets and batching | 9.1 |
| `code/train.py` | Training loop (CTC loss, Adam, gradient clipping) | 9.1, 11.1 |
| `code/run_experiments.py` | Compares 4 models and trains the best one | 9.2, 11.1 |
| `code/finetune.py` | Learns your handwriting from your corrections | 9.1 (transfer learning) |
| `code/memory.py` | Remembers word fixes (`helo → hello`) | 12 |
| `code/recognizer.py` | Loads the model and reads lines | — |
| `models/harf_crnn.pt` | The trained base model | — |
| `docs/results.md` | Experiment results table (4 models compared) | — |
| `docs/new_style_results.md` | Before vs after Train mode on an unseen handwriting style | — |
| `code/new_style_experiment.py` | Runs that before/after test | — |
| `docs/lecture_map.md` | Every code part mapped to its lecture, with Q&A notes | — |

Your own data (line photos, corrections and your personal model) is saved in a `data/` folder **next to** this repository, so it is never uploaded.

## Data and honesty
- **No outside dataset is used.** The base model learns from lines that the code draws with the handwriting-style fonts that come with Windows (Segoe Print, Ink Free, Bradley Hand and others). The fonts are not included in this repository.
- Real handwriting is learned from the user in Train mode.
- Libraries used: PyTorch (layers, CTC loss), OpenCV (camera, image processing), Pillow (drawing text), NumPy.
- **AI assistance:** the code was written with the help of an AI assistant (Claude). I reviewed, ran and tested it, and I can explain every part (see `docs/lecture_map.md`).
