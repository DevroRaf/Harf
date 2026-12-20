# Harf: which lecture each part of the code uses

Use this page to prepare for Q&A. In the code, every part also has a comment that starts with `LECTURE ...`.

## 9.1 Deep Learning (CNN)
| Where | What it does | What to say in Q&A |
|---|---|---|
| `model.py` → `conv_block`, `self.cnn` | Convolution → BatchNorm → ReLU, then MaxPool | A filter slides over the image and finds strokes, curves and loops. Pooling makes the image smaller. |
| `model.py` → pooling sizes | Height 32 → 2, width only ÷4 | Width is the reading direction, so we keep many vertical "slices" (one guess per slice). |
| `preprocess.normalize_line` | Every line becomes 32 px high, brightness from 0 to 1 | A CNN needs inputs of the same height and a similar brightness range. |
| `synth_data.Renderer.augment` | Random tilt, blur, noise, shadows, thick or thin pen | **Data augmentation**: the model learns letter shapes, not one exact picture, and overfits less. |
| `train.py` | Adam optimizer, learning-rate schedule, backpropagation | The loss tells how wrong the model is; gradients tell each weight how to change. |

## 9.2 Lightweight CNN
| Where | What it does | What to say |
|---|---|---|
| `model.py` → `dw_block` | Depthwise-separable convolution (the MobileNet idea) | A depthwise 3×3 filter per channel, then a 1×1 filter that mixes channels. It needs about 3–8× fewer weights than a normal convolution. |
| `run_experiments.py` | Standard vs lightweight backbone | Compare the weights, the error and the speed (see `docs/results.md`). Fewer weights does not always mean faster on a CPU. |

## 10.1 Object Detection
| Where | What it does | What to say |
|---|---|---|
| `preprocess.find_paper` | Finds the paper and returns a bounding box (x, y, w, h) | It localizes an object like a detector does. We use image rules (the brightest big area) instead of training YOLO. |
| `preprocess.find_lines` | One box per line of writing | **Projection profile**: count the ink in each row; empty rows are the gaps between lines. |
| `harf.py` (live view) | Green boxes drawn on the camera picture | The same as showing a detector's boxes on video. |
| Why not YOLO? | — | We would need hundreds of hand-drawn boxes to train it. A page has a simple layout, so the rules work and are fast. |

## 11.1 Deep Learning (RNN)
| Where | What it does | What to say |
|---|---|---|
| `model.py` → `self.rnn` | 2-layer **bidirectional LSTM** (or GRU) over the CNN slices | Text is a sequence. The RNN gives each slice context from its neighbors (an "r" next to "n" can look like an "m"). |
| LSTM vs GRU | `run_experiments.py` compares both | Gates (forget, input and output for LSTM; update and reset for GRU) solve the vanishing-gradient problem of a plain RNN. GRU is smaller. |
| `train.py` → `clip_grad_norm_` | Gradient clipping | It stops "exploding gradients", a known RNN problem. |

## 12 NLP Intro
| Where | What it does | What to say |
|---|---|---|
| `text_codec.edit_distance` | Levenshtein distance | The fewest insert, delete and replace steps between two texts. |
| `text_codec.cer / wer` | Character and word error rate | We use these instead of accuracy because the output is text, not one class. |
| `memory.py` | Correction memory | It learns word fixes from you (`helo → hello`) and also fixes words that are 1 letter away. This is a simple dictionary-based post-correction. |

## 12.2 Tokenization
| Where | What it does | What to say |
|---|---|---|
| `config.CHARSET`, `text_codec.encode/decode` | **Character-level tokenizer** (81 characters + 1 "blank") | Handwriting is read letter by letter, so the tokens are characters, not words or BPE pieces. There are no unknown words. |
| `text_codec.ctc_greedy_decode` | CTC decoding | Merge repeated letters, then drop the "blank" token: `hh-e-ll-l-oo → hello`. |

## Not in the lectures (be ready to explain)
- **CTC loss** (`train.py`): we only know the text of a line, not where each letter is in the image. CTC adds up the probability of every way the slices could spell the text, so the model learns the alignment by itself.
- **Fine-tuning / transfer learning** (`finetune.py`): we start from the trained model and train a little more on your lines with a small learning rate. Half of each batch is computer-made lines, so it doesn't forget what it already knew.

## Likely questions
1. **Why a CNN plus an RNN, not just a CNN?** A CNN alone sees small patches; it doesn't know the order. The RNN reads the slices in order, like reading.
2. **Why not train on real handwriting from the start?** Big English handwriting datasets need registration or a licence. So we start from fonts and then learn the user's own handwriting in Train mode.
3. **What happens when I type a correction?** Three things: (1) the line image and the correct text are saved, (2) the wrong→right word pairs go into the memory, (3) the model trains for 40 steps on your lines.
4. **What is the "blank" in CTC?** A special token meaning "no new letter here". It also separates double letters ("ll").
5. **How do you measure quality?** With CER and WER on 400 validation lines the model never trained on.
