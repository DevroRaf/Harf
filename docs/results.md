# Experiment results

All models trained for 800 steps (batch 32) on computer-made practice lines,
then tested on the same 400 validation lines they never saw. Lower error is better.

| CNN part | Memory part | Weights | Char. error (CER) | Word error (WER) | Lines 100% right | ms per line |
|---|---|---|---|---|---|---|
| Standard CNN | LSTM | 962,626 | 37.4% | 80.5% | 6% | 5.0 |
| Standard CNN | GRU | 797,762 | 12.7% | 37.2% | 42% | 8.7 |
| Lightweight CNN (depthwise) | LSTM | 716,114 | 78.5% | 99.8% | 0% | 5.9 |
| Lightweight CNN (depthwise) | GRU | 551,250 | 28.2% | 68.0% | 13% | 9.9 |

**Chosen:** Standard CNN + GRU (lowest character error).

**Final model** (4000 steps): CER 2.0%, WER 8.0%, lines 100% right 83%, 52.3 minutes of training.

Note: these numbers are on computer-made (font) handwriting. Real handwriting from
the camera is harder; that is why the app has a "Train data" mode.