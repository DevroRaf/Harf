"""The Harf model: a CRNN = CNN + RNN, trained with CTC loss.

   line image (1 x 32 x W)
        |   CNN  (LECTURE 9.1)  - finds letter strokes, curves, loops
        v
   feature map (128 x 1 x W/4)   - one feature vector per narrow vertical slice
        |   read left -> right as a SEQUENCE
        v
   Bidirectional LSTM / GRU (LECTURE 11.1) - each slice also "sees" its
        |                                    neighbours on both sides
        v
   Linear layer -> a score for every character + "blank", for every slice
        |
   CTC (see text_codec.ctc_greedy_decode) turns slice guesses into text.

LECTURE 9.2 Lightweight CNN -> backbone="light" swaps normal 3x3 convolutions
    for DEPTHWISE-SEPARABLE ones (the MobileNet idea): fewer weights, faster on
    a laptop CPU. run_experiments.py compares both.
"""
import torch
import torch.nn as nn

from text_codec import NUM_CLASSES


# ------------------------------------------------------------------ CNN blocks
# LECTURE 9.1: convolution -> batch normalization -> ReLU activation
def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


# LECTURE 9.2: depthwise-separable convolution
#   depthwise: one 3x3 filter PER input channel (looks at space only)
#   pointwise: 1x1 convolution that mixes channels
#   weights: 9*c_in + c_in*c_out   instead of   9*c_in*c_out
def dw_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_in, 3, padding=1, groups=c_in, bias=False),
        nn.BatchNorm2d(c_in), nn.ReLU(inplace=True),
        nn.Conv2d(c_in, c_out, 1, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class CRNN(nn.Module):
    def __init__(self, backbone="std", rnn="lstm", hidden=128):
        super().__init__()
        block = conv_block if backbone == "std" else dw_block
        # LECTURE 9.1: POOLING shrinks the image. We shrink the height a lot
        # (32 -> 2) but the width only by 4, because the width is the
        # reading direction and we need many slices for long words.
        # (Channel counts are kept small so training is quick on a laptop CPU.)
        self.cnn = nn.Sequential(
            conv_block(1, 16), nn.MaxPool2d(2, 2),            # 32 x W  -> 16 x W/2
            block(16, 32), nn.MaxPool2d(2, 2),                # 16      -> 8  x W/4
            block(32, 64), block(64, 64), nn.MaxPool2d((2, 1)),      # 8 -> 4
            block(64, 128), nn.MaxPool2d((2, 1)),             # 4 -> 2
            block(128, 128),
        )
        # LECTURE 11.1: recurrent layer. bidirectional=True reads the slices
        # left->right AND right->left; LSTM/GRU gates fix the vanishing-gradient
        # problem of a plain RNN.
        RNN = nn.LSTM if rnn == "lstm" else nn.GRU
        self.rnn = RNN(128, hidden, num_layers=2, bidirectional=True,
                       batch_first=True, dropout=0.2)
        self.fc = nn.Linear(2 * hidden, NUM_CLASSES)
        self.config = {"backbone": backbone, "rnn": rnn, "hidden": hidden}

    def forward(self, x):                       # x: (B, 1, 32, W)
        f = self.cnn(x)                         # (B, 128, 2, W/4)
        f = f.mean(dim=2)                       # average the 2 rows -> (B, 128, W/4)
        f = f.permute(0, 2, 1)                  # (B, T=W/4, 128)  a sequence!
        f, _ = self.rnn(f)                      # (B, T, 2*hidden)
        return self.fc(f)                       # (B, T, NUM_CLASSES) scores


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def save_model(model, path, extra=None):
    torch.save({"config": model.config, "state": model.state_dict(), "extra": extra or {}}, path)


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = CRNN(**ckpt["config"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt.get("extra", {})


if __name__ == "__main__":
    for bb in ("std", "light"):
        for r in ("lstm", "gru"):
            m = CRNN(bb, r)
            out = m(torch.zeros(2, 1, 32, 200))
            print(f"{bb:5s} {r:4s} params={count_params(m):,}  output={tuple(out.shape)}")
