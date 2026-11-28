"""The on-device audio -> blendshape network.

log-mel [B, 64, T] at 100 fps
  -> per-band normalisation (fixed buffers from the training set)
  -> pad 8 frames of normalised zeros on each side (= "neutral" input)
  -> conv1d k5            (64 -> C)   GELU   (valid)
  -> conv1d k5 stride 2   (C -> C)    GELU   (valid; now 50 fps)
  -> conv1d k3 dilation 2 (C -> C)    GELU + residual (valid)
  -> GRU (C -> H), causal
  -> linear (H -> 52)
=> ARKit-52 weights [B, T', 52] at 50 fps, T' = (T - 1) // 2 + 1.

The conv stack sees 8 feature frames (80 ms) of look-ahead plus half an
analysis window (12.5 ms); the GRU is causal. Because the only padding is at
the input, a chunked streaming step (`StreamStep`: window = chunk + 8 context
frames each side, padded positions masked to zero, GRU state carried across
chunks) computes exactly the same outputs as the offline network.
With C = H = 128 the model has ~0.28M parameters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_MELS = 64
N_OUT = 52
CONTEXT = 8  # feature frames of left/right context needed by the conv stack


class A2FNet(nn.Module):
    def __init__(self, n_mels=N_MELS, channels=128, hidden=128, n_out=N_OUT):
        super().__init__()
        self.register_buffer("mel_mean", torch.zeros(1, n_mels, 1))
        self.register_buffer("mel_std", torch.ones(1, n_mels, 1))
        self.c1 = nn.Conv1d(n_mels, channels, 5)
        self.c2 = nn.Conv1d(channels, channels, 5, stride=2)
        self.c3 = nn.Conv1d(channels, channels, 3, dilation=2)
        self.gru = nn.GRU(channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_out)

    def normalise(self, mel):
        return (mel - self.mel_mean) / self.mel_std

    def conv_features(self, x):
        """x: normalised features with CONTEXT frames of padding on each side."""
        h = F.gelu(self.c1(x))
        h = F.gelu(self.c2(h))
        return F.gelu(self.c3(h)) + h[:, :, 2:-2]

    def forward(self, mel):
        x = F.pad(self.normalise(mel), (CONTEXT, CONTEXT))
        y, _ = self.gru(self.conv_features(x).transpose(1, 2))
        return self.head(y)


class StreamStep(nn.Module):
    """One streaming step producing K output frames (2K feature frames).

    mel:   [1, 64, 2K + 16] raw log-mel window: feature frames
           [2*j0 - 8, 2*j0 + 2K + 8) for output frames j0 .. j0+K-1
    valid: [1, 1, 2K + 16] 1 for real frames, 0 for frames before the start
           or after the end of the stream (they become normalised zeros)
    h:     [1, 1, H] GRU state after output frame j0 - 1 (zeros at the start)
    returns (blendshapes [1, K, 52], new GRU state [1, 1, H])
    """

    def __init__(self, net: A2FNet):
        super().__init__()
        self.net = net

    def forward(self, mel, valid, h):
        x = self.net.normalise(mel) * valid
        y, hn = self.net.gru(self.net.conv_features(x).transpose(1, 2), h)
        return self.net.head(y), hn


def out_frames(t: int) -> int:
    return (t - 1) // 2 + 1


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
