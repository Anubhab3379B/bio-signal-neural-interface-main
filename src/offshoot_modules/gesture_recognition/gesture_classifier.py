"""
EMG Gesture Recognition System
================================

Standalone + integrative module for classifying hand gestures from EMG signals.

Gesture Classes (8 total)
--------------------------
  0: REST     — no gesture, baseline muscle activity
  1: OPEN     — hand fully open
  2: CLOSE    — hand fully closed / fist
  3: PINCH    — thumb + index finger pinch
  4: POINT    — index finger extended
  5: THUMBUP  — thumb raised
  6: WAVE     — lateral wrist wave
  7: PRONATE  — forearm rotation (palm down)

Architecture
------------
  Multi-class classifier using a compact CNN + LSTM hybrid trained on
  sliding EMG windows. Includes a quick auto-calibration routine (5 samples
  per class) for new-user personalisation.

Applications (standalone project)
-----------------------------------
  • Wearable gesture-control wristband
  • Sign-language recognition prototype
  • Robot / drone control via arm gestures
  • Accessibility input device (mouse replacement)
  • VR controller alternative

Run standalone
--------------
    python -m src.offshoot_modules.gesture_recognition.gesture_classifier
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

GESTURE_NAMES = {
    0: 'REST', 1: 'OPEN', 2: 'CLOSE', 3: 'PINCH',
    4: 'POINT', 5: 'THUMBUP', 6: 'WAVE', 7: 'PRONATE'
}
N_GESTURES = len(GESTURE_NAMES)


# ─────────────────────────────────────────────────────────────────────────────
# Compact CNN-LSTM Gesture Classifier
# ─────────────────────────────────────────────────────────────────────────────

class GestureNet(nn.Module):
    """
    Compact CNN-LSTM for gesture classification.

    Input : (B, win_len, n_channels) — EMG window per sample
    Output: (B, n_classes) logits

    The CNN extracts local temporal muscle-activation patterns; the LSTM
    captures their sequential ordering across the window.
    """

    def __init__(self, n_channels: int = 8, win_len: int = 200,
                 n_classes: int = 8):
        super().__init__()
        self.n_channels = n_channels
        self.win_len = win_len

        # ── CNN feature extractor ─────────────────────────────────────────
        # Expects (B, C, T)
        self.cnn = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.GELU(),
            nn.MaxPool1d(2),                                      # T → T/2
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.MaxPool1d(2),                                      # T → T/4
        )
        cnn_out_len = win_len // 4

        # ── LSTM sequence summariser ──────────────────────────────────────
        self.lstm = nn.LSTM(input_size=64, hidden_size=64,
                             num_layers=1, batch_first=True,
                             bidirectional=True)

        # ── Classification head ───────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Linear(128, 64),   # 64*2 (bidirectional)
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C)"""
        # CNN expects (B, C, T)
        x = x.permute(0, 2, 1)
        x = self.cnn(x)               # (B, 64, T/4)
        x = x.permute(0, 2, 1)       # (B, T/4, 64) for LSTM
        _, (h, _) = self.lstm(x)
        # h: (2, B, 64) → concat both directions
        h = torch.cat([h[0], h[1]], dim=1)   # (B, 128)
        return self.head(h)


# ─────────────────────────────────────────────────────────────────────────────
# Gesture Recognition System
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GestureResult:
    gesture_id: int
    gesture_name: str
    confidence: float
    all_probabilities: Dict[str, float]
    is_confident: bool       # True if confidence > threshold


class GestureRecognitionSystem:
    """
    End-to-end gesture recognition: training, calibration, real-time inference.

    Parameters
    ----------
    n_channels         : Number of EMG electrode channels.
    window_size        : Number of samples per classification window.
    sampling_rate      : EMG sampling rate in Hz.
    confidence_threshold: Minimum softmax probability to call a gesture.
    """

    def __init__(self,
                 n_channels: int = 8,
                 window_size: int = 200,
                 sampling_rate: float = 1000.0,
                 confidence_threshold: float = 0.60):
        self.n_channels = n_channels
        self.window_size = window_size
        self.fs = sampling_rate
        self.threshold = confidence_threshold
        self.n_classes = N_GESTURES

        self.model = GestureNet(n_channels, window_size, N_GESTURES)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-3,
                                      weight_decay=1e-4)
        self.criterion = nn.CrossEntropyLoss()

        # Sliding window buffer for real-time inference
        self._window_buf: deque = deque(maxlen=window_size)
        self.prediction_history: List[GestureResult] = []

        # User calibration data
        self._calib_X: List[np.ndarray] = []
        self._calib_y: List[int] = []

    # ── Training ──────────────────────────────────────────────────────────

    def train(self, X: np.ndarray, y: np.ndarray,
              epochs: int = 30, batch_size: int = 32) -> List[float]:
        """
        Train on labelled EMG data.

        Parameters
        ----------
        X : (N, window_size, n_channels)
        y : (N,) integer gesture labels
        """
        self.model.train()
        X_t = torch.FloatTensor(X)
        y_t = torch.LongTensor(y)
        losses = []

        for epoch in range(epochs):
            perm = torch.randperm(len(X_t))
            epoch_loss, n_b = 0.0, 0
            for i in range(0, len(X_t), batch_size):
                xb = X_t[perm[i:i+batch_size]]
                yb = y_t[perm[i:i+batch_size]]
                if len(xb) < 2:
                    continue
                self.optimizer.zero_grad()
                loss = self.criterion(self.model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                epoch_loss += loss.item(); n_b += 1
            losses.append(epoch_loss / max(n_b, 1))
        return losses

    # ── Quick Calibration ────────────────────────────────────────────────

    def calibrate(self, gesture_id: int, emg_window: np.ndarray) -> None:
        """
        Add one calibration sample for a gesture.

        Call this n_samples_per_class times per gesture, then call
        finish_calibration() to fine-tune the model.
        """
        self._calib_X.append(emg_window)
        self._calib_y.append(gesture_id)

    def finish_calibration(self, epochs: int = 20) -> float:
        """Fine-tune on calibration data and return final loss."""
        if not self._calib_X:
            return 0.0
        X = np.stack(self._calib_X)
        y = np.array(self._calib_y)
        losses = self.train(X, y, epochs=epochs, batch_size=max(2, len(X)//2))
        self._calib_X.clear(); self._calib_y.clear()
        return losses[-1]

    # ── Inference ────────────────────────────────────────────────────────

    def predict_window(self, window: np.ndarray) -> GestureResult:
        """
        Classify a single EMG window.

        Parameters
        ----------
        window : (window_size, n_channels)
        """
        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(window).unsqueeze(0)   # (1, T, C)
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0].numpy()

        best_id = int(np.argmax(probs))
        confidence = float(probs[best_id])

        result = GestureResult(
            gesture_id=best_id,
            gesture_name=GESTURE_NAMES[best_id],
            confidence=confidence,
            all_probabilities={GESTURE_NAMES[i]: float(probs[i])
                                for i in range(N_GESTURES)},
            is_confident=(confidence >= self.threshold),
        )
        self.prediction_history.append(result)
        return result

    def push_sample(self, sample: np.ndarray) -> Optional[GestureResult]:
        """
        Push one new EMG sample (n_channels,) into the sliding window.

        Returns a GestureResult whenever the window is full, else None.
        """
        self._window_buf.append(sample)
        if len(self._window_buf) == self.window_size:
            window = np.array(self._window_buf, dtype=np.float32)
            return self.predict_window(window)
        return None

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute classification accuracy on a held-out set."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.FloatTensor(X))
            preds = logits.argmax(dim=1).numpy()
        return float(np.mean(preds == y))


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic EMG Gesture Data Generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_gesture_data(n_samples_per_class: int = 50,
                           window_size: int = 200,
                           n_channels: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic multi-channel EMG data for all 8 gesture classes.

    Each gesture has a characteristic dominant muscle group (channels).
    """
    X_list, y_list = [], []
    t = np.linspace(0, window_size / 1000.0, window_size)

    # Each gesture activates different channel combinations
    activation_profiles = {
        0: [0.1] * n_channels,                                    # REST
        1: [0.8, 0.2, 0.8, 0.2, 0.1, 0.1, 0.1, 0.1],            # OPEN
        2: [0.2, 0.9, 0.2, 0.9, 0.1, 0.1, 0.1, 0.1],            # CLOSE
        3: [0.7, 0.7, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1],            # PINCH
        4: [0.9, 0.1, 0.1, 0.1, 0.1, 0.8, 0.1, 0.1],            # POINT
        5: [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.3],            # THUMBUP
        6: [0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1],            # WAVE
        7: [0.3, 0.3, 0.3, 0.3, 0.7, 0.7, 0.1, 0.1],            # PRONATE
    }

    for g in range(N_GESTURES):
        profile = activation_profiles[g][:n_channels]
        freq = 5.0 + g * 2.5   # Class-specific dominant frequency
        for _ in range(n_samples_per_class):
            sample = np.zeros((window_size, n_channels), dtype=np.float32)
            for ch in range(n_channels):
                amp = profile[ch] + 0.05 * np.random.randn()
                sample[:, ch] = (amp * np.sin(2 * np.pi * freq * t)
                                  + 0.05 * np.random.randn(window_size))
            X_list.append(sample)
            y_list.append(g)

    X = np.array(X_list)
    y = np.array(y_list)
    perm = np.random.permutation(len(X))
    return X[perm], y[perm]


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('=' * 60)
    print('EMG Gesture Recognition System — Standalone Demo')
    print('=' * 60)

    np.random.seed(42); torch.manual_seed(42)
    WIN, CH = 200, 8

    print('\n[1] Generating synthetic gesture data ...')
    X, y = generate_gesture_data(n_samples_per_class=60, window_size=WIN,
                                  n_channels=CH)
    split = int(0.8 * len(X))
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]
    print(f'    Train: {X_tr.shape}   Test: {X_te.shape}')
    print(f'    Classes: {[GESTURE_NAMES[i] for i in range(N_GESTURES)]}')

    print('\n[2] Training model (20 epochs) ...')
    sys = GestureRecognitionSystem(n_channels=CH, window_size=WIN)
    losses = sys.train(X_tr, y_tr, epochs=20, batch_size=32)
    print(f'    Final training loss: {losses[-1]:.4f}')

    print('\n[3] Evaluating ...')
    acc = sys.accuracy(X_te, y_te)
    print(f'    Test accuracy: {acc:.2%}')

    print('\n[4] Single-window inference ...')
    result = sys.predict_window(X_te[0])
    print(f'    Predicted: {result.gesture_name} '
          f'(confidence={result.confidence:.2%})')
    print(f'    True label: {GESTURE_NAMES[y_te[0]]}')
    print(f'    Confident: {result.is_confident}')

    print('\n[5] Simulating real-time stream (sliding window) ...')
    count = 0
    for frame_idx in range(500):
        sample = X_te[0, frame_idx % WIN, :]   # Recycle test sample
        res = sys.push_sample(sample)
        if res is not None:
            count += 1
    print(f'    Processed 500 frames → {count} classification(s) produced')

    print('\n[6] Quick calibration (5 samples per class) ...')
    for g in range(N_GESTURES):
        for s in range(5):
            idx = np.where(y_tr == g)[0][s]
            sys.calibrate(g, X_tr[idx])
    final_calib_loss = sys.finish_calibration(epochs=10)
    print(f'    Calibration complete. Final loss: {final_calib_loss:.4f}')
    post_acc = sys.accuracy(X_te, y_te)
    print(f'    Post-calibration accuracy: {post_acc:.2%}')

    print('\n' + '=' * 60)
    print('Gesture recognition demo COMPLETE')
    print('=' * 60)
