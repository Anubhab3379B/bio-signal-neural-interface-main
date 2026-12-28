"""
Transformer-Based Intent Classifier for Bio-Signals
=====================================================

Implements a Transformer encoder with multi-head self-attention for
temporal pattern recognition in bio-signal sequences (EMG, EEG, etc.).

Key advantages over LSTM/CNN baselines:
  • Captures long-range temporal dependencies in O(1) layers
  • Parallel computation across the entire sequence (no sequential bottleneck)
  • Attention weights provide built-in interpretability
  • State-of-the-art accuracy on sequence classification benchmarks

Architecture
------------
    Input (B, T, C) ──► PositionalEncoding ──► N × TransformerEncoderLayer
                    ──► Global Average Pool ──► MLP Head ──► Logits (B, num_classes)

where B = batch, T = time-steps, C = channels/features.

Usage (plug into existing IntentInferenceSystem)
------------------------------------------------
    from src.intent_inference.transformer_classifier import BioSignalTransformer
    model = BioSignalTransformer(seq_len=100, n_features=15, num_classes=5)
    logits = model(x)   # x: (B, T, C) tensor

Standalone demo
---------------
    python -m src.intent_inference.transformer_classifier
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Optional, Tuple, Dict, List


# ─────────────────────────────────────────────────────────────────────────────
# Positional Encoding
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding (Vaswani et al., 2017).

    Adds a unique positional signature to each time-step so the Transformer
    can leverage temporal order (it has no built-in notion of sequence order).

    Shape: (B, T, d_model) → (B, T, d_model)
    """

    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Build the sinusoidal encoding table — shape (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # div_term scales frequencies geometrically across embedding dimensions
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)  # Even dimensions: sine
        pe[:, 1::2] = torch.cos(position * div_term)  # Odd  dimensions: cosine

        # Register as buffer (not a parameter — won't be updated by optimizer)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, T, d_model)

        Returns
        -------
        Tensor of same shape with positional encoding added.
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────────────────────────────────────
# Bio-Signal Transformer
# ─────────────────────────────────────────────────────────────────────────────

class BioSignalTransformer(nn.Module):
    """
    Transformer encoder for multi-class intent classification.

    Parameters
    ----------
    seq_len     : Number of time steps in each input window.
    n_features  : Number of input channels / features per time step.
    num_classes : Number of output intent classes.
    d_model     : Internal embedding dimension (must be divisible by nhead).
    nhead       : Number of attention heads.
    num_layers  : Number of stacked TransformerEncoderLayers.
    dim_ff      : Feed-forward expansion dimension inside each layer.
    dropout     : Dropout rate.
    """

    def __init__(self,
                 seq_len: int = 100,
                 n_features: int = 15,
                 num_classes: int = 5,
                 d_model: int = 64,
                 nhead: int = 4,
                 num_layers: int = 3,
                 dim_ff: int = 128,
                 dropout: float = 0.1):
        super().__init__()

        self.seq_len = seq_len
        self.n_features = n_features
        self.num_classes = num_classes
        self.d_model = d_model

        # ── Input projection ──────────────────────────────────────────────
        # Project raw features to d_model embedding space
        self.input_proj = nn.Linear(n_features, d_model)

        # ── Positional encoding ───────────────────────────────────────────
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len + 64,
                                           dropout=dropout)

        # ── Transformer encoder stack ─────────────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,   # (B, T, d_model) — not (T, B, d_model)
            norm_first=True,    # Pre-LN for better training stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                              num_layers=num_layers,
                                              norm=nn.LayerNorm(d_model))

        # ── Classification head ───────────────────────────────────────────
        self.pool = nn.AdaptiveAvgPool1d(1)   # Global average over time axis
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

        # Weight initialisation
        self._init_weights()

    def _init_weights(self):
        """Xavier uniform for linear layers; zeros for biases."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, T, C) — batch, time-steps, input features

        Returns
        -------
        logits : (B, num_classes)
        """
        # 1. Project to embedding dimension
        x = self.input_proj(x)             # (B, T, d_model)

        # 2. Add positional encoding
        x = self.pos_enc(x)                # (B, T, d_model)

        # 3. Transformer encoder self-attention
        x = self.encoder(x)                # (B, T, d_model)

        # 4. Global average pool over time dimension
        #    AdaptiveAvgPool1d expects (B, C, L) → transpose
        x = x.permute(0, 2, 1)            # (B, d_model, T)
        x = self.pool(x).squeeze(-1)       # (B, d_model)

        # 5. Classification
        logits = self.classifier(x)        # (B, num_classes)
        return logits

    def get_attention_weights(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract attention weights from each encoder layer for interpretability.

        Parameters
        ----------
        x : (B, T, C)

        Returns
        -------
        List of attention weight tensors, one per layer, each (B, nhead, T, T).
        """
        x_proj = self.pos_enc(self.input_proj(x))
        att_weights = []

        # Manually traverse encoder layers to capture attention
        for layer in self.encoder.layers:
            # layer.self_attn returns (attn_output, attn_weights)
            with torch.no_grad():
                _, attn_w = layer.self_attn(
                    x_proj, x_proj, x_proj,
                    need_weights=True, average_attn_weights=False
                )
            att_weights.append(attn_w)
            x_proj = layer(x_proj)

        return att_weights

    def count_parameters(self) -> int:
        """Return total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# TransformerIntentSystem — drop-in replacement wrapping training + inference
# ─────────────────────────────────────────────────────────────────────────────

class TransformerIntentSystem:
    """
    Training + inference wrapper around BioSignalTransformer.

    Compatible API with the existing `IntentInferenceSystem` in classifier.py.

    Parameters
    ----------
    seq_len     : Sequence (window) length in time steps.
    n_features  : Number of feature channels.
    num_classes : Number of intent classes.
    lr          : Adam learning rate.
    device      : 'cpu' or 'cuda'.
    """

    def __init__(self,
                 seq_len: int = 100,
                 n_features: int = 15,
                 num_classes: int = 5,
                 lr: float = 3e-4,
                 device: str = 'cpu'):
        self.device = torch.device(device)
        self.model = BioSignalTransformer(
            seq_len=seq_len,
            n_features=n_features,
            num_classes=num_classes,
        ).to(self.device)

        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr,
                                      weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50, eta_min=1e-5
        )
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

        self.train_losses: List[float] = []
        self.val_accuracies: List[float] = []

    # ── Train ────────────────────────────────────────────────────────────

    def train_epoch(self, X: np.ndarray, y: np.ndarray,
                    batch_size: int = 32) -> float:
        """
        Train for one epoch.

        Parameters
        ----------
        X : (N, T, C) float32 array
        y : (N,)      int64 labels
        """
        self.model.train()
        X_t = torch.FloatTensor(X).to(self.device)
        y_t = torch.LongTensor(y).to(self.device)

        perm = torch.randperm(len(X_t))
        X_t, y_t = X_t[perm], y_t[perm]

        total_loss, n_batches = 0.0, 0
        for i in range(0, len(X_t), batch_size):
            xb = X_t[i:i + batch_size]
            yb = y_t[i:i + batch_size]
            if len(xb) < 2:
                continue

            self.optimizer.zero_grad()
            logits = self.model(xb)
            loss = self.criterion(logits, yb)
            loss.backward()
            # Gradient clipping prevents exploding gradients in deep Transformers
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        self.train_losses.append(avg_loss)
        self.scheduler.step()
        return avg_loss

    # ── Predict ──────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class indices, shape (N,)."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            logits = self.model(X_t)
            return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities, shape (N, num_classes)."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            logits = self.model(X_t)
            return torch.softmax(logits, dim=1).cpu().numpy()

    # ── Evaluate ─────────────────────────────────────────────────────────

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Return accuracy and per-class accuracy dict."""
        preds = self.predict(X)
        accuracy = float(np.mean(preds == y))
        self.val_accuracies.append(accuracy)

        unique = np.unique(y)
        per_class = {}
        for c in unique:
            mask = (y == c)
            per_class[int(c)] = float(np.mean(preds[mask] == c))

        return {
            'accuracy': accuracy,
            'per_class_accuracy': per_class,
            'num_samples': len(y),
            'num_classes': len(unique),
        }

    # ── Save / Load ───────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save({'model': self.model.state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'train_losses': self.train_losses}, path)
        print(f'Saved TransformerIntentSystem to {path}')

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.train_losses = ckpt.get('train_losses', [])
        print(f'Loaded TransformerIntentSystem from {path}')


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import time as _time
    print('=' * 60)
    print('Transformer Intent Classifier — Standalone Demo')
    print('=' * 60)

    torch.manual_seed(42)
    np.random.seed(42)

    SEQ, FEAT, CLASSES, N = 100, 15, 5, 400

    # Generate class-discriminative synthetic data
    def _make_data(n, seq, feat, n_cls):
        X = np.zeros((n, seq, feat), dtype=np.float32)
        y = np.random.randint(0, n_cls, n)
        t = np.linspace(0, 1, seq)
        for i in range(n):
            freq = 5.0 + y[i] * 2.0
            for f in range(feat):
                X[i, :, f] = (0.5 + y[i] * 0.1) * np.sin(
                    2 * np.pi * (freq + f * 0.5) * t
                ) + 0.1 * np.random.randn(seq)
        return X, y

    print('\n[1] Generating data ...')
    X_train, y_train = _make_data(N, SEQ, FEAT, CLASSES)
    X_test,  y_test  = _make_data(100, SEQ, FEAT, CLASSES)
    print(f'    Train: {X_train.shape}  Test: {X_test.shape}')

    print('\n[2] Building model ...')
    sys = TransformerIntentSystem(seq_len=SEQ, n_features=FEAT,
                                   num_classes=CLASSES, lr=3e-4)
    print(f'    Parameters: {sys.model.count_parameters():,}')

    print('\n[3] Training (10 epochs) ...')
    for ep in range(10):
        loss = sys.train_epoch(X_train, y_train, batch_size=32)
        if (ep + 1) % 2 == 0:
            print(f'    Epoch {ep+1:2d}/10  loss={loss:.4f}')

    print('\n[4] Evaluation ...')
    metrics = sys.evaluate(X_test, y_test)
    print(f'    Test accuracy: {metrics["accuracy"]:.2%}')
    print(f'    Per-class: {metrics["per_class_accuracy"]}')

    print('\n[5] Single-sample inference latency ...')
    x_single = torch.FloatTensor(X_test[:1])
    sys.model.eval()
    # Warmup
    for _ in range(5):
        with torch.no_grad():
            sys.model(x_single)
    # Measure
    t0 = _time.perf_counter()
    for _ in range(100):
        with torch.no_grad():
            sys.model(x_single)
    lat_ms = (_time.perf_counter() - t0) / 100 * 1000
    print(f'    Mean inference latency: {lat_ms:.3f} ms')

    print('\n[6] Attention weight extraction ...')
    att = sys.model.get_attention_weights(x_single)
    print(f'    {len(att)} layers, layer-0 shape: {att[0].shape}')

    print('\n' + '=' * 60)
    print('Transformer classifier demo COMPLETE')
    print('=' * 60)
