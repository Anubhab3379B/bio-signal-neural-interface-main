"""
BioSymphony — Phase Predictor
================================
Models disease dynamics as temporal transitions in molecular phase space.

LSTM and Transformer variants are provided. The phase predictor takes a
sequence of multi-omics feature vectors (gene expression + proteomics
summary statistics) and predicts the next phase state label or continuous
trajectory projection.

Scientific basis & assumptions
-------------------------------
- Temporal gene expression dynamics can be modelled as sequential
  prediction problems (Bar-Joseph et al., 2012; Nature Reviews Genetics).
- The Transformer variant follows Vaswani et al. (2017) with causal masking
  for autoregressive prediction.
- Input features are assumed to be log-normalised transcriptomic counts
  (DESeq2 or RPKM-normalised). Raw count input is NOT validated here.
- Phase labels are discrete approximations of attractor basins in the
  underlying ODE system — a known simplification (Huang et al., 2005).

References
----------
- Bar-Joseph Z et al. (2012). Studying and modelling dynamic biological
  processes using time-series gene expression data.
  Nature Reviews Genetics 13: 552-564. https://doi.org/10.1038/nrg3244
- Huang S et al. (2005). Cell fates as high-dimensional attractor states.
  Physical Review Letters 94(12):128701.
- Vaswani A et al. (2017). Attention is All You Need. NeurIPS.
  https://doi.org/10.48550/arXiv.1706.03762

Run standalone (demo):
    python -m src.biosymphony.phase_predictor
"""

import math
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional


# ─────────────────────────────────────────────────────────────────────────────
# LSTM Phase Predictor
# ─────────────────────────────────────────────────────────────────────────────

class LSTMPhasePredictor(nn.Module):
    """
    Bidirectional LSTM for phase-state sequence modelling.

    Input:  (B, T, n_features) — multi-omics time series
    Output: (B, n_phases)       — phase-state logits
    """

    def __init__(self, n_features: int = 64, n_phases: int = 4,
                 hidden: int = 128, n_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=n_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_phases),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)        # (B, T, 2H)
        out = self.norm(out[:, -1])  # last step
        return self.head(out)


# ─────────────────────────────────────────────────────────────────────────────
# Transformer Phase Predictor
# ─────────────────────────────────────────────────────────────────────────────

class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(x + self.pe[:, :x.size(1)])


class TransformerPhasePredictor(nn.Module):
    """
    Transformer encoder for phase-trajectory prediction.

    Uses causal (lower-triangular) attention mask to enforce autoregressive
    treatment — prevents information leakage from future time steps.

    Input:  (B, T, n_features)
    Output: (B, n_phases)
    """

    def __init__(self, n_features: int = 64, n_phases: int = 4,
                 d_model: int = 128, nhead: int = 4, n_layers: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.proj   = nn.Linear(n_features, d_model)
        self.pe     = _PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
            dropout=dropout, activation='gelu', batch_first=True,
            norm_first=True   # Pre-LN for gradient stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers,
                                              enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, n_phases)
        )
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _causal_mask(self, sz: int, device) -> torch.Tensor:
        return torch.triu(torch.ones(sz, sz, device=device) * float('-inf'),
                          diagonal=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x    = self.pe(self.proj(x))
        mask = self._causal_mask(x.size(1), x.device)
        enc  = self.encoder(x, mask=mask)
        return self.head(enc[:, -1])   # CLS = last token

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Phase Predictor System (unified API)
# ─────────────────────────────────────────────────────────────────────────────

class PhasePredictorSystem:
    """
    Training + inference wrapper for both LSTM and Transformer variants.

    Provides scikit-learn-compatible fit() / predict() / predict_proba() API.
    """

    def __init__(self, model_type: str = 'transformer',
                 n_features: int = 64, n_phases: int = 4,
                 n_epochs: int = 50, lr: float = 3e-4, device: str = 'cpu'):
        self.model_type = model_type
        self.n_phases   = n_phases
        self.n_epochs   = n_epochs
        self.device     = device

        if model_type == 'transformer':
            self.model = TransformerPhasePredictor(
                n_features=n_features, n_phases=n_phases).to(device)
        else:
            self.model = LSTMPhasePredictor(
                n_features=n_features, n_phases=n_phases).to(device)

        self.optimizer    = torch.optim.AdamW(self.model.parameters(),
                                               lr=lr, weight_decay=1e-4)
        self.scheduler    = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=n_epochs)
        self.criterion    = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.train_losses: list = []

    def fit(self, X: np.ndarray, y: np.ndarray,
             batch_size: int = 32, verbose: bool = True) -> 'PhasePredictorSystem':
        """
        Train on (X: (N,T,F), y: (N,)) phase-label pairs.
        """
        Xt = torch.FloatTensor(X).to(self.device)
        yt = torch.LongTensor(y).to(self.device)

        for epoch in range(self.n_epochs):
            self.model.train()
            perm  = torch.randperm(len(Xt))
            total_loss = 0.0
            for i in range(0, len(Xt), batch_size):
                xb = Xt[perm[i:i+batch_size]]
                yb = yt[perm[i:i+batch_size]]
                self.optimizer.zero_grad()
                loss = self.criterion(self.model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                total_loss += loss.item()
            self.scheduler.step()
            avg = total_loss / max(len(Xt)//batch_size, 1)
            self.train_losses.append(avg)
            if verbose and (epoch+1) % 10 == 0:
                print(f'  Epoch {epoch+1:3d}/{self.n_epochs}  loss={avg:.4f}')
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.FloatTensor(X).to(self.device))
        return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('=' * 60)
    print('BioSymphony Phase Predictor — Standalone Demo')
    print('=' * 60)
    print('\nASSUMPTIONS: Synthetic gene-expression trajectories used.')
    print('No validated clinical data. Research prototype only.\n')

    torch.manual_seed(42); np.random.seed(42)
    T, F, N, C = 20, 64, 400, 4

    # Simulate 4 cancer phases: normal → pre-malignant → malignant → metastatic
    phase_freqs = [2, 5, 10, 15]
    X = np.zeros((N, T, F), dtype=np.float32)
    y = np.repeat(np.arange(C), N // C)
    for i, label in enumerate(y):
        freq = phase_freqs[label]
        t = np.linspace(0, 1, T)
        X[i] = (0.5 * np.sin(2*np.pi*freq*t[:, None] + np.random.randn(F)*0.3)
                + 0.1 * np.random.randn(T, F))

    for name in ['lstm', 'transformer']:
        print(f'\n--- {name.upper()} ---')
        sys = PhasePredictorSystem(name, n_features=F, n_phases=C,
                                   n_epochs=30, device='cpu')
        sys.fit(X, y, batch_size=32, verbose=True)
        preds = sys.predict(X)
        acc = float(np.mean(preds == y))
        print(f'Train accuracy: {acc:.4f}')
        print(f'Parameters: {sys.model.count_parameters()
                              if hasattr(sys.model, "count_parameters")
                              else sum(p.numel() for p in sys.model.parameters()):,}')

    print('\n' + '='*60)
    print('Phase Predictor demo COMPLETE')
    print('(Results are for synthetic data only — not clinically validated)')
    print('='*60)
