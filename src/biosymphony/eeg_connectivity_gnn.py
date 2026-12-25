"""
EEG Electrode Connectivity GNN
================================
A graph neural network that treats the EEG electrode cap as a spatial graph:
each electrode is a node, and edges encode physical proximity and functional
coherence between recording sites.

Why a Graph over EEG Channels?
--------------------------------
Standard EEG classifiers flatten the channel dimension, discarding spatial
topology. The brain's functional organisation is inherently non-Euclidean:
motor cortex activity drives hand control, while frontal electrodes capture
cognitive context. A GNN can exploit this spatial structure:

  - Short-range edges: adjacent electrodes (volume conduction)
  - Long-range edges: cortico-cortical coherence (set from data or anatomy)

This module can replace the flat-channel EEG feature extraction used by
the neurofeedback engine and intent classifier, providing richer 64-d
spatial embeddings per time window.

EEG Electrode Layouts Supported
---------------------------------
  'mini'  : 8 electrodes (OpenBCI Cyton, most portable setups)
  '10-20' : 19 standard positions (clinical/research standard)
  'dense' : 64 channels (BCI Competition IV layout)

Architecture
-------------
  Raw EEG window (T×C) → per-channel temporal features (F) [using 1-D CNN]
      → GCN message passing (2 layers, spatial coherence)
      → Global mean pooling → EEG spatial embedding (d_model)

References
----------
- Kipf TN & Welling M (2017). Semi-supervised classification with graph
  convolutional networks. ICLR 2017.
  https://doi.org/10.48550/arXiv.1609.02907
- Lawhern VJ et al. (2018). EEGNet: A compact CNN for EEG-based BCIs.
  J Neural Eng 15(5):056013. https://doi.org/10.1088/1741-2552/aace8c
- Schirrmeister RT et al. (2017). Deep learning with convolutional NNs
  for EEG decoding. Human Brain Mapping 38(11): 5391-5420.

Run standalone:
    python -m src.biosymphony.eeg_connectivity_gnn
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Electrode adjacency matrices (physical layouts)
# ─────────────────────────────────────────────────────────────────────────────

# 8-electrode mini layout adjacency (ring topology + cross connections)
_ADJ_8 = np.array([
    [0,1,1,0,0,0,0,1],
    [1,0,1,1,0,0,0,0],
    [1,1,0,1,1,0,0,0],
    [0,1,1,0,1,1,0,0],
    [0,0,1,1,0,1,1,0],
    [0,0,0,1,1,0,1,1],
    [0,0,0,0,1,1,0,1],
    [1,0,0,0,0,1,1,0],
], dtype=np.float32)

def build_adjacency(n_channels: int, layout: str = 'mini',
                    coherence: Optional[np.ndarray] = None) -> torch.Tensor:
    """
    Build normalised adjacency matrix for GNN.

    Parameters
    ----------
    n_channels : Number of EEG channels
    layout     : 'mini' | 'ring' | 'full'
    coherence  : Optional (C, C) functional coherence matrix from data.
                 If provided, added to structural adjacency.

    Returns torch.FloatTensor of shape (C, C), row-normalised.
    """
    if layout == 'mini' and n_channels == 8:
        A = _ADJ_8.copy()
    elif layout == 'ring':
        A = np.eye(n_channels, k=1) + np.eye(n_channels, k=-1)
        A[0, n_channels-1] = A[n_channels-1, 0] = 1
        A = A.astype(np.float32)
    else:   # 'full' — gaussian distance kernel on equally spaced positions
        pos = np.linspace(0, 1, n_channels)[:, None]  # (C, 1) 1-D layout
        dist = np.abs(pos - pos.T)
        A = np.exp(-dist**2 / (2 * 0.15**2)).astype(np.float32)
        np.fill_diagonal(A, 0)

    if coherence is not None:
        A = A + 0.5 * coherence.astype(np.float32)

    # Add self-loops + normalise: D^{-1/2} A D^{-1/2}
    A += np.eye(n_channels)
    D = A.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / (np.sqrt(D) + 1e-8))
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt
    return torch.FloatTensor(A_hat)


# ─────────────────────────────────────────────────────────────────────────────
# Per-channel temporal encoder (1-D CNN, EEGNet-inspired)
# ─────────────────────────────────────────────────────────────────────────────

class ChannelTemporalEncoder(nn.Module):
    """
    Applies a shared temporal 1-D CNN to each EEG channel independently,
    producing a fixed-length feature vector per channel.

    Inspired by the depthwise temporal convolution in EEGNet
    (Lawhern et al., 2018).

    Input:  (B, C, T)   — batch × channels × time-samples
    Output: (B, C, F)   — batch × channels × feature-dim
    """

    def __init__(self, T: int, F: int = 32, kernel_sizes=(25, 8, 4)):
        super().__init__()
        self.temporal_conv = nn.Sequential(
            # Temporal convolution (filter length ~ 0.1s at 250 Hz)
            nn.Conv1d(1, F//2, kernel_size=kernel_sizes[0],
                      padding=kernel_sizes[0]//2, bias=False),
            nn.BatchNorm1d(F//2), nn.ELU(),
            nn.AvgPool1d(kernel_size=4),
            nn.Conv1d(F//2, F, kernel_size=kernel_sizes[1],
                      padding=kernel_sizes[1]//2, bias=False),
            nn.BatchNorm1d(F), nn.ELU(),
            nn.AvgPool1d(kernel_size=4),
            nn.Conv1d(F, F, kernel_size=kernel_sizes[2],
                      padding=kernel_sizes[2]//2, bias=False),
            nn.BatchNorm1d(F), nn.ELU(),
        )
        # Compute output length
        dummy = torch.zeros(1, 1, T)
        out_len = self.temporal_conv(dummy).shape[-1]
        self.pool = nn.AdaptiveAvgPool1d(1)   # global average → (B, F, 1)
        self.F = F

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T) → (B, C, F)"""
        B, C, T = x.shape
        # Reshape to process each channel through shared weights
        x = x.reshape(B * C, 1, T)    # (B*C, 1, T)
        h = self.temporal_conv(x)      # (B*C, F, T')
        h = self.pool(h).squeeze(-1)   # (B*C, F)
        return h.reshape(B, C, self.F) # (B, C, F)


# ─────────────────────────────────────────────────────────────────────────────
# GCN Layer (spectral, with pre-computed fixed adjacency)
# ─────────────────────────────────────────────────────────────────────────────

class EEGGraphConv(nn.Module):
    """
    Graph convolution: H' = σ( A_hat · H · W )

    A_hat is fixed (pre-computed from electrode layout).
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.W    = nn.Linear(in_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, H: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        """
        H     : (B, C, in_dim)
        A_hat : (C, C)
        """
        # Message passing: Σ_j A[i,j] * h_j
        A_exp = A_hat.to(H.device).unsqueeze(0).expand(H.size(0), -1, -1)
        agg   = torch.bmm(A_exp, H)          # (B, C, in_dim)
        out   = F.elu(self.norm(self.W(agg)))
        return self.drop(out)


# ─────────────────────────────────────────────────────────────────────────────
# Full EEG-GNN Model
# ─────────────────────────────────────────────────────────────────────────────

class EEGConnectivityGNN(nn.Module):
    """
    Full EEG spatial-temporal GNN.

    Pipeline:
        (B, C, T) → ChannelTemporalEncoder → (B, C, F)
                 → 2× EEGGraphConv         → (B, C, d_model)
                 → Mean pool over channels  → (B, d_model)
                 → Classification head      → (B, n_classes)

    Parameters
    ----------
    n_channels   : EEG channel count
    T            : Temporal window samples
    n_classes    : Number of intent/state classes
    node_dim     : Per-channel temporal feature dim (F)
    d_model      : GCN embedding dimension
    layout       : Electrode layout for adjacency
    """

    def __init__(self, n_channels: int = 64, T: int = 160,
                 n_classes: int = 4, node_dim: int = 32,
                 d_model: int = 64, n_layers: int = 2,
                 layout: str = 'full', dropout: float = 0.1):
        super().__init__()
        self.n_classes  = n_classes

        # Fixed adjacency
        self.register_buffer('A_hat', build_adjacency(n_channels, layout))

        # Per-channel temporal encoder
        self.temporal_enc = ChannelTemporalEncoder(T, F=node_dim)

        # GCN layers
        self.gcn_layers = nn.ModuleList()
        in_d = node_dim
        for _ in range(n_layers):
            self.gcn_layers.append(EEGGraphConv(in_d, d_model, dropout))
            in_d = d_model

        # Output
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T) raw EEG → (B, n_classes) logits"""
        H = self.temporal_enc(x)          # (B, C, node_dim)
        for gcn in self.gcn_layers:
            H = gcn(H, self.A_hat)        # (B, C, d_model)
        g = H.mean(dim=1)                  # Global mean pool: (B, d_model)
        return self.classifier(g)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('='*60)
    print('EEG Connectivity GNN — Standalone Demo')
    print('='*60)

    torch.manual_seed(42); np.random.seed(42)
    B, C, T, CLS = 8, 64, 160, 4   # BNCI 2a: 64ch, 160 samples @ 160Hz

    model = EEGConnectivityGNN(n_channels=C, T=T, n_classes=CLS,
                                node_dim=32, d_model=64, layout='full')
    print(f'Parameters: {model.count_parameters():,}')

    x = torch.randn(B, C, T)
    logits = model(x)
    print(f'Input {x.shape} → Logits {logits.shape}')
    assert logits.shape == (B, CLS)

    # Quick training test (5 steps)
    y   = torch.randint(0, CLS, (B,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(5):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f'Training loss after 5 steps: {loss.item():.4f}')

    # 8-channel mini layout
    model8 = EEGConnectivityGNN(n_channels=8, T=256, n_classes=3,
                                 node_dim=16, d_model=32, layout='mini')
    x8 = torch.randn(4, 8, 256)
    out8 = model8(x8)
    print(f'8-ch mini: {x8.shape} → {out8.shape}')

    print('\n' + '='*60)
    print('EEG Connectivity GNN COMPLETE')
    print('='*60)
