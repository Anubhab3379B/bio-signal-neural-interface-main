"""
BioSymphony — Graph Neural Network for Gene Regulatory Pathways
================================================================
Implements a pathway-level GNN that propagates information across a
gene interaction graph, enabling the Phase Predictor to incorporate
structured biological prior knowledge.

Graph Definition
-----------------
- Nodes: genes / proteins (one per omics feature)
- Edges: regulatory relationships (activation/repression, signed)
- A real GRN can be loaded from STRING-db, KEGG PATHWAY, or Reactome.
  Here, a synthetic GRN is used as a demonstration; instructions for
  loading real networks are provided.

Architecture
------------
  input embeddings → 2× Message-Passing (MPNN-style) → Pathway Pooling
                   → Pathway-level embedding (n_pathways, pathway_dim)

The pathway aggregation uses a soft assignment matrix S ∈ ℝ^{n_genes × n_pathways}
(learned or from KEGG annotation) to produce a fixed-size pooled representation
regardless of gene count.

Scientific basis & assumptions
-------------------------------
- Graph neural networks for gene regulation are validated in:
  Gilmer J et al. (2017). Neural Message Passing for Quantum Chemistry.
  ICML. https://proceedings.mlr.press/v70/gilmer17a.html
- Biological pathway pooling follows the design of:
  Ma J et al. (2018). Using deep learning to model the hierarchical
  structure and function of a cell. Nature Methods 15: 290-298.
  https://doi.org/10.1038/nmeth.4627
- The STRING-db adjacency (if loaded) is based on experimental PPI evidence
  scores; a threshold of 0.7 (high confidence) is recommended.

References
----------
- Gilmer J et al. (2017). MPNN. ICML.
- Ma J et al. (2018). DCell. Nature Methods 15: 290-298.
- Subramanian A et al. (2005). Gene set enrichment analysis.
  PNAS 102(43): 15545-15550. https://doi.org/10.1073/pnas.0506580102

Run standalone:
    python -m src.biosymphony.gnn_pathway
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Graph construction helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_random_grn(n_genes: int, density: float = 0.2,
                     seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a synthetic gene regulatory network for demonstration.

    Returns
    -------
    adj   : (n_genes, n_genes) signed adjacency {-1, 0, +1}
    A_hat : (n_genes, n_genes) normalised adjacency for GNN
    """
    rng = np.random.default_rng(seed)
    adj = np.zeros((n_genes, n_genes), dtype=np.float32)
    mask = rng.random((n_genes, n_genes)) < density
    np.fill_diagonal(mask, False)
    adj[mask] = rng.choice([-1.0, 1.0], size=mask.sum())

    # Symmetric normalisation: A_hat = D^{-1/2} |A| D^{-1/2}
    A_abs = np.abs(adj)
    deg = A_abs.sum(axis=1) + 1.0   # add self-loop degree
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    A_hat = D_inv_sqrt @ A_abs @ D_inv_sqrt
    return adj, A_hat.astype(np.float32)


def load_string_grn(gene_names: list, string_file: str,
                    confidence_thr: float = 0.7) -> Optional[np.ndarray]:
    """
    Load a STRING-db PPI adjacency matrix from a downloaded .tsv file.

    Parameters
    ----------
    gene_names    : Ordered list of gene symbols matching your feature vector
    string_file   : Path to STRING combined_score TSV
                    (Download: https://stringdb.org/download/protein.links.v12.0/
                               [organism].protein.links.v12.0.txt.gz)
    confidence_thr: Minimum STRING combined score (0–1) for an edge

    Returns None if file not found — caller falls back to synthetic GRN.
    """
    import os
    if not os.path.isfile(string_file):
        return None
    try:
        import pandas as pd
        df = pd.read_csv(string_file, sep=' ')
        df['score'] = df['combined_score'] / 1000.0
        df = df[df['score'] >= confidence_thr]
        n = len(gene_names)
        gidx = {g: i for i, g in enumerate(gene_names)}
        A = np.zeros((n, n), dtype=np.float32)
        for _, row in df.iterrows():
            g1, g2 = row['protein1'], row['protein2']
            if g1 in gidx and g2 in gidx:
                A[gidx[g1], gidx[g2]] = float(row['score'])
                A[gidx[g2], gidx[g1]] = float(row['score'])
        return A
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# GNN Message-Passing Layer
# ─────────────────────────────────────────────────────────────────────────────

class GNNLayer(nn.Module):
    """
    One Graph Convolution layer: h_v ← σ(A_hat · H · W)

    This is a simplified GCN (Kipf & Welling, 2017). The normalised adjacency
    A_hat is pre-computed and fixed (spectral-domain convolution).

    Reference: Kipf TN & Welling M (2017). Semi-supervised classification
    with graph convolutional networks. ICLR.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.norm   = nn.LayerNorm(out_dim)
        self.drop   = nn.Dropout(dropout)

    def forward(self, H: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        H     : (B, n_genes, in_dim) node embeddings
        A_hat : (n_genes, n_genes) normalised adjacency
        """
        agg = torch.bmm(A_hat.unsqueeze(0).expand(H.size(0), -1, -1), H)
        out = F.gelu(self.norm(self.linear(agg)))
        return self.drop(out)


# ─────────────────────────────────────────────────────────────────────────────
# Pathway Pooling
# ─────────────────────────────────────────────────────────────────────────────

class PathwayPool(nn.Module):
    """
    Soft-assignment pathway pooling.

    Learns an assignment matrix S ∈ ℝ^{n_genes × n_pathways} that clusters
    genes into biological pathways. Inspired by DiffPool (Ying et al., 2018).

    Reference: Ying R et al. (2018). Hierarchical Graph Representation
    Learning with Differentiable Pooling. NeurIPS.
    """

    def __init__(self, n_genes: int, n_pathways: int, node_dim: int):
        super().__init__()
        self.assign = nn.Linear(node_dim, n_pathways)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        H : (B, n_genes, node_dim)
        Returns : (B, n_pathways, node_dim)
        """
        S = F.softmax(self.assign(H), dim=1)   # (B, n_genes, n_pathways)
        # Weighted sum: pathway_k = Σ_i S_{ik} * h_i
        pooled = torch.bmm(S.transpose(1, 2), H)  # (B, n_pathways, node_dim)
        return pooled


# ─────────────────────────────────────────────────────────────────────────────
# Pathway GNN (full model)
# ─────────────────────────────────────────────────────────────────────────────

class PathwayGNN(nn.Module):
    """
    Full GNN pipeline:
      raw gene features → GNN layers → pathway pooling → flat embedding

    Parameters
    ----------
    n_genes      : Number of gene nodes
    node_dim     : Per-node embedding dimension
    n_pathways   : Number of biological pathways to aggregate into
    n_layers     : GNN message-passing depth
    output_dim   : Final embedding dimension
    """

    def __init__(self, n_genes: int, node_dim: int = 32,
                 n_pathways: int = 8, n_layers: int = 2,
                 output_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.n_genes   = n_genes
        self.input_proj = nn.Linear(1, node_dim)   # each gene scalar → vector

        self.gnn_layers = nn.ModuleList([
            GNNLayer(node_dim, node_dim, dropout) for _ in range(n_layers)
        ])
        self.pool   = PathwayPool(n_genes, n_pathways, node_dim)
        self.output = nn.Sequential(
            nn.Flatten(1),   # (B, n_pathways * node_dim)
            nn.Linear(n_pathways * node_dim, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

    def forward(self, gene_expr: torch.Tensor,
                 A_hat: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        gene_expr : (B, n_genes) or (B, n_genes, 1) gene expression values
        A_hat     : (n_genes, n_genes) pre-normalised adjacency

        Returns
        -------
        (B, output_dim) pathway-level embedding
        """
        if gene_expr.dim() == 2:
            gene_expr = gene_expr.unsqueeze(-1)  # (B, n, 1)
        H = F.gelu(self.input_proj(gene_expr))   # (B, n, node_dim)

        for layer in self.gnn_layers:
            H = layer(H, A_hat)

        H_pool = self.pool(H)   # (B, n_pathways, node_dim)
        return self.output(H_pool)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('='*60)
    print('BioSymphony Pathway GNN — Standalone Demo')
    print('='*60)

    torch.manual_seed(42); np.random.seed(42)
    N_GENES, N_PATHWAY, BATCH = 64, 12, 16

    print(f'\nBuilding synthetic GRN: {N_GENES} genes, density=0.2 ...')
    _, A_hat = build_random_grn(N_GENES, density=0.2)
    A_hat_t  = torch.FloatTensor(A_hat)

    model = PathwayGNN(n_genes=N_GENES, node_dim=32, n_pathways=N_PATHWAY,
                       n_layers=2, output_dim=64)
    print(f'PathwayGNN parameters: {model.count_parameters():,}')

    gene_expr = torch.randn(BATCH, N_GENES).clamp(0, 1)   # simulate expression
    embedding = model(gene_expr, A_hat_t)
    print(f'Input:  {gene_expr.shape}  → Output: {embedding.shape}')
    assert embedding.shape == (BATCH, 64), f'Unexpected shape: {embedding.shape}'
    print('PASS: PathwayGNN forward pass')

    # Quick training test
    y = torch.randint(0, 4, (BATCH,))
    head = nn.Linear(64, 4)
    opt  = torch.optim.Adam(list(model.parameters()) + list(head.parameters()),
                             lr=1e-3)
    for step in range(20):
        logits = head(model(gene_expr, A_hat_t))
        loss   = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f'Training loss after 20 steps: {loss.item():.4f}')

    print('\nSTRING-db integration note:')
    print('  Load real PPI: load_string_grn(gene_list, "path/to/string_links.tsv")')
    print('  Download from: https://stringdb.org/download/')

    print('\n' + '='*60)
    print('Pathway GNN demo COMPLETE')
    print('='*60)
