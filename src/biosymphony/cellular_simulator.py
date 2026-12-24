"""
BioSymphony — Continuous Cellular Simulator
=============================================
Models cellular state dynamics as a continuous-time ordinary differential
equation (ODE) system with stochastic perturbations (Langevin dynamics).

The system extends from discrete attractor models to a continuous phase space
suitable for RL training and trajectory optimisation.

Scientific assumptions (explicitly stated)
-------------------------------------------
1. Gene regulation is modelled via sigmoidal Hill-function kinetics
   (Alon U, 2007 — An Introduction to Systems Biology), which are a
   validated mathematical framework for transcriptional dynamics.
2. Stochastic noise follows additive Gaussian Langevin terms, approximating
   intrinsic molecular noise. This is a simplification of the full Gillespie
   stochastic simulation algorithm (Gillespie DT, 1977).
3. Attractor basins (healthy/disease states) are hand-crafted to illustrate
   the framework. They are NOT derived from validated patient omics data.
4. Protein dynamics are approximated by algebraic protein-mRNA coupling
   (quasi-steady state assumption), which holds when protein synthesis is
   faster than mRNA dynamics — a known assumption (Alon 2007, Ch. 4).

References
----------
- Alon U (2007). An Introduction to Systems Biology.
  Chapman & Hall/CRC. ISBN 978-1584886426.
- Gillespie DT (1977). Exact stochastic simulation of coupled chemical
  reactions. J Phys Chem 81(25): 2340-2361.
- Strogatz SH (2018). Nonlinear Dynamics and Chaos. 2nd Ed.,
  Westview Press. ISBN 978-0813349107.

Run standalone:
    python -m src.biosymphony.cellular_simulator
"""

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# State definitions
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CellularState:
    """
    Continuous cellular state vector.

    Attributes
    ----------
    gene_expression : (n_genes,) mRNA concentration vector [0, 1]
    protein_levels  : (n_proteins,) protein concentration vector [0, 1]
    phase_label     : Which attractor basin the state is closest to
    t               : Simulation time (seconds equivalent)
    """
    gene_expression : np.ndarray
    protein_levels  : np.ndarray
    phase_label     : int
    t               : float = 0.0

    @property
    def as_vector(self) -> np.ndarray:
        """Flattened state vector for RL observation."""
        return np.concatenate([self.gene_expression, self.protein_levels])


# ─────────────────────────────────────────────────────────────────────────────
# Cellular ODE Simulator
# ─────────────────────────────────────────────────────────────────────────────

class CellularSimulator:
    """
    Continuous cellular dynamics modelled by a network of sigmoidal ODEs.

    The state vector is [G (gene expression), P (protein levels)]:

        dG_i/dt = α * Hill(G_j, θ, n) − β * G_i  +  σ * ξ(t)
        P_i     ≈ κ * G_i   (quasi-steady state)

    where:
        Hill(x, θ, n) = x^n / (θ^n + x^n)   [activation]  OR
                       = θ^n / (θ^n + x^n)   [repression]

    Parameters
    ----------
    n_genes         : Number of gene nodes
    n_proteins      : Number of protein nodes (< n_genes)
    noise_level     : Langevin noise intensity σ (default 0.02)
    dt              : Integration time step (Euler-Maruyama, seconds)
    healthy_attractor / disease_attractor : Target equilibrium points
    """

    PHASE_NAMES = {0: 'HEALTHY', 1: 'PRE-MALIGNANT',
                   2: 'MALIGNANT', 3: 'METASTATIC'}

    def __init__(self, n_genes: int = 16, n_proteins: int = 8,
                 noise_level: float = 0.02, dt: float = 0.05,
                 seed: Optional[int] = 42):
        self.n_genes    = n_genes
        self.n_proteins = n_proteins
        self.noise      = noise_level
        self.dt         = dt
        self.rng        = np.random.default_rng(seed)

        # Gene regulatory network: random signed adjacency (sparse)
        # Positive = activation, negative = repression
        density = 0.25
        self.W = np.zeros((n_genes, n_genes))
        mask = self.rng.random((n_genes, n_genes)) < density
        np.fill_diagonal(mask, False)   # no self-loops
        self.W[mask] = self.rng.choice([-1, 1], size=mask.sum())

        # Hill-function parameters (half-saturation θ, Hill coeff n)
        self.theta = np.full(n_genes, 0.5)
        self.hill_n = np.full(n_genes, 2.0)

        # Linear kinetics
        self.alpha = np.full(n_genes, 1.0)   # production rate
        self.beta  = np.full(n_genes, 0.5)   # degradation rate
        self.kappa = np.full(n_proteins, 0.8) # mRNA→protein coupling

        # Define 4 attractor basins (fixed points)
        self._attractors = {
            0: np.clip(0.2 + 0.01 * self.rng.standard_normal(n_genes), 0.1, 0.4),
            1: np.clip(0.4 + 0.05 * self.rng.standard_normal(n_genes), 0.2, 0.6),
            2: np.clip(0.7 + 0.05 * self.rng.standard_normal(n_genes), 0.5, 0.9),
            3: np.clip(0.9 + 0.02 * self.rng.standard_normal(n_genes), 0.7, 1.0),
        }

        self.state = self.reset(phase=0)
        self._trajectory: List[CellularState] = []

    def reset(self, phase: int = 0) -> CellularState:
        """Reset to vicinity of specified attractor with small perturbation."""
        G = np.clip(self._attractors[phase] +
                    0.05 * self.rng.standard_normal(self.n_genes), 0.0, 1.0)
        P = np.clip(self.kappa * G[:self.n_proteins], 0.0, 1.0)
        self.state = CellularState(G.astype(np.float32),
                                   P.astype(np.float32), phase, 0.0)
        self._trajectory = [self.state]
        return self.state

    def _hill(self, G: np.ndarray) -> np.ndarray:
        """Compute effective input via Hill-function for each gene."""
        inputs = np.zeros(self.n_genes)
        for i in range(self.n_genes):
            net = 0.0
            for j in range(self.n_genes):
                w = self.W[i, j]
                if w == 0:
                    continue
                x = G[j]
                if w > 0:   # activation
                    net += x**self.hill_n[i] / (
                        self.theta[i]**self.hill_n[i] + x**self.hill_n[i] + 1e-8)
                else:       # repression
                    net -= 1.0 / (1.0 + (x / (self.theta[i] + 1e-8))**self.hill_n[i])
            inputs[i] = np.clip(net, -1.0, 1.0)
        return inputs

    def step(self, intervention: Optional[np.ndarray] = None) -> CellularState:
        """
        Advance simulation by one dt step (Euler-Maruyama).

        Parameters
        ----------
        intervention : (n_genes,) additive control signal ∈ [-1, 1]
                       representing a hypothetical drug effect on gene expression.
        """
        G = self.state.gene_expression.astype(np.float64)
        inputs = self._hill(G)

        # ODE: dG/dt = α * input − β * G  +  noise
        dG = (self.alpha * (0.5 + 0.5 * inputs) - self.beta * G) * self.dt
        # Langevin noise (Wiener increment ~ N(0, dt))
        noise = self.noise * self.rng.standard_normal(self.n_genes) * np.sqrt(self.dt)
        G_new = np.clip(G + dG + noise, 0.0, 1.0)

        if intervention is not None:
            G_new = np.clip(G_new + intervention * 0.05, 0.0, 1.0)

        # Protein quasi-steady state
        P_new = np.clip(self.kappa * G_new[:self.n_proteins], 0.0, 1.0)

        phase = self._classify_phase(G_new)
        self.state = CellularState(G_new.astype(np.float32),
                                   P_new.astype(np.float32),
                                   phase, self.state.t + self.dt)
        self._trajectory.append(self.state)
        return self.state

    def _classify_phase(self, G: np.ndarray) -> int:
        """Assign phase label by nearest attractor (L2 distance)."""
        dists = {p: np.linalg.norm(G - a)
                 for p, a in self._attractors.items()}
        return min(dists, key=dists.get)

    def simulate(self, n_steps: int = 200,
                  intervention: Optional[np.ndarray] = None) -> List[CellularState]:
        """Run a multi-step simulation trajectory."""
        for _ in range(n_steps):
            self.step(intervention)
        return self._trajectory

    def stability_score(self) -> float:
        """
        Compute a trajectory stability score ∈ [0, 1].

        Higher = state remains near initial attractor (more stable).
        Uses mean distance from initial attractor over trajectory.
        """
        if len(self._trajectory) < 2:
            return 1.0
        init_phase = self._trajectory[0].phase_label
        attractor  = self._attractors[init_phase]
        dists = [np.linalg.norm(s.gene_expression - attractor)
                 for s in self._trajectory]
        mean_dist = np.mean(dists)
        return float(np.exp(-mean_dist * 2))

    def get_trajectory_array(self) -> np.ndarray:
        """Return (T, n_genes) trajectory as numpy array."""
        return np.vstack([s.gene_expression for s in self._trajectory])


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('='*60)
    print('Cellular Simulator — Standalone Demo')
    print('='*60)
    print('\nDISCLAIMER: Synthetic ODE dynamics only. Not clinically validated.\n')

    sim = CellularSimulator(n_genes=16, n_proteins=8, noise_level=0.02)

    for init_phase in [0, 2]:
        name = CellularSimulator.PHASE_NAMES[init_phase]
        sim.reset(phase=init_phase)
        traj = sim.simulate(n_steps=100)
        phases = [s.phase_label for s in traj]
        stab = sim.stability_score()
        arr  = sim.get_trajectory_array()
        print(f'  Init: {name:<16s} | '
              f'Final phase: {CellularSimulator.PHASE_NAMES[phases[-1]]:<16s} | '
              f'Stability: {stab:.3f} | '
              f'Trajectory shape: {arr.shape}')

    # Intervention test
    print('\n  Applying stabilising intervention (phase 2 → 0) ...')
    sim.reset(phase=2)
    intervention = -np.ones(16) * 0.5   # suppress overactive genes
    traj_with = sim.simulate(n_steps=100, intervention=intervention)
    final = CellularSimulator.PHASE_NAMES[traj_with[-1].phase_label]
    stab  = sim.stability_score()
    print(f'  Final phase after intervention: {final} | Stability: {stab:.3f}')

    print('\n' + '='*60)
    print('Cellular Simulator COMPLETE')
    print('='*60)
