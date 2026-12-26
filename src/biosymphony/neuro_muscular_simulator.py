"""
Neuro-Muscular Dynamics Simulator
====================================
Replaces the abstract 'Cellular Simulator' with a focused model directly
relevant to the bio-signal neural interface: the **neuro-muscular junction**
as a continuous dynamical system.

This module models how motor neuron firing drives muscle fiber activation,
producing realistic synthetic EMG signals using the **Hill muscle model**
(a validated biomechanical framework, not a speculative biological claim).

It is the physics layer that feeds into:
  - Digital Twin Simulator (realistic EMG generation per intent class)
  - RL Prosthetic Environment (muscle-level dynamics for control)
  - Training data augmentation for GestureNet and BioSignalTransformer

Hill Muscle Model (validated science)
----------------------------------------
The Hill 3-element model describes muscle force production as:

    F_total = F_active + F_passive

    F_active(a, l) = a · f_fl(l) · f_fv(v) · F_max
    F_passive(l)   = k · max(0, l - l_opt)²

Where:
  a   = activation level [0, 1] (from motor neuron drive)
  l   = normalised muscle length l / l_opt
  v   = normalised contraction velocity
  f_fl = force-length relationship (Gaussian)
  f_fv = force-velocity relationship (hyperbolic, Hill 1938)

Motor Neuron Firing Model
--------------------------
A leaky integrate-and-fire (LIF) neuron pool drives activation:
  τ · dV/dt = −V + R · I_input + noise

References
----------
- Hill AV (1938). The heat of shortening and the dynamic constants of muscle.
  Proc R Soc Lond B 126(843): 136-195. https://doi.org/10.1098/rspb.1938.0050
- Thelen DG (2003). Adjustment of muscle mechanics model parameters to
  simulate dynamic contractions in older adults. J Biomech Eng 125(1): 70-77.
  https://doi.org/10.1115/1.1531112
- De Luca CJ (1997). The use of surface electromyography in biomechanics.
  J Appl Biomech 13(2): 135-163. https://doi.org/10.1123/jab.13.2.135

Run standalone:
    python -m src.biosymphony.neuro_muscular_simulator
"""

import time
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Leaky Integrate-and-Fire Neuron Pool
# ─────────────────────────────────────────────────────────────────────────────

class LIFNeuronPool:
    """
    Pool of N leaky integrate-and-fire motor neurons receiving common input.

    Each neuron fires independently based on its threshold noise, producing a
    population firing rate that drives muscle activation.

    Parameters
    ----------
    n_neurons     : Pool size
    tau_ms        : Membrane time constant (ms)
    v_threshold   : Firing threshold (normalised)
    noise_std     : Membrane noise (models stochastic input variability)
    dt_ms         : Integration step (ms)
    """

    def __init__(self, n_neurons: int = 20, tau_ms: float = 10.0,
                 v_threshold: float = 1.0, noise_std: float = 0.15,
                 dt_ms: float = 1.0, seed: int = 42):
        self.n        = n_neurons
        self.tau      = tau_ms
        self.vthr     = v_threshold
        self.noise    = noise_std
        self.dt       = dt_ms
        self.rng      = np.random.default_rng(seed)
        self.V        = np.zeros(n_neurons)      # membrane potential
        self.refractory = np.zeros(n_neurons)    # refractory counter (ms)
        self.refrac_period = 2.0                 # absolute refractory period (ms)

    def step(self, I_input: float) -> Tuple[float, np.ndarray]:
        """
        Advance one dt. Returns (firing_rate, spike_vector).

        firing_rate ∈ [0, 1] = fraction of neurons that fired this step.
        """
        # LIF update: τ dV/dt = -V + R*I + noise
        noise = self.noise * self.rng.standard_normal(self.n)
        dV  = ((-self.V + I_input + noise) / self.tau) * self.dt
        self.V += dV
        self.V = np.clip(self.V, -0.5, 2.0)

        # Refractory: suppress neurons in refractory period
        refrac_mask = self.refractory > 0
        self.V[refrac_mask] = 0.0

        # Fire
        fired = self.V >= self.vthr
        self.V[fired] = 0.0              # reset
        self.refractory[fired] = self.refrac_period
        self.refractory -= self.dt
        self.refractory = np.maximum(self.refractory, 0.0)

        firing_rate = float(fired.sum()) / self.n
        return firing_rate, fired.astype(np.float32)

    def reset(self):
        self.V[:] = 0.0
        self.refractory[:] = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Activation Dynamics (calcium transient model)
# ─────────────────────────────────────────────────────────────────────────────

class ActivationDynamics:
    """
    Low-pass filter on firing rate → muscle activation level.

    Models the calcium transient: muscle activation rises and falls
    slower than neural firing due to Ca²⁺ release/reuptake.

    τ_rise * da/dt = u(t) − a(t)   (simplified 1st-order)

    Reference: Zajac FE (1989). Muscle and tendon: properties, models,
    scaling. CRC Crit Rev Biomed Eng 17(4): 359-411.
    """

    def __init__(self, tau_rise_ms: float = 15.0, tau_fall_ms: float = 50.0,
                 dt_ms: float = 1.0):
        self.tau_rise = tau_rise_ms
        self.tau_fall = tau_fall_ms
        self.dt       = dt_ms
        self.a        = 0.0

    def step(self, u: float) -> float:
        tau = self.tau_rise if u > self.a else self.tau_fall
        da  = (u - self.a) / tau * self.dt
        self.a = float(np.clip(self.a + da, 0.0, 1.0))
        return self.a

    def reset(self):
        self.a = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Hill Muscle Model
# ─────────────────────────────────────────────────────────────────────────────

class HillMuscleModel:
    """
    3-element Hill muscle model producing normalised force output.

    Components:
    - Contractile Element (CE): active force, depends on activation + length + velocity
    - Parallel Elastic Element (PEE): passive force at stretched lengths
    - Series Elastic Element (SEE): tendon compliance (simplified as constant)

    Parameters
    ----------
    f_max    : Maximum isometric force (N, normalised = 1.0)
    l_opt    : Optimal fibre length (normalised = 1.0)
    v_max    : Maximum shortening velocity (normalised = 1.0)
    """

    def __init__(self, f_max: float = 1.0, l_opt: float = 1.0,
                 v_max: float = 1.0, width: float = 0.5,
                 passive_k: float = 0.1):
        self.f_max   = f_max
        self.l_opt   = l_opt
        self.v_max   = v_max
        self.width   = width
        self.passive_k = passive_k

    def force_length(self, l: float) -> float:
        """Gaussian force-length relationship (active component)."""
        return float(np.exp(-((l - self.l_opt) / (2 * self.width * self.l_opt))**2))

    def force_velocity(self, v: float) -> float:
        """Hill hyperbolic force-velocity relationship."""
        a_hill = 0.25   # Hill constant
        if v <= 0:   # shortening
            return (self.v_max - v) / (self.v_max + a_hill * abs(v) + 1e-8)
        else:        # lengthening (eccentric)
            return min(1.5, (1.5 * self.v_max + v) / (0.5 * self.v_max + v + 1e-8))

    def compute_force(self, activation: float, l: float = 1.0,
                      v: float = 0.0) -> float:
        """
        Total muscle force.

        Parameters
        ----------
        activation : [0, 1] from ActivationDynamics
        l          : Normalised muscle length (1.0 = resting)
        v          : Normalised contraction velocity (- = shortening)
        """
        f_active  = activation * self.force_length(l) * self.force_velocity(v)
        f_passive = self.passive_k * max(0.0, l - self.l_opt)**2
        return float(np.clip(self.f_max * f_active + f_passive, 0.0, 2.0))


# ─────────────────────────────────────────────────────────────────────────────
# EMG Signal Generator (from muscle force model)
# ─────────────────────────────────────────────────────────────────────────────

class NeuromuscularEMGGenerator:
    """
    Full pipeline: motor command → LIF pool → activation → Hill force → EMG.

    The surface EMG signal is modelled as the superposition of motor unit
    action potentials (MUAPs), proportional to firing rate with additive
    amplitude noise and amplitude modulation by muscle depth (De Luca 1997).

    Parameters
    ----------
    n_mu      : Number of simulated motor units
    fs        : Sampling rate (Hz)
    n_channels: Number of simulated EMG surface electrodes
    """

    def __init__(self, n_mu: int = 8, fs: float = 1000.0,
                 n_channels: int = 8, seed: int = 0):
        self.n_mu      = n_mu
        self.fs        = fs
        self.n_ch      = n_channels
        self.dt_ms     = 1000.0 / fs
        self.rng       = np.random.default_rng(seed)

        # Each MU has its own LIF pool, activation dynamics, Hill model
        self.lif_pools  = [LIFNeuronPool(n_neurons=15, noise_std=0.12,
                                          dt_ms=self.dt_ms, seed=seed+i)
                           for i in range(n_mu)]
        self.act_models = [ActivationDynamics(tau_rise_ms=12.0 + 3*i,
                                               tau_fall_ms=45.0 + 5*i,
                                               dt_ms=self.dt_ms)
                           for i in range(n_mu)]
        self.hill_models = [HillMuscleModel(f_max=0.8 + 0.4*self.rng.random(),
                                             width=0.4 + 0.2*self.rng.random())
                            for _ in range(n_mu)]

        # Electrode–MU gain matrix: models volume conduction (depth effect)
        self.gain = self.rng.exponential(0.5, (n_channels, n_mu)).astype(np.float32)

    def reset(self):
        for pool, act in zip(self.lif_pools, self.act_models):
            pool.reset(); act.reset()

    def generate_window(self, motor_command: float, n_samples: int,
                         l: float = 1.0, v: float = 0.0) -> np.ndarray:
        """
        Generate a multi-channel EMG window.

        Parameters
        ----------
        motor_command : Drive level [0, 1] → higher = stronger contraction
        n_samples     : Number of samples to generate
        l, v          : Muscle length and velocity for Hill model

        Returns
        -------
        (n_samples, n_channels) float32 EMG array
        """
        emg = np.zeros((n_samples, self.n_ch), dtype=np.float32)

        for t in range(n_samples):
            force_per_mu = np.zeros(self.n_mu)
            for k in range(self.n_mu):
                fr, _ = self.lif_pools[k].step(motor_command)
                act   = self.act_models[k].step(fr)
                force_per_mu[k] = self.hill_models[k].compute_force(act, l, v)

            # Volume conduction: EMG at electrode i = Σ_k gain[i,k] * F_k
            mu_emg = self.gain @ force_per_mu   # (n_channels,)
            # Add MUAP waveform noise (Gaussian, proportional to force)
            noise  = 0.05 * self.rng.standard_normal(self.n_ch)
            emg[t] = (mu_emg + noise).astype(np.float32)

        return emg

    def generate_gesture_dataset(self, n_classes: int = 5,
                                  n_per_class: int = 100,
                                  window_s: float = 0.2
                                  ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a full labelled dataset for classifier training.

        Each class uses a different motor command level to simulate
        varying contraction intensities (approximating different gestures).

        Returns
        -------
        X : (N, n_samples, n_channels)  raw EMG windows
        y : (N,)  class labels
        """
        n_samples = int(window_s * self.fs)
        X_list, y_list = [], []
        for cls in range(n_classes):
            cmd = (cls + 1) / n_classes   # 0.2, 0.4, … 1.0
            for _ in range(n_per_class):
                self.reset()
                window = self.generate_window(cmd, n_samples,
                                               l=1.0 + 0.1*cls)
                X_list.append(window)
                y_list.append(cls)
        X = np.stack(X_list); y = np.array(y_list, dtype=int)
        # Shuffle
        perm = np.random.permutation(len(X))
        return X[perm].astype(np.float32), y[perm]


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('='*60)
    print('Neuro-Muscular Dynamics Simulator — Standalone Demo')
    print('='*60)

    np.random.seed(42)
    gen = NeuromuscularEMGGenerator(n_mu=8, fs=1000.0, n_channels=8)

    print('\n[1] Single window generation ...')
    win = gen.generate_window(motor_command=0.6, n_samples=200)
    print(f'    EMG window: {win.shape}  RMS: {np.sqrt(np.mean(win**2)):.4f}')
    assert win.shape == (200, 8)

    print('\n[2] Gesture dataset generation (5 classes × 50 samples) ...')
    t0 = time.time()
    X, y = gen.generate_gesture_dataset(n_classes=5, n_per_class=50, window_s=0.2)
    elapsed = time.time() - t0
    print(f'    X={X.shape}  y={y.shape}  time={elapsed:.2f}s')
    print(f'    Class distribution: {np.bincount(y).tolist()}')

    print('\n[3] Hill muscle force curves ...')
    hill = HillMuscleModel()
    for act in [0.2, 0.5, 0.8, 1.0]:
        f = hill.compute_force(act, l=1.0, v=0.0)
        print(f'    Activation={act:.1f}  Force={f:.3f}')

    print('\n[4] LIF neuron pool firing ...')
    pool = LIFNeuronPool(n_neurons=20, seed=42)
    rates = [pool.step(0.7)[0] for _ in range(50)]
    print(f'    Mean firing rate over 50 steps: {np.mean(rates):.3f}')

    print('\n' + '='*60)
    print('Neuro-Muscular Simulator demo COMPLETE')
    print('='*60)
