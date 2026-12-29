"""
Bio-Signal Digital Twin Simulator
===================================

Standalone + integrative module providing a physics-informed, parametric
synthetic user model that generates realistic multi-session EMG and EEG data.

What is a Digital Twin?
------------------------
A digital twin is a virtual replica of a physical system. Here, the "system"
is a human user performing procedural tasks while wearing bio-signal sensors.
Instead of simple sinusoidal noise, this module models:

  • Inter-user variability (each virtual user has unique physiology)
  • Signal drift (electrode impedance changes over a session)
  • Muscle fatigue curves (exponential amplitude decay)
  • Electrode dropout artefacts
  • Motion artefacts (sudden large-amplitude transients)
  • EEG cognitive state transitions (rest → focus → fatigue)

Applications (standalone project)
-----------------------------------
  • Generate training datasets for intent classifiers without real hardware
  • Test pipeline robustness against edge cases
  • Benchmark signal-processing algorithms
  • Simulate 1,000 virtual patients overnight for clinical study design
  • Generate adversarial edge-case signals for safety testing

Run standalone
--------------
    python -m src.offshoot_modules.digital_twin.simulator
"""

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Virtual User Profile
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class VirtualUserProfile:
    """Physiological parameters defining one virtual user's signal properties."""
    user_id: int
    emg_base_amplitude: float    # Baseline EMG amplitude (μV equivalent)
    emg_dominant_freq: float     # Peak muscle activation frequency (Hz)
    emg_noise_level: float       # Shot noise level
    emg_fatigue_rate: float      # Exponential decay constant (1/s)
    eeg_alpha_amplitude: float   # Alpha band amplitude
    eeg_alpha_freq: float        # Individual alpha frequency (8-13 Hz)
    eeg_theta_amplitude: float
    electrode_drift_rate: float  # Amplitude drift per second
    dropout_probability: float   # Per-window chance of dropout artefact
    motion_probability: float    # Per-window chance of motion artefact


def generate_user_profile(user_id: int,
                           seed: Optional[int] = None) -> VirtualUserProfile:
    """
    Generate a random virtual user profile with physiologically plausible values.
    """
    rng = np.random.default_rng(seed if seed is not None else user_id * 137)
    return VirtualUserProfile(
        user_id=user_id,
        emg_base_amplitude = rng.uniform(0.5, 2.0),
        emg_dominant_freq  = rng.uniform(8.0, 30.0),
        emg_noise_level    = rng.uniform(0.05, 0.3),
        emg_fatigue_rate   = rng.uniform(0.01, 0.05),   # gentle fatigue
        eeg_alpha_amplitude= rng.uniform(0.3, 0.8),
        eeg_alpha_freq     = rng.uniform(8.5, 12.5),    # Individual alpha peak
        eeg_theta_amplitude= rng.uniform(0.1, 0.5),
        electrode_drift_rate = rng.uniform(0.001, 0.01),
        dropout_probability  = rng.uniform(0.0, 0.05),
        motion_probability   = rng.uniform(0.0, 0.03),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Artefact Generators
# ─────────────────────────────────────────────────────────────────────────────

def _electrode_dropout(signal: np.ndarray, duration_frac: float = 0.1) -> np.ndarray:
    """Zero out a random contiguous segment (simulates electrode loss of contact)."""
    n = len(signal)
    seg_len = int(n * duration_frac)
    start = np.random.randint(0, n - seg_len)
    out = signal.copy()
    out[start:start + seg_len] = 0.0
    return out


def _motion_artefact(signal: np.ndarray, amplitude_scale: float = 5.0) -> np.ndarray:
    """Add a large-amplitude, low-frequency spike (body movement artefact)."""
    n = len(signal)
    t = np.linspace(0, 1, n)
    artefact_freq = np.random.uniform(0.5, 3.0)
    artefact = amplitude_scale * np.sin(2 * np.pi * artefact_freq * t)
    burst_start = np.random.randint(0, n - n//4)
    out = signal.copy()
    out[burst_start:burst_start + n//4] += artefact[burst_start:burst_start + n//4]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Digital Twin Simulator (main class)
# ─────────────────────────────────────────────────────────────────────────────

class DigitalTwinSimulator:
    """
    Generates realistic synthetic bio-signal sessions for a virtual user.

    Parameters
    ----------
    profile       : VirtualUserProfile describing the user's physiology.
    emg_fs        : EMG sampling rate (Hz).
    eeg_fs        : EEG sampling rate (Hz).
    apply_artefacts : If True, inject realistic artefacts.
    """

    def __init__(self,
                 profile: Optional[VirtualUserProfile] = None,
                 emg_fs: float = 1000.0,
                 eeg_fs: float = 256.0,
                 apply_artefacts: bool = True):
        self.profile = profile or generate_user_profile(0)
        self.emg_fs = emg_fs
        self.eeg_fs = eeg_fs
        self.apply_artefacts = apply_artefacts
        self._elapsed = 0.0   # Simulated session time (seconds)

    # ── EMG Generation ───────────────────────────────────────────────────

    def generate_emg_window(self, duration: float = 0.5,
                             intent_label: int = 0,
                             n_classes: int = 5) -> np.ndarray:
        """
        Generate one EMG window for a given intent class.

        Parameters
        ----------
        duration     : Window duration in seconds.
        intent_label : Which movement class (affects frequency/amplitude).
        n_classes    : Total number of classes (for frequency spacing).

        Returns
        -------
        np.ndarray, shape (n_samples,), dtype float32.
        """
        n = int(duration * self.emg_fs)
        t = np.linspace(0, duration, n)
        p = self.profile

        # Class-specific frequency offset
        freq = p.emg_dominant_freq + intent_label * (30.0 / n_classes)
        amp  = p.emg_base_amplitude * (1.0 + intent_label * 0.2)

        # Fatigue decay: amplitude decreases exponentially over session time
        fatigue_factor = np.exp(-p.emg_fatigue_rate * self._elapsed)
        amp *= fatigue_factor

        # Core signal: fundamental + harmonics
        sig = (amp * np.sin(2 * np.pi * freq * t)
               + 0.3 * amp * np.sin(2 * np.pi * 2 * freq * t)
               + 0.15 * amp * np.sin(2 * np.pi * 3 * freq * t))

        # Electrode drift (linear amplitude modulation)
        drift = 1.0 + p.electrode_drift_rate * self._elapsed * np.ones(n)
        sig *= drift

        # Gaussian noise
        sig += p.emg_noise_level * np.random.randn(n)

        # Artefacts (probabilistic)
        if self.apply_artefacts:
            if np.random.rand() < p.dropout_probability:
                sig = _electrode_dropout(sig, duration_frac=0.15)
            if np.random.rand() < p.motion_probability:
                sig = _motion_artefact(sig, amplitude_scale=amp * 3)

        self._elapsed += duration
        return sig.astype(np.float32)

    # ── EEG Generation ───────────────────────────────────────────────────

    def generate_eeg_window(self, duration: float = 2.0,
                             state: str = 'focus') -> np.ndarray:
        """
        Generate one EEG window for a cognitive state.

        Parameters
        ----------
        state : 'rest', 'focus', or 'fatigue'.
        """
        n = int(duration * self.eeg_fs)
        t = np.linspace(0, duration, n)
        p = self.profile

        if state == 'rest':
            # High alpha, low theta/beta
            sig = (p.eeg_alpha_amplitude * np.sin(2 * np.pi * p.eeg_alpha_freq * t)
                   + 0.2 * np.sin(2 * np.pi * 6.0 * t))   # light theta
        elif state == 'focus':
            # Moderate alpha, moderate beta
            sig = (0.6 * p.eeg_alpha_amplitude * np.sin(2 * np.pi * p.eeg_alpha_freq * t)
                   + 0.4 * np.sin(2 * np.pi * 20.0 * t))  # beta engagement
        else:  # fatigue
            # High theta, diminished alpha
            sig = (p.eeg_theta_amplitude * np.sin(2 * np.pi * 6.0 * t)
                   + 0.3 * p.eeg_alpha_amplitude * np.sin(2 * np.pi * p.eeg_alpha_freq * t))

        sig += 0.05 * np.random.randn(n)

        if self.apply_artefacts and np.random.rand() < p.motion_probability:
            sig = _motion_artefact(sig, amplitude_scale=0.5)

        return sig.astype(np.float32)

    # ── Full Session ─────────────────────────────────────────────────────

    def generate_session(self,
                          duration_s: float = 60.0,
                          emg_window_s: float = 0.5,
                          eeg_window_s: float = 2.0,
                          n_intent_classes: int = 5,
                          cognitive_state: str = 'focus'
                          ) -> Dict[str, np.ndarray]:
        """
        Generate a complete session of labelled EMG + EEG data.

        Returns
        -------
        Dict with keys:
          'emg'         : (N_emg_windows, emg_samples) float32
          'eeg'         : (N_eeg_windows, eeg_samples) float32
          'emg_labels'  : (N_emg_windows,) int intent labels
          'profile'     : user profile dict
          'session_meta': metadata dict
        """
        self._elapsed = 0.0   # Reset session clock

        n_emg = int(duration_s / emg_window_s)
        n_eeg = int(duration_s / eeg_window_s)
        emg_len = int(emg_window_s * self.emg_fs)
        eeg_len = int(eeg_window_s * self.eeg_fs)

        emg_data    = np.zeros((n_emg, emg_len), dtype=np.float32)
        eeg_data    = np.zeros((n_eeg, eeg_len), dtype=np.float32)
        emg_labels  = np.random.randint(0, n_intent_classes, n_emg)

        # Generate state transitions: rest → focus → fatigue over session
        for i in range(n_emg):
            emg_data[i] = self.generate_emg_window(
                emg_window_s, emg_labels[i], n_intent_classes)

        for i in range(n_eeg):
            frac = i / n_eeg
            if frac < 0.2:    state = 'rest'
            elif frac < 0.75: state = cognitive_state
            else:             state = 'fatigue'
            eeg_data[i] = self.generate_eeg_window(eeg_window_s, state)

        return {
            'emg': emg_data,
            'eeg': eeg_data,
            'emg_labels': emg_labels,
            'profile': {
                'user_id': self.profile.user_id,
                'emg_base_amplitude': self.profile.emg_base_amplitude,
                'emg_dominant_freq': self.profile.emg_dominant_freq,
                'eeg_alpha_freq': self.profile.eeg_alpha_freq,
            },
            'session_meta': {
                'duration_s': duration_s,
                'emg_fs': self.emg_fs,
                'eeg_fs': self.eeg_fs,
                'n_intent_classes': n_intent_classes,
                'cognitive_state': cognitive_state,
                'artefacts_applied': self.apply_artefacts,
            }
        }

    def save_session(self, session: Dict, path: str) -> None:
        """Save a session dict to an .npz file."""
        np.savez(path,
                 emg=session['emg'],
                 eeg=session['eeg'],
                 emg_labels=session['emg_labels'])
        print(f'Session saved to {path}')


# ─────────────────────────────────────────────────────────────────────────────
# Population Simulator
# ─────────────────────────────────────────────────────────────────────────────

def simulate_population(n_users: int = 10,
                          session_duration: float = 30.0,
                          **kwargs) -> List[Dict]:
    """
    Generate sessions for N virtual users with diverse physiologies.

    Useful for testing cross-user generalisation of classifiers.
    """
    results = []
    for uid in range(n_users):
        profile = generate_user_profile(user_id=uid)
        twin = DigitalTwinSimulator(profile, **kwargs)
        session = twin.generate_session(duration_s=session_duration)
        results.append(session)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('=' * 60)
    print('Digital Twin Simulator — Standalone Demo')
    print('=' * 60)

    np.random.seed(42)

    print('\n[1] Generating single-user 60-second session ...')
    profile = generate_user_profile(user_id=1, seed=42)
    twin = DigitalTwinSimulator(profile, apply_artefacts=True)
    session = twin.generate_session(duration_s=60.0, cognitive_state='focus')

    emg = session['emg']
    eeg = session['eeg']
    labels = session['emg_labels']
    print(f'    EMG data  : {emg.shape}  dtype={emg.dtype}')
    print(f'    EEG data  : {eeg.shape}  dtype={eeg.dtype}')
    print(f'    EMG labels: {labels.shape}  '
          f'unique={np.unique(labels).tolist()}')
    print(f'    User profile:')
    for k, v in session["profile"].items():
        print(f'      {k}: {v:.3f}' if isinstance(v, float) else
              f'      {k}: {v}')

    # Check artefacts affected signal
    rms_vals = np.sqrt(np.mean(emg**2, axis=1))
    print(f'    EMG RMS range: {rms_vals.min():.4f} – {rms_vals.max():.4f}')
    zero_windows = np.sum(rms_vals < 0.01)
    print(f'    Dropout events (near-zero windows): {zero_windows}')

    print('\n[2] Simulating population of 5 users ...')
    t0 = time.time()
    population = simulate_population(n_users=5, session_duration=20.0)
    elapsed = time.time() - t0
    print(f'    Generated {len(population)} sessions in {elapsed:.2f}s')
    for i, s in enumerate(population):
        uid = s['profile']['user_id']
        print(f'    User {uid}: EMG={s["emg"].shape} '
              f'alpha_freq={s["profile"]["eeg_alpha_freq"]:.1f} Hz')

    print('\n[3] Saving one session to /tmp ...')
    twin.save_session(session, '/tmp/twin_session_u1.npz')

    print('\n' + '=' * 60)
    print('Digital twin simulator demo COMPLETE')
    print('=' * 60)
