"""
EEG Neurofeedback Engine
========================

Standalone + integrative module for real-time EEG-based neurofeedback.

What is Neurofeedback?
-----------------------
Neurofeedback trains the brain by giving real-time feedback on its own
electrical activity. For example:
  - Increasing alpha power (8-13 Hz) → promotes relaxed focus
  - Decreasing theta power (4-8 Hz)  → reduces drowsiness
  - Balancing frontal asymmetry       → improves mood regulation

This module
-----------
  1. Extracts power in all five EEG frequency bands using Welch's method
  2. Computes a customisable composite "mental state score"
  3. Emits a FeedbackEvent (reward/alert) when thresholds are crossed
  4. Tracks session history for plotting and reporting

Applications (standalone project)
-----------------------------------
  • Meditation training biofeedback app
  • ADHD focus-training tool
  • Sleep-stage onset detector (theta surveillance)
  • Anxiety-level monitor (beta excess detection)
  • Gaming neurofeedback overlay

Run standalone
--------------
    python -m src.offshoot_modules.eeg_neurofeedback.neurofeedback_engine
"""

import time
import numpy as np
from scipy import signal as sp_signal
from scipy.integrate import trapezoid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import deque


# ─────────────────────────────────────────────────────────────────────────────
# Frequency Band Definitions
# ─────────────────────────────────────────────────────────────────────────────

EEG_BANDS = {
    'delta': (0.5, 4.0),    # Deep sleep, unconscious processing
    'theta': (4.0, 8.0),    # Drowsiness, memory encoding, creativity
    'alpha': (8.0, 13.0),   # Relaxed wakefulness, calm focus
    'beta':  (13.0, 30.0),  # Active thinking, alertness, anxiety
    'gamma': (30.0, 80.0),  # High-level cognitive processing, binding
}


# ─────────────────────────────────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BandPowers:
    """Absolute and relative power in each EEG frequency band."""
    delta: float = 0.0
    theta: float = 0.0
    alpha: float = 0.0
    beta:  float = 0.0
    gamma: float = 0.0
    total: float = 1.0   # Avoid division by zero

    def relative(self) -> Dict[str, float]:
        """Return relative band powers (each band / total power)."""
        denom = max(self.total, 1e-10)
        return {
            'delta': self.delta / denom,
            'theta': self.theta / denom,
            'alpha': self.alpha / denom,
            'beta':  self.beta  / denom,
            'gamma': self.gamma / denom,
        }

    def as_dict(self) -> Dict[str, float]:
        return {
            'delta': self.delta, 'theta': self.theta,
            'alpha': self.alpha, 'beta': self.beta,
            'gamma': self.gamma, 'total': self.total,
        }


@dataclass
class FeedbackEvent:
    """An event emitted by the neurofeedback engine."""
    timestamp: float
    event_type: str        # 'REWARD', 'ALERT', 'STATUS'
    message: str
    score: float
    band_powers: Dict[str, float]
    severity: str = 'INFO'   # 'INFO', 'WARNING', 'CRITICAL'


# ─────────────────────────────────────────────────────────────────────────────
# Band Power Extractor
# ─────────────────────────────────────────────────────────────────────────────

class BandPowerExtractor:
    """
    Extracts EEG frequency band powers from a raw EEG window.

    Uses Welch's periodogram method (averaged FFT of overlapping segments)
    which is more robust to noise than a single FFT.

    Parameters
    ----------
    sampling_rate : EEG sampling rate in Hz (typically 256 or 512).
    window_sec    : Length of analysis window in seconds.
    """

    def __init__(self, sampling_rate: float = 256.0, window_sec: float = 2.0):
        self.fs = sampling_rate
        self.window_sec = window_sec
        self.nperseg = int(sampling_rate * window_sec)   # Welch segment length

    def extract(self, eeg_window: np.ndarray) -> BandPowers:
        """
        Compute band powers from a 1-D EEG window.

        Parameters
        ----------
        eeg_window : 1-D array, length >= nperseg

        Returns
        -------
        BandPowers object with absolute power per band.
        """
        if len(eeg_window) < self.nperseg:
            # Pad with zeros if too short
            eeg_window = np.pad(eeg_window, (0, self.nperseg - len(eeg_window)))

        # Welch's method: compute power spectral density
        freqs, psd = sp_signal.welch(eeg_window, fs=self.fs,
                                      nperseg=self.nperseg, detrend='linear')

        def band_power(low: float, high: float) -> float:
            """Integrate PSD between low and high Hz."""
            mask = (freqs >= low) & (freqs <= high)
            if not mask.any():
                return 0.0
            return float(trapezoid(psd[mask], freqs[mask]))

        bp = BandPowers(
            delta=band_power(*EEG_BANDS['delta']),
            theta=band_power(*EEG_BANDS['theta']),
            alpha=band_power(*EEG_BANDS['alpha']),
            beta =band_power(*EEG_BANDS['beta']),
            gamma=band_power(*EEG_BANDS['gamma']),
        )
        bp.total = bp.delta + bp.theta + bp.alpha + bp.beta + bp.gamma
        return bp

    def extract_multichannel(self, eeg: np.ndarray) -> List[BandPowers]:
        """
        Extract band powers for a multi-channel EEG array.

        Parameters
        ----------
        eeg : (n_samples, n_channels) or (n_samples,)

        Returns
        -------
        List of BandPowers, one per channel.
        """
        if eeg.ndim == 1:
            return [self.extract(eeg)]
        return [self.extract(eeg[:, ch]) for ch in range(eeg.shape[1])]


# ─────────────────────────────────────────────────────────────────────────────
# Mental State Scorer
# ─────────────────────────────────────────────────────────────────────────────

class MentalStateScorer:
    """
    Computes a composite "mental state score" from band powers.

    Presets
    -------
    'focus'     : High alpha + low theta → calm, focused state.
    'relaxation': High alpha relative power → relaxed.
    'fatigue'   : High theta + low beta → drowsy.
    'anxiety'   : High beta relative power → anxious.
    'custom'    : User-supplied weights dict.

    Score is in [0, 1] where 1 = optimal for the chosen preset.
    """

    PRESETS = {
        'focus': {
            'alpha': +0.5,    # More alpha → better
            'beta':  +0.3,    # Some beta → engaged
            'theta': -0.4,    # Less theta → less drowsy
            'delta': -0.2,    # Less delta → more awake
            'gamma':  0.0,
        },
        'relaxation': {
            'alpha': +0.7,
            'theta': +0.1,
            'beta':  -0.4,
            'delta': -0.1,
            'gamma': -0.1,
        },
        'fatigue': {
            'theta': +0.5,
            'delta': +0.3,
            'alpha': -0.2,
            'beta':  -0.3,
            'gamma': -0.1,
        },
        'anxiety': {
            'beta':  +0.6,
            'gamma': +0.2,
            'alpha': -0.5,
            'theta': +0.1,
            'delta': -0.1,
        },
    }

    def __init__(self, preset: str = 'focus',
                 custom_weights: Optional[Dict[str, float]] = None):
        if preset == 'custom':
            if custom_weights is None:
                raise ValueError('custom_weights required for preset="custom"')
            self._weights = custom_weights
        else:
            if preset not in self.PRESETS:
                raise ValueError(f'Unknown preset: {preset!r}')
            self._weights = self.PRESETS[preset]

        self._history: deque = deque(maxlen=50)

    def score(self, bp: BandPowers) -> float:
        """
        Compute composite score in [0, 1].

        Uses relative band powers and a weighted linear combination,
        then maps through a sigmoid for smooth [0,1] output.
        """
        rel = bp.relative()
        raw = sum(self._weights.get(band, 0.0) * rel[band]
                  for band in rel)
        # Sigmoid to [0, 1]
        score = 1.0 / (1.0 + np.exp(-raw * 10))
        self._history.append(score)
        return float(score)

    def smoothed_score(self, n: int = 5) -> float:
        """Return running average over last n scores."""
        if not self._history:
            return 0.5
        window = list(self._history)[-n:]
        return float(np.mean(window))


# ─────────────────────────────────────────────────────────────────────────────
# Neurofeedback Engine (main class)
# ─────────────────────────────────────────────────────────────────────────────

class NeurofeedbackEngine:
    """
    Real-time EEG neurofeedback engine.

    Processes incoming EEG windows → extracts band powers → scores mental
    state → emits feedback events.

    Can be integrated into the main bio-signal pipeline or run standalone.

    Parameters
    ----------
    sampling_rate    : EEG sampling rate in Hz.
    window_sec       : Analysis window length in seconds.
    preset           : Mental state scoring preset.
    reward_threshold : Score above this → REWARD event.
    alert_threshold  : Score below this → ALERT event.
    """

    def __init__(self,
                 sampling_rate: float = 256.0,
                 window_sec: float = 2.0,
                 preset: str = 'focus',
                 reward_threshold: float = 0.65,
                 alert_threshold: float = 0.35):
        self.extractor = BandPowerExtractor(sampling_rate, window_sec)
        self.scorer = MentalStateScorer(preset)
        self.reward_threshold = reward_threshold
        self.alert_threshold = alert_threshold

        self.session_history: List[Dict] = []
        self.event_log: List[FeedbackEvent] = []
        self._session_start = time.time()

    def process(self, eeg_window: np.ndarray) -> FeedbackEvent:
        """
        Process one EEG window and return a FeedbackEvent.

        Parameters
        ----------
        eeg_window : 1-D array of EEG samples.
        """
        # Extract band powers
        bp = self.extractor.extract(eeg_window)
        rel = bp.relative()

        # Score
        score = self.scorer.score(bp)
        smooth = self.scorer.smoothed_score(5)

        # Classify event
        elapsed = time.time() - self._session_start
        if smooth >= self.reward_threshold:
            etype, sev = 'REWARD', 'INFO'
            msg = f'Excellent focus! Score {smooth:.2f}'
        elif smooth <= self.alert_threshold:
            etype, sev = 'ALERT', 'WARNING'
            msg = f'Low focus detected. Score {smooth:.2f}'
        else:
            etype, sev = 'STATUS', 'INFO'
            msg = f'Normal state. Score {smooth:.2f}'

        event = FeedbackEvent(timestamp=elapsed,
                               event_type=etype, message=msg,
                               score=smooth, band_powers=rel, severity=sev)
        self.event_log.append(event)
        self.session_history.append({'t': elapsed, 'score': smooth, **rel})
        return event

    def session_report(self) -> Dict:
        """Return a summary of the current session."""
        if not self.session_history:
            return {}
        scores = [r['score'] for r in self.session_history]
        rewards = [e for e in self.event_log if e.event_type == 'REWARD']
        alerts  = [e for e in self.event_log if e.event_type == 'ALERT']
        return {
            'duration_s': time.time() - self._session_start,
            'n_windows': len(self.session_history),
            'mean_score': float(np.mean(scores)),
            'max_score':  float(np.max(scores)),
            'min_score':  float(np.min(scores)),
            'n_rewards': len(rewards),
            'n_alerts':  len(alerts),
            'reward_rate': len(rewards) / max(len(self.event_log), 1),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Simulated EEG Generator (for standalone demo)
# ─────────────────────────────────────────────────────────────────────────────

def simulate_eeg_session(duration_s: float = 30.0,
                          sampling_rate: float = 256.0,
                          window_sec: float = 2.0,
                          state: str = 'focus') -> List[np.ndarray]:
    """
    Generate a list of EEG windows simulating a real session.

    Parameters
    ----------
    state : 'focus', 'drowsy', or 'anxious' — affects simulated band powers.
    """
    n_windows = int(duration_s / window_sec)
    window_len = int(sampling_rate * window_sec)
    t = np.linspace(0, window_sec, window_len)
    windows = []

    for i in range(n_windows):
        # Base signal varies slightly per window (simulates non-stationarity)
        drift = 0.1 * np.sin(2 * np.pi * 0.05 * i)

        if state == 'focus':
            # Strong alpha, moderate beta
            sig = (0.6 * np.sin(2 * np.pi * 10 * t + drift)   # alpha
                   + 0.3 * np.sin(2 * np.pi * 20 * t)          # beta
                   + 0.1 * np.random.randn(window_len))
        elif state == 'drowsy':
            # Strong theta, some delta
            sig = (0.5 * np.sin(2 * np.pi * 6 * t + drift)    # theta
                   + 0.3 * np.sin(2 * np.pi * 2 * t)           # delta
                   + 0.1 * np.random.randn(window_len))
        else:  # anxious
            # Strong beta/gamma
            sig = (0.5 * np.sin(2 * np.pi * 25 * t + drift)   # beta
                   + 0.3 * np.sin(2 * np.pi * 40 * t)          # low gamma
                   + 0.1 * np.random.randn(window_len))

        windows.append(sig.astype(np.float32))

    return windows


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo / __main__
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('=' * 60)
    print('EEG Neurofeedback Engine — Standalone Demo')
    print('=' * 60)

    FS = 256.0
    WIN = 2.0

    for state in ['focus', 'drowsy', 'anxious']:
        print(f'\n── Simulating {state.upper()} state ──')
        engine = NeurofeedbackEngine(sampling_rate=FS, window_sec=WIN,
                                      preset='focus',
                                      reward_threshold=0.60,
                                      alert_threshold=0.40)
        windows = simulate_eeg_session(duration_s=20.0, sampling_rate=FS,
                                        window_sec=WIN, state=state)
        for w in windows:
            ev = engine.process(w)

        report = engine.session_report()
        print(f'    Duration:    {report["duration_s"]:.1f}s')
        print(f'    Windows:     {report["n_windows"]}')
        print(f'    Mean score:  {report["mean_score"]:.3f}')
        print(f'    Rewards:     {report["n_rewards"]}')
        print(f'    Alerts:      {report["n_alerts"]}')
        print(f'    Reward rate: {report["reward_rate"]:.1%}')

        # Show last event
        last = engine.event_log[-1]
        print(f'    Last event:  [{last.event_type}] {last.message}')
        bp = last.band_powers
        print(f'    Band powers: alpha={bp["alpha"]:.3f}  '
              f'beta={bp["beta"]:.3f}  theta={bp["theta"]:.3f}')

    print('\n' + '=' * 60)
    print('Neurofeedback demo COMPLETE')
    print('=' * 60)
