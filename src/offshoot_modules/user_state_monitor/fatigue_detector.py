"""
Real-Time Fatigue & Cognitive Load Monitor
==========================================

Standalone + integrative module that estimates user fatigue and cognitive
workload from bio-signals (EMG amplitude decay + EEG theta/alpha ratio).

Fatigue (EMG-based)
-------------------
Muscle fatigue causes:
  1. Progressive DECLINE in EMG amplitude (muscles grow weaker)
  2. SHIFT of dominant frequency downward (slow-twitch fibres take over)

Cognitive Load (EEG-based)
---------------------------
Increased mental workload causes:
  1. INCREASE in frontal theta power (working memory engagement)
  2. DECREASE in alpha power (less idle brain activity)

The module fuses both bio-signal streams to produce a combined
UserStateReport and emits AlertEvents whenever thresholds are crossed.

Applications (standalone project)
-----------------------------------
  • Operator monitoring in safety-critical environments (aviation, surgery)
  • Rehabilitation progress tracking (when fatigue resets a session)
  • Gaming adaptive difficulty (less challenge when player is tired)
  • Occupational health monitoring
  • Prosthetic assistance escalation (help more when arm is fatigued)

Run standalone
--------------
    python -m src.offshoot_modules.user_state_monitor.fatigue_detector
"""

import time
import numpy as np
from scipy import signal as sp_signal
from scipy.integrate import trapezoid
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from collections import deque
from enum import Enum


# ─────────────────────────────────────────────────────────────────────────────
# Enums / Data Structures
# ─────────────────────────────────────────────────────────────────────────────

class UserState(Enum):
    OPTIMAL   = 'OPTIMAL'
    MILD_LOAD = 'MILD_LOAD'
    FATIGUED  = 'FATIGUED'
    OVERLOADED = 'OVERLOADED'
    CRITICAL  = 'CRITICAL'


@dataclass
class UserStateReport:
    timestamp: float
    emg_fatigue_index: float     # 0 (fresh) → 1 (maximally fatigued)
    cognitive_load_index: float  # 0 (minimal) → 1 (overloaded)
    combined_stress: float       # Weighted combination
    user_state: UserState
    alert: Optional[str]         # Human-readable alert message or None


# ─────────────────────────────────────────────────────────────────────────────
# EMG Fatigue Detector
# ─────────────────────────────────────────────────────────────────────────────

class EMGFatigueDetector:
    """
    Tracks muscle fatigue from continuous EMG windows.

    Uses two complementary indicators:
      - RMS amplitude ratio  : recent_rms / baseline_rms  (decreases with fatigue)
      - Mean frequency ratio : recent_mf  / baseline_mf   (decreases with fatigue)

    The fatigue index is their complement: 1 − mean(ratios), clamped to [0,1].

    Parameters
    ----------
    sampling_rate  : EMG sampling rate in Hz.
    baseline_secs  : How many seconds of initial signal to use as baseline.
    history_len    : Rolling window for smoothing estimates.
    """

    def __init__(self, sampling_rate: float = 1000.0,
                 baseline_secs: float = 3.0,
                 history_len: int = 30):
        self.fs = sampling_rate
        self.baseline_secs = baseline_secs
        self._baseline_rms: Optional[float] = None
        self._baseline_mf: Optional[float] = None
        self._history: deque = deque(maxlen=history_len)
        self._samples_seen: int = 0
        self._baseline_buf: List[float] = []   # Accumulates initial samples

    def _compute_rms(self, window: np.ndarray) -> float:
        return float(np.sqrt(np.mean(window ** 2)))

    def _compute_mean_freq(self, window: np.ndarray) -> float:
        """Compute spectral mean frequency via Welch PSD."""
        if len(window) < 8:
            return 0.0
        freqs, psd = sp_signal.welch(window, fs=self.fs,
                                      nperseg=min(256, len(window)))
        total = np.sum(psd)
        if total < 1e-12:
            return 0.0
        return float(np.sum(freqs * psd) / total)

    def update(self, emg_window: np.ndarray) -> float:
        """
        Update fatigue estimate with a new EMG window.

        Returns fatigue_index in [0, 1]: 0 = fresh, 1 = fully fatigued.
        """
        rms = self._compute_rms(emg_window)
        mf  = self._compute_mean_freq(emg_window)
        self._samples_seen += len(emg_window)

        # Phase 1: Accumulate baseline
        baseline_samples = int(self.baseline_secs * self.fs)
        if self._baseline_rms is None:
            self._baseline_buf.append(rms)
            if self._samples_seen >= baseline_samples:
                self._baseline_rms = float(np.mean(self._baseline_buf))
                self._baseline_mf = mf
            return 0.0

        # Phase 2: Compute normalised ratios
        rms_ratio = rms / max(self._baseline_rms, 1e-10)
        mf_ratio  = mf  / max(self._baseline_mf,  1e-10)

        # Fatigue index: deviation below baseline (clamped to [0,1])
        raw_fatigue = 1.0 - 0.5 * (rms_ratio + mf_ratio)
        fatigue_idx = float(np.clip(raw_fatigue, 0.0, 1.0))

        self._history.append(fatigue_idx)
        return float(np.mean(self._history))

    def reset_baseline(self) -> None:
        """Reset baseline (use after rest period)."""
        self._baseline_rms = None
        self._baseline_mf  = None
        self._baseline_buf = []
        self._samples_seen = 0
        self._history.clear()


# ─────────────────────────────────────────────────────────────────────────────
# EEG Cognitive Load Estimator
# ─────────────────────────────────────────────────────────────────────────────

class CognitiveLoadEstimator:
    """
    Estimates cognitive load from EEG using the theta/alpha power ratio.

    High theta (4-8 Hz) + low alpha (8-13 Hz) → high cognitive load.
    The theta/alpha ratio is a well-validated workload biomarker.

    Parameters
    ----------
    sampling_rate : EEG sampling rate in Hz.
    history_len   : Rolling window for smoothing.
    """

    def __init__(self, sampling_rate: float = 256.0, history_len: int = 20):
        self.fs = sampling_rate
        self._history: deque = deque(maxlen=history_len)
        self._baseline_ratio: Optional[float] = None
        self._baseline_buf: List[float] = []
        self._baseline_target = 5   # windows before baseline is set

    def _band_power(self, eeg: np.ndarray, low: float, high: float) -> float:
        freqs, psd = sp_signal.welch(eeg, fs=self.fs,
                                      nperseg=min(256, len(eeg)))
        mask = (freqs >= low) & (freqs <= high)
        if not mask.any():
            return 0.0
        return float(trapezoid(psd[mask], freqs[mask]))

    def update(self, eeg_window: np.ndarray) -> float:
        """
        Returns cognitive_load_index in [0, 1].
        0 = minimal load, 1 = overloaded.
        """
        theta = self._band_power(eeg_window, 4.0,  8.0)
        alpha = self._band_power(eeg_window, 8.0, 13.0)
        ratio = theta / max(alpha, 1e-10)

        # Establish baseline
        if self._baseline_ratio is None:
            self._baseline_buf.append(ratio)
            if len(self._baseline_buf) >= self._baseline_target:
                self._baseline_ratio = float(np.median(self._baseline_buf))
            return 0.0

        # Normalise relative to baseline (sigmoid-mapped)
        relative = ratio / max(self._baseline_ratio, 1e-10)
        load_idx = 1.0 / (1.0 + np.exp(-2.0 * (relative - 1.0)))  # sigmoid
        load_idx = float(np.clip(load_idx, 0.0, 1.0))

        self._history.append(load_idx)
        return float(np.mean(self._history))


# ─────────────────────────────────────────────────────────────────────────────
# User State Monitor (fusion)
# ─────────────────────────────────────────────────────────────────────────────

class UserStateMonitor:
    """
    Fuses EMG fatigue and EEG cognitive load into a unified user state.

    Parameters
    ----------
    emg_sampling_rate : Hz
    eeg_sampling_rate : Hz
    fatigue_weight    : Blend weight for EMG fatigue (0-1).
    load_weight       : Blend weight for EEG cognitive load (0-1).
    """

    THRESHOLDS = {
        # (combined_stress, state)
        (0.80, 1.00): UserState.CRITICAL,
        (0.60, 0.80): UserState.OVERLOADED,
        (0.40, 0.60): UserState.FATIGUED,
        (0.20, 0.40): UserState.MILD_LOAD,
        (0.00, 0.20): UserState.OPTIMAL,
    }

    def __init__(self,
                 emg_sampling_rate: float = 1000.0,
                 eeg_sampling_rate: float = 256.0,
                 fatigue_weight: float = 0.5,
                 load_weight: float = 0.5):
        self.fatigue_detector = EMGFatigueDetector(emg_sampling_rate)
        self.load_estimator   = CognitiveLoadEstimator(eeg_sampling_rate)
        self.w_fatigue = fatigue_weight
        self.w_load    = load_weight
        self._start = time.time()
        self.report_history: List[UserStateReport] = []

    def update(self, emg_window: Optional[np.ndarray] = None,
               eeg_window: Optional[np.ndarray] = None) -> UserStateReport:
        """
        Update state with new bio-signal windows (either or both can be None).
        """
        fi  = self.fatigue_detector.update(emg_window) if emg_window is not None else 0.0
        cli = self.load_estimator.update(eeg_window)   if eeg_window  is not None else 0.0

        # Combined stress index
        stress = self.w_fatigue * fi + self.w_load * cli

        # Classify state
        state = UserState.OPTIMAL
        for (lo, hi), s in self.THRESHOLDS.items():
            if lo <= stress <= hi:
                state = s
                break

        # Build alert message
        alert = None
        if state == UserState.CRITICAL:
            alert = 'CRITICAL: Severe fatigue + overload! Rest immediately.'
        elif state == UserState.OVERLOADED:
            alert = 'WARNING: High cognitive + physical load detected.'
        elif state == UserState.FATIGUED:
            alert = 'NOTICE: Muscle fatigue increasing. Consider rest.'

        report = UserStateReport(
            timestamp=time.time() - self._start,
            emg_fatigue_index=fi,
            cognitive_load_index=cli,
            combined_stress=stress,
            user_state=state,
            alert=alert,
        )
        self.report_history.append(report)
        return report

    def session_summary(self) -> Dict:
        if not self.report_history:
            return {}
        stresses = [r.combined_stress for r in self.report_history]
        states = [r.user_state.value for r in self.report_history]
        alerts = [r for r in self.report_history if r.alert]
        from collections import Counter
        return {
            'n_updates':   len(self.report_history),
            'mean_stress': float(np.mean(stresses)),
            'max_stress':  float(np.max(stresses)),
            'state_counts': dict(Counter(states)),
            'n_alerts':    len(alerts),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('=' * 60)
    print('User State Monitor — Standalone Demo')
    print('=' * 60)

    np.random.seed(42)
    EMG_FS, EEG_FS = 1000.0, 256.0
    WIN_EMG = int(EMG_FS * 0.5)   # 0.5-second windows
    WIN_EEG = int(EEG_FS * 2.0)   # 2-second windows
    t_emg = np.linspace(0, 0.5, WIN_EMG)
    t_eeg = np.linspace(0, 2.0, WIN_EEG)

    monitor = UserStateMonitor()

    print('\nSimulating a 30-step session (gradual fatigue build-up) ...\n')
    for step in range(30):
        fatigue_level = step / 30.0   # 0 → 1 over session

        # Simulated EMG: decreasing amplitude + frequency with fatigue
        amp = 1.0 - 0.6 * fatigue_level
        freq = 30.0 - 20.0 * fatigue_level
        emg = (amp * np.sin(2 * np.pi * freq * t_emg)
               + 0.1 * np.random.randn(WIN_EMG)).astype(np.float32)

        # Simulated EEG: increasing theta, decreasing alpha with load
        theta_amp = 0.3 + 0.5 * fatigue_level
        alpha_amp = 0.6 - 0.4 * fatigue_level
        eeg = (theta_amp * np.sin(2 * np.pi * 6 * t_eeg)
               + alpha_amp * np.sin(2 * np.pi * 10 * t_eeg)
               + 0.05 * np.random.randn(WIN_EEG)).astype(np.float32)

        report = monitor.update(emg_window=emg, eeg_window=eeg)

        if step % 5 == 0 or report.alert:
            print(f'  Step {step:02d}: state={report.user_state.value:<10s}  '
                  f'stress={report.combined_stress:.3f}  '
                  f'EMG-fi={report.emg_fatigue_index:.3f}  '
                  f'EEG-cli={report.cognitive_load_index:.3f}')
            if report.alert:
                print(f'         → {report.alert}')

    summary = monitor.session_summary()
    print(f'\nSession summary: {summary}')
    print('\n' + '=' * 60)
    print('User state monitor demo COMPLETE')
    print('=' * 60)
