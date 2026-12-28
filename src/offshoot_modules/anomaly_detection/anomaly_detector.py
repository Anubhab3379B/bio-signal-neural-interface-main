"""
Bio-Signal Anomaly & Quality Detector
======================================

Standalone + integrative module for real-time detection of signal artefacts,
electrode failures, and data quality issues in bio-signal streams.

Detected Anomaly Types
-----------------------
  CLIPPING       : Signal amplitude saturates at ADC limits (hardware overload)
  DROPOUT        : Signal drops to near-zero for an extended period (electrode detachment)
  POWER_LINE     : Excessive 50/60 Hz component (insufficient notch filtering)
  MOTION_ARTIFACT: Sudden high-amplitude, low-frequency transient (movement)
  FLAT_LINE      : Near-constant signal (lost electrical contact or ADC fault)
  NOISE_BURST    : Sudden spike in high-frequency noise power

Each detection returns a structured AnomalyAlert with type, severity, and
timestamp — ready for logging, dashboard display, or pipeline intervention.

Applications (standalone project)
-----------------------------------
  • Automatic QC gate in data recording pipelines
  • Real-time alert for clinicians during neurofeedback sessions
  • Self-correcting prosthetic (fall-back mode on bad signal)
  • Research data quality report generator
  • Firmware-level warning in wearable EMG devices

Run standalone
--------------
    python -m src.offshoot_modules.anomaly_detection.anomaly_detector
"""

import time
import numpy as np
from scipy import signal as sp_signal
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
from collections import deque


# ─────────────────────────────────────────────────────────────────────────────
# Anomaly Types & Severity
# ─────────────────────────────────────────────────────────────────────────────

class AnomalyType(Enum):
    CLIPPING        = 'CLIPPING'
    DROPOUT         = 'DROPOUT'
    POWER_LINE      = 'POWER_LINE'    # 50/60 Hz contamination
    MOTION_ARTIFACT = 'MOTION_ARTIFACT'
    FLAT_LINE       = 'FLAT_LINE'
    NOISE_BURST     = 'NOISE_BURST'


class Severity(Enum):
    INFO     = 'INFO'      # Minor quality degradation
    WARNING  = 'WARNING'   # Moderate — classifier may be affected
    CRITICAL = 'CRITICAL'  # Severe — discard window / stop inference


@dataclass
class AnomalyAlert:
    timestamp: float
    anomaly_type: AnomalyType
    severity: Severity
    channel: int             # Which channel (-1 = all)
    message: str
    metric_value: float      # The numeric value that triggered detection
    metric_name: str         # E.g. 'clipping_fraction', 'rms'
    window_index: int        # Sequential index of the failed window


# ─────────────────────────────────────────────────────────────────────────────
# Individual Detectors
# ─────────────────────────────────────────────────────────────────────────────

class ClippingDetector:
    """
    Detects ADC saturation: samples within *threshold_frac* of ±max_val.

    Parameters
    ----------
    max_val        : Expected ADC maximum (normalised: typically 1.0).
    threshold_frac : Fraction of max_val used to define the clipping zone.
    trigger_frac   : Fraction of samples that must be clipping to fire.
    """
    def __init__(self, max_val: float = 1.0, threshold_frac: float = 0.02,
                 trigger_frac: float = 0.05):
        self.max_val = max_val
        self.zone = max_val * (1.0 - threshold_frac)
        self.trigger_frac = trigger_frac

    def check(self, window: np.ndarray) -> Tuple[bool, float]:
        n_clipped = np.sum(np.abs(window) >= self.zone)
        frac = n_clipped / len(window)
        return frac >= self.trigger_frac, float(frac)


class DropoutDetector:
    """
    Detects prolonged near-zero signal (electrode dropout / disconnection).

    Parameters
    ----------
    zero_threshold: Amplitude below which sample is considered zero.
    trigger_frac  : Fraction of window that must be near-zero to fire.
    """
    def __init__(self, zero_threshold: float = 0.01, trigger_frac: float = 0.30):
        self.thr = zero_threshold
        self.trigger_frac = trigger_frac

    def check(self, window: np.ndarray) -> Tuple[bool, float]:
        n_zero = np.sum(np.abs(window) < self.thr)
        frac = n_zero / len(window)
        return frac >= self.trigger_frac, float(frac)


class PowerLineDetector:
    """
    Detects unremoved 50 or 60 Hz power-line interference using spectral analysis.

    Parameters
    ----------
    sampling_rate    : Signal sampling rate (Hz).
    line_freqs       : Target power-line frequencies to check.
    relative_threshold: Ratio of line-freq power to broadband mean that triggers.
    """
    def __init__(self, sampling_rate: float = 1000.0,
                 line_freqs: Tuple[float, ...] = (50.0, 60.0),
                 relative_threshold: float = 10.0):
        self.fs  = sampling_rate
        self.line_freqs = line_freqs
        self.rel_thr = relative_threshold

    def check(self, window: np.ndarray) -> Tuple[bool, float]:
        if len(window) < 16:
            return False, 0.0
        freqs, psd = sp_signal.welch(window, fs=self.fs,
                                      nperseg=min(256, len(window)))
        mean_power = np.mean(psd) + 1e-12
        max_ratio = 0.0
        for lf in self.line_freqs:
            mask = np.abs(freqs - lf) < 2.0   # ±2 Hz band around line freq
            if mask.any():
                ratio = float(np.mean(psd[mask]) / mean_power)
                max_ratio = max(max_ratio, ratio)
        return max_ratio >= self.rel_thr, max_ratio


class MotionArtifactDetector:
    """
    Detects sudden high-amplitude, low-frequency transients (movement artefacts).

    Checks if low-frequency power fraction (< lf_cutoff Hz) exceeds normal
    expectations AND overall amplitude is abnormally high.

    Parameters
    ----------
    sampling_rate : Hz
    lf_cutoff     : Low-frequency cutoff (Hz); artefacts dominate below this.
    power_trigger : Ratio of LF power to broadband required to trigger.
    """
    def __init__(self, sampling_rate: float = 1000.0,
                 lf_cutoff: float = 5.0, power_trigger: float = 0.7):
        self.fs = sampling_rate
        self.lf_cutoff = lf_cutoff
        self.power_trigger = power_trigger

    def check(self, window: np.ndarray) -> Tuple[bool, float]:
        if len(window) < 16:
            return False, 0.0
        freqs, psd = sp_signal.welch(window, fs=self.fs,
                                      nperseg=min(256, len(window)))
        total = np.sum(psd) + 1e-12
        lf_power = np.sum(psd[freqs < self.lf_cutoff])
        frac = float(lf_power / total)
        return frac >= self.power_trigger, frac


class FlatLineDetector:
    """
    Detects near-constant (flat-line) signal: variance below threshold.

    Parameters
    ----------
    var_threshold : Signal variance below this is considered flat (normalised).
    """
    def __init__(self, var_threshold: float = 1e-6):
        self.thr = var_threshold

    def check(self, window: np.ndarray) -> Tuple[bool, float]:
        var = float(np.var(window))
        return var < self.thr, var


class NoiseBurstDetector:
    """
    Detects sudden spikes in high-frequency noise power relative to baseline.

    Keeps a rolling baseline of RMS and fires when the current window
    exceeds it by *z_threshold* standard deviations.
    """
    def __init__(self, history_len: int = 20, z_threshold: float = 4.0):
        self._history: deque = deque(maxlen=history_len)
        self.z_thr = z_threshold

    def check(self, window: np.ndarray) -> Tuple[bool, float]:
        rms = float(np.sqrt(np.mean(window ** 2)))
        self._history.append(rms)
        if len(self._history) < 5:
            return False, rms
        mean = float(np.mean(list(self._history)[:-1]))
        std  = float(np.std(list(self._history)[:-1])) + 1e-10
        z    = (rms - mean) / std
        return z >= self.z_thr, float(z)


# ─────────────────────────────────────────────────────────────────────────────
# Unified Anomaly Detector
# ─────────────────────────────────────────────────────────────────────────────

class AnomalyDetector:
    """
    Runs all anomaly sub-detectors on incoming signal windows.

    Can process single-channel or multi-channel signals.
    Each window is analysed independently; results are accumulated
    for session-level reporting.

    Parameters
    ----------
    sampling_rate : Signal sampling rate in Hz.
    """

    def __init__(self, sampling_rate: float = 1000.0):
        self.fs = sampling_rate
        self._window_index = 0
        self.alert_log: List[AnomalyAlert] = []
        self._start = time.time()

        self._detectors = {
            AnomalyType.CLIPPING:         ClippingDetector(),
            AnomalyType.DROPOUT:          DropoutDetector(),
            AnomalyType.POWER_LINE:       PowerLineDetector(sampling_rate),
            AnomalyType.MOTION_ARTIFACT:  MotionArtifactDetector(sampling_rate),
            AnomalyType.FLAT_LINE:        FlatLineDetector(),
            AnomalyType.NOISE_BURST:      NoiseBurstDetector(),
        }

        # Severity mapping
        self._severity_map = {
            AnomalyType.CLIPPING:         Severity.CRITICAL,
            AnomalyType.DROPOUT:          Severity.CRITICAL,
            AnomalyType.POWER_LINE:       Severity.WARNING,
            AnomalyType.MOTION_ARTIFACT:  Severity.WARNING,
            AnomalyType.FLAT_LINE:        Severity.CRITICAL,
            AnomalyType.NOISE_BURST:      Severity.INFO,
        }

        self._metric_names = {
            AnomalyType.CLIPPING:         'clipping_fraction',
            AnomalyType.DROPOUT:          'zero_fraction',
            AnomalyType.POWER_LINE:       'line_power_ratio',
            AnomalyType.MOTION_ARTIFACT:  'lf_power_fraction',
            AnomalyType.FLAT_LINE:        'variance',
            AnomalyType.NOISE_BURST:      'z_score',
        }

    def analyse_window(self, window: np.ndarray,
                        channel: int = 0) -> List[AnomalyAlert]:
        """
        Run all detectors on a 1-D window and return any triggered alerts.

        Parameters
        ----------
        window  : 1-D signal array (single channel).
        channel : Channel index for alert labelling.
        """
        alerts = []
        ts = time.time() - self._start

        for atype, detector in self._detectors.items():
            triggered, metric_val = detector.check(window)
            if triggered:
                alert = AnomalyAlert(
                    timestamp=ts,
                    anomaly_type=atype,
                    severity=self._severity_map[atype],
                    channel=channel,
                    message=f'{atype.value} detected on channel {channel}',
                    metric_value=metric_val,
                    metric_name=self._metric_names[atype],
                    window_index=self._window_index,
                )
                alerts.append(alert)
                self.alert_log.append(alert)

        self._window_index += 1
        return alerts

    def analyse_multichannel(self, data: np.ndarray) -> List[AnomalyAlert]:
        """
        Analyse a multi-channel window.

        Parameters
        ----------
        data : (n_samples, n_channels) or (n_samples,)
        """
        if data.ndim == 1:
            return self.analyse_window(data, channel=0)

        all_alerts = []
        for ch in range(data.shape[1]):
            alerts = self.analyse_window(data[:, ch], channel=ch)
            all_alerts.extend(alerts)
        return all_alerts

    def signal_quality_score(self, alerts: List[AnomalyAlert]) -> float:
        """
        Compute a 0–1 quality score for a window (1 = clean, 0 = severely degraded).

        CRITICAL alerts subtract 0.4, WARNING subtract 0.15, INFO subtract 0.05.
        """
        deductions = {Severity.CRITICAL: 0.4, Severity.WARNING: 0.15,
                      Severity.INFO: 0.05}
        score = 1.0
        for alert in alerts:
            score -= deductions.get(alert.severity, 0.0)
        return float(max(score, 0.0))

    def session_report(self) -> Dict:
        """Return aggregate statistics over all analysed windows."""
        from collections import Counter
        type_counts = Counter(a.anomaly_type.value for a in self.alert_log)
        sev_counts  = Counter(a.severity.value for a in self.alert_log)
        return {
            'total_windows':  self._window_index,
            'total_alerts':   len(self.alert_log),
            'alert_rate':     len(self.alert_log) / max(self._window_index, 1),
            'by_type':        dict(type_counts),
            'by_severity':    dict(sev_counts),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('=' * 60)
    print('Anomaly Detector — Standalone Demo')
    print('=' * 60)

    np.random.seed(42)
    FS = 1000.0
    WIN = 500
    detector = AnomalyDetector(sampling_rate=FS)
    t = np.linspace(0, WIN / FS, WIN)

    test_cases = [
        ('Clean signal',
         0.5 * np.sin(2 * np.pi * 20 * t) + 0.05 * np.random.randn(WIN)),

        ('Clipping signal',
         np.clip(3.0 * np.sin(2 * np.pi * 20 * t), -1.0, 1.0)),

        ('Dropout signal',
         np.concatenate([0.5 * np.sin(2*np.pi*20*t[:200]),
                         np.zeros(200),
                         0.5 * np.sin(2*np.pi*20*t[400:])])),

        ('Power-line contamination',
         0.3 * np.sin(2 * np.pi * 20 * t)          # EMG
         + 2.0 * np.sin(2 * np.pi * 50 * t)),       # 50 Hz leak

        ('Motion artefact',
         0.3 * np.sin(2*np.pi*20*t)
         + 3.0 * np.sin(2*np.pi*1.0*t)),             # 1 Hz body movement

        ('Flat-line',
         np.full(WIN, 0.001) + 1e-7 * np.random.randn(WIN)),
    ]

    for name, window in test_cases:
        alerts = detector.analyse_window(window.astype(np.float32), channel=0)
        quality = detector.signal_quality_score(alerts)
        print(f'\n  [{name}]')
        if alerts:
            for a in alerts:
                print(f'    ⚠ {a.anomaly_type.value:<20s} '
                      f'{a.severity.value:<10s} '
                      f'{a.metric_name}={a.metric_value:.4f}')
        else:
            print(f'    ✓ No anomalies detected')
        print(f'    Quality score: {quality:.2f}')

    print('\n── Session Report ──')
    report = detector.session_report()
    print(f'  Windows analysed : {report["total_windows"]}')
    print(f'  Total alerts     : {report["total_alerts"]}')
    print(f'  Alert rate       : {report["alert_rate"]:.1%}')
    print(f'  By type          : {report["by_type"]}')
    print(f'  By severity      : {report["by_severity"]}')

    print('\n' + '=' * 60)
    print('Anomaly detector demo COMPLETE')
    print('=' * 60)
