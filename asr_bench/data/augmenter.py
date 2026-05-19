"""Audio augmentation for robustness sweeps.

Supports:

* **add_noise** — mix in Gaussian noise at a target SNR (dB).
* **change_speed** — time-stretch (no pitch change) via librosa.
* **resample** — change sample rate (downsample to 8 kHz to simulate phone).

All methods return ``(audio_np, sample_rate)`` tuples; persistence to disk
is the caller's responsibility.

The class is intentionally functional / side-effect-free so it can run
inside the concurrent runner without locking.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)


class AudioAugmenter:
    """Pure-function-ish wrapper around common audio perturbations.

    Args:
        random_seed: Seeds the internal RNG. Defaults to 0 for reproducibility.
    """

    def __init__(self, random_seed: int = 0) -> None:
        self._rng = np.random.default_rng(random_seed)

    # ------------------------------------------------------------------
    # Noise
    # ------------------------------------------------------------------
    def add_noise(
        self,
        audio: np.ndarray,
        sample_rate: int,
        snr_db: float,
    ) -> np.ndarray:
        """Mix in Gaussian noise at the requested SNR.

        Formula::

            noise_power = signal_power / 10^(snr_db / 10)

        Args:
            audio:        Mono audio as a 1-D float32 ndarray in ``[-1, 1]``.
            sample_rate:  Sample rate in Hz. Unused except as documentation.
            snr_db:       Target signal-to-noise ratio in dB.

        Returns:
            Audio of identical shape with noise mixed in.
        """
        del sample_rate  # documentation only
        if audio.ndim != 1:
            raise ValueError(f"Expected mono audio, got shape {audio.shape}")
        if audio.size == 0:
            return audio

        signal_power = float(np.mean(audio ** 2)) + 1e-12
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise = self._rng.normal(0.0, math.sqrt(noise_power), size=audio.shape).astype(
            audio.dtype, copy=False
        )
        return np.clip(audio + noise, -1.0, 1.0)

    # ------------------------------------------------------------------
    # Speed
    # ------------------------------------------------------------------
    def change_speed(
        self,
        audio: np.ndarray,
        sample_rate: int,
        factor: float,
    ) -> tuple[np.ndarray, int]:
        """Time-stretch audio by ``factor`` (>1 = faster).

        Uses librosa's phase-vocoder so pitch is preserved.

        Args:
            audio:       Mono audio.
            sample_rate: Sample rate (preserved on output).
            factor:      Speed multiplier; 1.5 = 50% faster.

        Returns:
            ``(stretched, sample_rate)``.
        """
        if factor <= 0:
            raise ValueError(f"factor must be > 0, got {factor!r}")
        if factor == 1.0:
            return audio, sample_rate

        import librosa  # local import keeps cold-start fast

        stretched = librosa.effects.time_stretch(audio, rate=factor)
        return stretched, sample_rate

    # ------------------------------------------------------------------
    # Resample
    # ------------------------------------------------------------------
    def resample(
        self,
        audio: np.ndarray,
        sample_rate: int,
        target_rate: int,
    ) -> tuple[np.ndarray, int]:
        """Resample to ``target_rate`` Hz. No-op if already at target."""
        if target_rate == sample_rate:
            return audio, sample_rate
        if target_rate <= 0:
            raise ValueError(f"target_rate must be > 0, got {target_rate!r}")

        import librosa

        resampled = librosa.resample(audio, orig_sr=sample_rate, target_sr=target_rate)
        return resampled, target_rate

    # ------------------------------------------------------------------
    # Convenience: load → perturb → save
    # ------------------------------------------------------------------
    def perturb_file(
        self,
        src: str | Path,
        dst: str | Path,
        *,
        snr_db: float | None = None,
        speed: float | None = None,
        target_rate: int | None = None,
    ) -> dict[str, Any]:
        """Read ``src``, apply selected perturbations in a fixed order, write to ``dst``.

        Order: noise → speed → resample. Returns a small dict describing
        what was applied (used by the runner to fill in sample metadata).
        """
        import librosa
        import soundfile as sf

        audio, sr = librosa.load(str(src), sr=None, mono=True)
        applied: dict[str, Any] = {}

        if snr_db is not None:
            audio = self.add_noise(audio, sr, snr_db)
            applied["snr_db"] = snr_db
        if speed is not None and speed != 1.0:
            audio, sr = self.change_speed(audio, sr, speed)
            applied["speed_factor"] = speed
        if target_rate is not None and target_rate != sr:
            audio, sr = self.resample(audio, sr, target_rate)
            applied["sample_rate"] = target_rate

        dst_path = Path(dst)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst_path, audio, sr)
        return applied
