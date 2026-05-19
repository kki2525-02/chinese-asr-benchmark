"""Thin wrappers around ``librosa`` / ``soundfile`` for audio I/O.

Kept separate from the augmenter so callers that only need to read or
inspect audio don't pay for the augmentation imports.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def load_mono(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load an audio file as mono float32 in ``[-1, 1]``.

    Args:
        path:      Audio file path.
        target_sr: If given, resample to this rate. Otherwise keep native.

    Returns:
        ``(audio, sample_rate)``.
    """
    import librosa

    audio, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return audio.astype(np.float32, copy=False), int(sr)


def save_wav(audio: np.ndarray, sample_rate: int, path: str | Path) -> None:
    """Persist mono audio to a 16-bit PCM WAV."""
    import soundfile as sf

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, audio, sample_rate, subtype="PCM_16")


def audio_info(path: str | Path) -> dict[str, Any]:
    """Return ``{"sample_rate", "duration_sec", "channels"}`` without loading samples."""
    import soundfile as sf

    info = sf.info(str(path))
    return {
        "sample_rate": int(info.samplerate),
        "duration_sec": float(info.duration),
        "channels": int(info.channels),
    }


def compute_signal_power(audio: np.ndarray) -> float:
    """Compute the mean-squared power of an audio signal."""
    if audio.size == 0:
        return 0.0
    return float(np.mean(audio.astype(np.float64) ** 2))
