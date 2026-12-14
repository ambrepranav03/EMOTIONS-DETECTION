"""
Audio Preprocessing Module for VoxSense AI.

Handles audio validation, mono conversion, resampling, DC offset removal,
high-pass rumble filtering, STFT spectral noise gating, silence trimming,
and loudness normalization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt

try:
    import librosa
except ImportError as exc:
    librosa = None
    _LIBROSA_IMPORT_ERROR = exc
else:
    _LIBROSA_IMPORT_ERROR = None


TARGET_SAMPLE_RATE = 16000
MIN_AUDIO_DURATION_SEC = 0.5
MAX_AUDIO_DURATION_SEC = 120.0
MIN_SPEECH_DURATION_SEC = 0.35


class AudioValidationError(ValueError):
    """Raised when an audio signal fails validation or contains no usable speech."""


@dataclass
class PreprocessingConfig:
    """Configuration parameters for audio conditioning and cleanup."""

    target_sr: int = TARGET_SAMPLE_RATE
    highpass_hz: float = 70.0
    enable_noise_reduction: bool = True
    noise_gate_strength: float = 0.75
    trim_top_db: float = 28.0
    target_rms_db: float = -20.0
    max_peak: float = 0.98
    min_duration_sec: float = MIN_AUDIO_DURATION_SEC
    max_duration_sec: float = MAX_AUDIO_DURATION_SEC


@dataclass
class PreprocessedAudio:
    """Container holding raw and conditioned audio plus quality telemetry."""

    raw_audio: np.ndarray
    raw_sr: int
    clean_audio: np.ndarray
    sr: int
    original_duration: float
    trimmed_duration: float
    silence_ratio: float
    leading_silence_sec: float
    trailing_silence_sec: float
    estimated_snr_db: float
    rms_db: float
    peak_amplitude: float
    clipping_ratio: float
    warnings: List[str] = field(default_factory=list)


def _require_librosa() -> None:
    if librosa is None:
        raise ImportError(
            "librosa is required for audio preprocessing. "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from _LIBROSA_IMPORT_ERROR


def sanitize_and_mono(y: np.ndarray) -> np.ndarray:
    """Convert audio array to 1D float32 mono and replace non-finite samples."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.size == 0:
        raise AudioValidationError("The provided audio recording is empty.")

    if arr.ndim > 1:
        # Librosa typically returns (channels, samples), soundfile returns (samples, channels)
        if arr.shape[0] < arr.shape[-1] and arr.shape[0] <= 8:
            arr = np.mean(arr, axis=0, dtype=np.float32)
        else:
            arr = np.mean(arr, axis=-1, dtype=np.float32)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Normalize integer-like ranges if caller passed unscaled samples
    max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if max_abs > 1.5:
        arr = arr / max_abs

    return arr


def remove_dc_offset(y: np.ndarray) -> np.ndarray:
    """Center the waveform around zero amplitude."""
    return (y - float(np.mean(y))).astype(np.float32)


def apply_highpass_filter(y: np.ndarray, sr: int, cutoff_hz: float = 70.0) -> np.ndarray:
    """Apply a zero-phase Butterworth high-pass filter to attenuate mic rumble and hum."""
    if cutoff_hz <= 0.0 or sr <= 2 * cutoff_hz or len(y) < 32:
        return y.astype(np.float32)

    nyquist = 0.5 * sr
    norm_cutoff = min(max(cutoff_hz / nyquist, 1e-4), 0.99)
    sos = butter(N=4, Wn=norm_cutoff, btype="highpass", output="sos")
    try:
        filtered = sosfiltfilt(sos, y)
    except ValueError:
        return y.astype(np.float32)
    return filtered.astype(np.float32)


def reduce_stationary_noise(
    y: np.ndarray,
    sr: int,
    strength: float = 0.75,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> Tuple[np.ndarray, float]:
    """
    Apply gentle STFT spectral gating using the quietest 15% of frames as a noise floor estimate.

    Returns:
        Tuple of (denoised_signal, estimated_snr_db).
    """
    _require_librosa()
    if len(y) < n_fft:
        return y.astype(np.float32), 20.0

    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)
    phase = np.angle(stft)

    frame_energy = np.mean(magnitude**2, axis=0)
    if frame_energy.size < 4:
        return y.astype(np.float32), 20.0

    noise_threshold = np.percentile(frame_energy, 15)
    speech_threshold = np.percentile(frame_energy, 85)

    noise_frames = magnitude[:, frame_energy <= max(noise_threshold, 1e-12)]
    if noise_frames.shape[1] == 0:
        noise_profile = np.percentile(magnitude, 10, axis=1, keepdims=True)
    else:
        noise_profile = np.median(noise_frames, axis=1, keepdims=True)

    # Estimate broad-band SNR before attenuation
    noise_power = float(np.mean(noise_profile**2)) + 1e-10
    speech_power = float(max(speech_threshold, noise_power))
    estimated_snr_db = float(np.clip(10.0 * np.log10(speech_power / noise_power), 0.0, 45.0))

    # Smooth Wiener-like spectral attenuation mask that preserves vocal formants
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return y.astype(np.float32), estimated_snr_db

    over_subtraction = 1.0 + 1.2 * strength
    noise_floor_ratio = 0.15  # Keep gentle floor to avoid musical artifacts
    gain = 1.0 - over_subtraction * (noise_profile / (magnitude + 1e-8))
    gain = np.clip(gain, noise_floor_ratio, 1.0)

    cleaned_stft = (magnitude * gain) * np.exp(1j * phase)
    cleaned = librosa.istft(cleaned_stft, hop_length=hop_length, length=len(y))
    return cleaned.astype(np.float32), estimated_snr_db


def trim_and_analyze_silence(
    y: np.ndarray,
    sr: int,
    top_db: float = 28.0,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Trim leading and trailing silence and compute silence telemetry.

    Returns:
        (trimmed_audio, silence_ratio, leading_silence_sec, trailing_silence_sec)
    """
    _require_librosa()
    total_len = len(y)
    if total_len == 0:
        return y, 1.0, 0.0, 0.0

    trimmed, idx = librosa.effects.trim(y, top_db=top_db, frame_length=1024, hop_length=256)
    start_sample, end_sample = int(idx[0]), int(idx[1])

    leading_sec = start_sample / float(sr)
    trailing_sec = max(0, total_len - end_sample) / float(sr)

    # Compute internal + boundary silence fraction via non-silent interval detection
    intervals = librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=256)
    active_samples = int(sum(end - start for start, end in intervals))
    silence_ratio = float(np.clip(1.0 - (active_samples / float(total_len)), 0.0, 1.0))

    # Keep small natural margins (80ms) around speech edges so plosives are not clipped
    pad = int(0.08 * sr)
    padded_start = max(0, start_sample - pad)
    padded_end = min(total_len, end_sample + pad)
    trimmed_padded = y[padded_start:padded_end]

    if len(trimmed_padded) < int(MIN_SPEECH_DURATION_SEC * sr):
        # Fall back to original signal if aggressive trimming removed too much
        trimmed_padded = y

    return trimmed_padded.astype(np.float32), silence_ratio, leading_sec, trailing_sec


def normalize_audio(
    y: np.ndarray,
    target_rms_db: float = -20.0,
    max_peak: float = 0.98,
) -> Tuple[np.ndarray, float, float]:
    """Normalize speech loudness toward target RMS dBFS with safe peak limiting."""
    rms = float(np.sqrt(np.mean(y**2)) + 1e-10)
    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = target_rms / rms

    # Prevent extreme amplification of near-silent recordings
    gain = float(np.clip(gain, 0.1, 25.0))
    scaled = y * gain

    peak = float(np.max(np.abs(scaled)) + 1e-10)
    if peak > max_peak:
        scaled = scaled * (max_peak / peak)
        peak = max_peak

    final_rms = float(np.sqrt(np.mean(scaled**2)) + 1e-10)
    final_rms_db = float(20.0 * np.log10(final_rms))
    return scaled.astype(np.float32), final_rms_db, peak


def preprocess_audio(
    y: np.ndarray,
    sr: int,
    config: Optional[PreprocessingConfig] = None,
) -> PreprocessedAudio:
    """
    Execute the complete VoxSense AI audio preprocessing pipeline.

    Steps:
        1. Mono downmix & NaN/Inf sanitization
        2. Duration & energy validation
        3. Resampling to target_sr (16 kHz)
        4. DC offset removal & high-pass rumble filtering
        5. STFT spectral noise reduction & SNR estimation
        6. Silence trimming & silence ratio analysis
        7. RMS loudness normalization with peak safety limiter
    """
    _require_librosa()
    cfg = config or PreprocessingConfig()
    warnings_list: List[str] = []

    if sr <= 0:
        raise AudioValidationError(f"Invalid sample rate: {sr} Hz.")

    raw_mono = sanitize_and_mono(y)
    original_duration = len(raw_mono) / float(sr)

    if original_duration < cfg.min_duration_sec:
        raise AudioValidationError(
            f"Recording is too short ({original_duration:.2f}s). "
            f"Please provide at least {cfg.min_duration_sec:.1f} seconds of clear speech."
        )

    if original_duration > cfg.max_duration_sec:
        raise AudioValidationError(
            f"Recording exceeds the maximum allowed length ({original_duration:.1f}s > "
            f"{cfg.max_duration_sec:.0f}s). Please trim the clip and try again."
        )

    raw_peak = float(np.max(np.abs(raw_mono)))
    raw_rms = float(np.sqrt(np.mean(raw_mono**2)))
    if raw_peak < 1e-4 or raw_rms < 1e-5:
        raise AudioValidationError(
            "Audio appears completely silent. Check your microphone input or audio file."
        )

    clipping_ratio = float(np.mean(np.abs(raw_mono) >= 0.99))
    if clipping_ratio > 0.02:
        warnings_list.append(
            f"Detected audio clipping on {clipping_ratio * 100:.1f}% of samples; "
            "lowering microphone gain may improve accuracy."
        )

    # Resample to 16 kHz standard speech rate
    if sr != cfg.target_sr:
        work = librosa.resample(raw_mono, orig_sr=sr, target_sr=cfg.target_sr).astype(np.float32)
    else:
        work = raw_mono.copy()

    work = remove_dc_offset(work)
    work = apply_highpass_filter(work, cfg.target_sr, cutoff_hz=cfg.highpass_hz)

    if cfg.enable_noise_reduction:
        work, estimated_snr_db = reduce_stationary_noise(
            work, cfg.target_sr, strength=cfg.noise_gate_strength
        )
    else:
        _, estimated_snr_db = reduce_stationary_noise(work, cfg.target_sr, strength=0.0)

    if estimated_snr_db < 8.0:
        warnings_list.append(
            f"Background noise appears elevated (estimated SNR {estimated_snr_db:.1f} dB). "
            "Recording in a quieter room is recommended."
        )

    trimmed, silence_ratio, lead_sil, trail_sil = trim_and_analyze_silence(
        work, cfg.target_sr, top_db=cfg.trim_top_db
    )
    trimmed_duration = len(trimmed) / float(cfg.target_sr)

    if trimmed_duration < MIN_SPEECH_DURATION_SEC:
        raise AudioValidationError(
            "Insufficient audible speech detected after trimming silence. "
            "Please speak clearly for at least 1 second."
        )

    if silence_ratio > 0.72:
        warnings_list.append(
            f"A large portion of the recording ({silence_ratio * 100:.0f}%) is silent or very quiet."
        )

    clean_audio, rms_db, peak_amp = normalize_audio(
        trimmed, target_rms_db=cfg.target_rms_db, max_peak=cfg.max_peak
    )

    return PreprocessedAudio(
        raw_audio=raw_mono,
        raw_sr=sr,
        clean_audio=clean_audio,
        sr=cfg.target_sr,
        original_duration=original_duration,
        trimmed_duration=trimmed_duration,
        silence_ratio=silence_ratio,
        leading_silence_sec=lead_sil,
        trailing_silence_sec=trail_sil,
        estimated_snr_db=estimated_snr_db,
        rms_db=rms_db,
        peak_amplitude=peak_amp,
        clipping_ratio=clipping_ratio,
        warnings=warnings_list,
    )
