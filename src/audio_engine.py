"""
Audio Engine & Acoustic Feature Extraction Module for VoxSense AI.

Supports reliable multi-format audio loading (WAV, FLAC, OGG, MP3, M4A),
MFCC & delta extraction, fundamental frequency (F0) pitch tracking,
spectral descriptors, prosodic energy analysis, and waveform envelope generation.
"""

from __future__ import annotations

import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.preprocessing import AudioValidationError, TARGET_SAMPLE_RATE

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import librosa
except ImportError as exc:
    librosa = None
    _LIBROSA_ERR = exc
else:
    _LIBROSA_ERR = None


SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".m4a")


@dataclass
class AcousticFeatures:
    """Comprehensive acoustic measurements extracted from a conditioned voice signal."""

    duration_sec: float
    sample_rate: int

    # Pitch / Fundamental frequency (F0)
    f0_times: np.ndarray
    f0_contour: np.ndarray
    f0_mean_hz: float
    f0_median_hz: float
    f0_std_hz: float
    f0_min_hz: float
    f0_max_hz: float
    f0_p10_hz: float
    f0_p75_hz: float
    f0_p90_hz: float
    f0_iqr_hz: float
    voiced_ratio: float
    voiced_frame_count: int

    # MFCCs (40 coefficients + deltas)
    mfcc_matrix: np.ndarray  # shape (40, frames)
    mfcc_mean: np.ndarray
    mfcc_std: np.ndarray
    mfcc_delta_mean: np.ndarray
    mfcc_delta_std: np.ndarray
    mfcc_delta2_mean: np.ndarray
    mfcc_delta2_std: np.ndarray

    # Spectral & Frequency descriptors
    spectral_centroid_mean_hz: float
    spectral_centroid_std_hz: float
    spectral_bandwidth_mean_hz: float
    spectral_rolloff_mean_hz: float
    spectral_flatness_mean: float
    zcr_mean: float
    zcr_std: float
    harmonic_ratio: float

    # Energy & Rhythm / Prosody
    rms_curve: np.ndarray
    rms_times: np.ndarray
    rms_mean: float
    rms_std: float
    rms_db: float
    energy_dynamic_range_db: float
    onset_rate_per_sec: float
    tempo_bpm: float

    def to_summary_dict(self) -> Dict[str, float]:
        """Return JSON-serializable scalar acoustic metrics for UI display and reports."""
        summary: Dict[str, float] = {
            "duration_sec": round(float(self.duration_sec), 3),
            "sample_rate_hz": int(self.sample_rate),
            "f0_median_hz": round(float(self.f0_median_hz), 2),
            "f0_mean_hz": round(float(self.f0_mean_hz), 2),
            "f0_std_hz": round(float(self.f0_std_hz), 2),
            "f0_min_hz": round(float(self.f0_min_hz), 2),
            "f0_max_hz": round(float(self.f0_max_hz), 2),
            "f0_p10_hz": round(float(self.f0_p10_hz), 2),
            "f0_p75_hz": round(float(self.f0_p75_hz), 2),
            "f0_p90_hz": round(float(self.f0_p90_hz), 2),
            "f0_iqr_hz": round(float(self.f0_iqr_hz), 2),
            "voiced_ratio": round(float(self.voiced_ratio), 4),
            "voiced_frame_count": int(self.voiced_frame_count),
            "spectral_centroid_mean_hz": round(float(self.spectral_centroid_mean_hz), 2),
            "spectral_centroid_std_hz": round(float(self.spectral_centroid_std_hz), 2),
            "spectral_bandwidth_mean_hz": round(float(self.spectral_bandwidth_mean_hz), 2),
            "spectral_rolloff_mean_hz": round(float(self.spectral_rolloff_mean_hz), 2),
            "spectral_flatness_mean": round(float(self.spectral_flatness_mean), 5),
            "zcr_mean": round(float(self.zcr_mean), 5),
            "zcr_std": round(float(self.zcr_std), 5),
            "harmonic_ratio": round(float(self.harmonic_ratio), 4),
            "rms_mean": round(float(self.rms_mean), 5),
            "rms_std": round(float(self.rms_std), 5),
            "rms_db": round(float(self.rms_db), 2),
            "energy_dynamic_range_db": round(float(self.energy_dynamic_range_db), 2),
            "onset_rate_per_sec": round(float(self.onset_rate_per_sec), 2),
            "tempo_bpm": round(float(self.tempo_bpm), 1),
        }
        for idx in range(min(13, len(self.mfcc_mean))):
            summary[f"mfcc_{idx + 1}_mean"] = round(float(self.mfcc_mean[idx]), 3)
        return summary


def _require_librosa() -> None:
    if librosa is None:
        raise ImportError(
            "librosa is required for audio feature extraction. "
            "Run `pip install -r requirements.txt`."
        ) from _LIBROSA_ERR


def load_audio_from_bytes(
    audio_bytes: bytes,
    filename: str = "recording.wav",
) -> Tuple[np.ndarray, int]:
    """
    Decode raw audio bytes from an uploaded file or microphone capture.

    Uses soundfile first (fast native WAV/FLAC/OGG decoding on Windows without ffmpeg),
    and falls back to librosa for MP3/M4A formats.
    """
    if not audio_bytes:
        raise AudioValidationError("Audio payload is empty.")

    suffix = Path(filename).suffix.lower() or ".wav"

    # Attempt fast native decoding via soundfile first
    if sf is not None:
        try:
            with io.BytesIO(audio_bytes) as bio:
                y, sr = sf.read(bio, dtype="float32", always_2d=False)
            if y is not None and np.asarray(y).size > 0:
                return np.asarray(y, dtype=np.float32), int(sr)
        except Exception:
            pass

    # Fallback via temporary file + librosa (supports MP3/M4A if ffmpeg/audioread is available)
    _require_librosa()
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        y, sr = librosa.load(tmp_path, sr=None, mono=True)
        return np.asarray(y, dtype=np.float32), int(sr)
    except Exception as exc:
        raise AudioValidationError(
            f"Could not decode '{filename}'. WAV, FLAC, and OGG work natively on Windows; "
            f"for MP3 or M4A files, ensure FFmpeg is installed and on your PATH. Details: {exc}"
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_audio_from_path(filepath: str | Path) -> Tuple[np.ndarray, int]:
    """Load an audio file from disk."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    return load_audio_from_bytes(path.read_bytes(), filename=path.name)


def audio_to_wav_bytes(y: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> bytes:
    """Serialize a float32 waveform to PCM-16 WAV bytes for playback or export."""
    buffer = io.BytesIO()
    if sf is not None:
        sf.write(buffer, np.asarray(y, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
        return buffer.getvalue()

    # Pure scipy fallback
    from scipy.io import wavfile

    clipped = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    wavfile.write(buffer, sr, pcm16)
    return buffer.getvalue()


def extract_pitch_contour(
    y: np.ndarray,
    sr: int,
    fmin: float = 65.0,
    fmax: float = 500.0,
    frame_length: int = 2048,
    hop_length: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate fundamental frequency (F0) contour using probabilistic YIN (pYIN)
    with a graceful YIN fallback for very short signals.
    """
    _require_librosa()
    effective_frame_len = min(frame_length, max(512, 2 ** int(np.floor(np.log2(max(len(y), 512))))))

    try:
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=effective_frame_len,
            hop_length=hop_length,
        )
        voiced_mask = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0)
        # Filter out low-confidence noise pitch spikes
        if voiced_prob is not None:
            voiced_mask = voiced_mask & (np.asarray(voiced_prob) >= 0.15)
        f0_clean = np.where(voiced_mask, f0, np.nan).astype(np.float32)
    except Exception:
        f0_raw = librosa.yin(
            y,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=effective_frame_len,
            hop_length=hop_length,
        )
        # Gate by frame RMS to suppress unvoiced silence frames
        rms = librosa.feature.rms(y=y, frame_length=effective_frame_len, hop_length=hop_length)[0]
        min_len = min(len(f0_raw), len(rms))
        f0_raw = f0_raw[:min_len]
        rms = rms[:min_len]
        thresh = max(float(np.percentile(rms, 35)), 1e-4)
        voiced_mask = (rms >= thresh) & (f0_raw > fmin * 1.02) & (f0_raw < fmax * 0.98)
        f0_clean = np.where(voiced_mask, f0_raw, np.nan).astype(np.float32)

    times = librosa.times_like(f0_clean, sr=sr, hop_length=hop_length).astype(np.float32)
    return times, f0_clean, voiced_mask


def extract_acoustic_features(
    y: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mfcc: int = 40,
) -> AcousticFeatures:
    """Extract MFCC, pitch (F0), spectral, energy, and prosodic features from speech."""
    _require_librosa()
    y = np.asarray(y, dtype=np.float32)
    duration_sec = len(y) / float(sr)
    hop_length = 256
    n_fft = min(2048, max(512, 2 ** int(np.floor(np.log2(max(len(y), 512))))))

    # 1. Pitch (F0) contour
    f0_times, f0_contour, voiced_mask = extract_pitch_contour(
        y, sr=sr, fmin=65.0, fmax=500.0, frame_length=n_fft, hop_length=hop_length
    )
    valid_f0 = f0_contour[np.isfinite(f0_contour)]
    voiced_frame_count = int(valid_f0.size)
    voiced_ratio = float(voiced_frame_count / max(len(f0_contour), 1))

    if voiced_frame_count >= 3:
        f0_mean = float(np.mean(valid_f0))
        f0_median = float(np.median(valid_f0))
        f0_std = float(np.std(valid_f0))
        f0_min = float(np.min(valid_f0))
        f0_max = float(np.max(valid_f0))
        f0_p10 = float(np.percentile(valid_f0, 10))
        f0_p75 = float(np.percentile(valid_f0, 75))
        f0_p90 = float(np.percentile(valid_f0, 90))
        f0_iqr = float(np.percentile(valid_f0, 75) - np.percentile(valid_f0, 25))
    else:
        f0_mean = f0_median = f0_std = f0_min = f0_max = 0.0
        f0_p10 = f0_p75 = f0_p90 = f0_iqr = 0.0

    # 2. MFCCs + Delta + Delta-Delta
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
    delta_width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else max(3, mfcc.shape[1] - 1))
    if mfcc.shape[1] >= 3:
        mfcc_delta = librosa.feature.delta(mfcc, width=max(3, delta_width))
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2, width=max(3, delta_width))
    else:
        mfcc_delta = np.zeros_like(mfcc)
        mfcc_delta2 = np.zeros_like(mfcc)

    # 3. Spectral descriptors
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)[0]

    # Harmonic-to-percussive ratio as vocal clarity indicator
    try:
        y_harm, y_perc = librosa.effects.hpss(y)
        harm_e = float(np.mean(y_harm**2))
        perc_e = float(np.mean(y_perc**2))
        harmonic_ratio = float(harm_e / (harm_e + perc_e + 1e-10))
    except Exception:
        harmonic_ratio = 0.5

    # 4. Energy & Prosody
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    rms_times = librosa.times_like(rms, sr=sr, hop_length=hop_length).astype(np.float32)
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    rms_db = float(20.0 * np.log10(max(rms_mean, 1e-8)))

    rms_db_frames = 20.0 * np.log10(np.maximum(rms, 1e-7))
    energy_dynamic_range_db = float(
        np.percentile(rms_db_frames, 95) - np.percentile(rms_db_frames, 15)
    )

    # Rhythmic / expressive vocal onset rate
    try:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
        onsets = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=sr, hop_length=hop_length
        )
        onset_rate = float(len(onsets) / max(duration_sec, 0.25))
        tempo_arr = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
        tempo_bpm = float(np.atleast_1d(tempo_arr)[0]) if tempo_arr is not None else 0.0
    except Exception:
        onset_rate = 0.0
        tempo_bpm = 0.0

    return AcousticFeatures(
        duration_sec=duration_sec,
        sample_rate=sr,
        f0_times=f0_times,
        f0_contour=f0_contour,
        f0_mean_hz=f0_mean,
        f0_median_hz=f0_median,
        f0_std_hz=f0_std,
        f0_min_hz=f0_min,
        f0_max_hz=f0_max,
        f0_p10_hz=f0_p10,
        f0_p75_hz=f0_p75,
        f0_p90_hz=f0_p90,
        f0_iqr_hz=f0_iqr,
        voiced_ratio=voiced_ratio,
        voiced_frame_count=voiced_frame_count,
        mfcc_matrix=mfcc.astype(np.float32),
        mfcc_mean=np.mean(mfcc, axis=1).astype(np.float32),
        mfcc_std=np.std(mfcc, axis=1).astype(np.float32),
        mfcc_delta_mean=np.mean(mfcc_delta, axis=1).astype(np.float32),
        mfcc_delta_std=np.std(mfcc_delta, axis=1).astype(np.float32),
        mfcc_delta2_mean=np.mean(mfcc_delta2, axis=1).astype(np.float32),
        mfcc_delta2_std=np.std(mfcc_delta2, axis=1).astype(np.float32),
        spectral_centroid_mean_hz=float(np.mean(centroid)),
        spectral_centroid_std_hz=float(np.std(centroid)),
        spectral_bandwidth_mean_hz=float(np.mean(bandwidth)),
        spectral_rolloff_mean_hz=float(np.mean(rolloff)),
        spectral_flatness_mean=float(np.mean(flatness)),
        zcr_mean=float(np.mean(zcr)),
        zcr_std=float(np.std(zcr)),
        harmonic_ratio=harmonic_ratio,
        rms_curve=rms.astype(np.float32),
        rms_times=rms_times,
        rms_mean=rms_mean,
        rms_std=rms_std,
        rms_db=rms_db,
        energy_dynamic_range_db=energy_dynamic_range_db,
        onset_rate_per_sec=onset_rate,
        tempo_bpm=tempo_bpm,
    )


def build_feature_vector(features: AcousticFeatures) -> np.ndarray:
    """
    Assemble a deterministic 259-dimensional acoustic feature vector for PyTorch MLP
    and Scikit-learn training/inference pipelines.
    """
    scalar_stats = np.array(
        [
            features.f0_mean_hz,
            features.f0_median_hz,
            features.f0_std_hz,
            features.f0_min_hz,
            features.f0_max_hz,
            features.f0_p10_hz,
            features.f0_p75_hz,
            features.f0_p90_hz,
            features.f0_iqr_hz,
            features.voiced_ratio,
            features.spectral_centroid_mean_hz,
            features.spectral_centroid_std_hz,
            features.spectral_bandwidth_mean_hz,
            features.spectral_rolloff_mean_hz,
            features.spectral_flatness_mean,
            features.zcr_mean,
            features.zcr_std,
            features.harmonic_ratio,
            features.rms_db,
        ],
        dtype=np.float32,
    )
    vec = np.concatenate(
        [
            features.mfcc_mean,
            features.mfcc_std,
            features.mfcc_delta_mean,
            features.mfcc_delta_std,
            features.mfcc_delta2_mean,
            features.mfcc_delta2_std,
            scalar_stats,
        ]
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def get_waveform_envelope(
    y: np.ndarray,
    sr: int,
    num_points: int = 900,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Downsample a waveform into upper/lower peak envelopes for smooth interactive charts.

    Returns:
        (time_axis_sec, upper_envelope, lower_envelope)
    """
    y = np.asarray(y, dtype=np.float32)
    n = len(y)
    if n == 0:
        return np.array([0.0]), np.array([0.0]), np.array([0.0])

    if n <= num_points:
        times = np.linspace(0.0, n / float(sr), num=n, dtype=np.float32)
        return times, y, y

    chunk_size = n // num_points
    trimmed_len = chunk_size * num_points
    reshaped = y[:trimmed_len].reshape(num_points, chunk_size)
    upper = np.max(reshaped, axis=1)
    lower = np.min(reshaped, axis=1)
    times = np.linspace(0.0, trimmed_len / float(sr), num=num_points, dtype=np.float32)
    return times, upper, lower


def compute_mel_spectrogram_db(
    y: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mels: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a log-Mel spectrogram (dB) for acoustic visualization."""
    _require_librosa()
    hop_length = 256
    mel = librosa.feature.melspectrogram(
        y=np.asarray(y, dtype=np.float32),
        sr=sr,
        n_mels=n_mels,
        hop_length=hop_length,
        fmax=sr // 2,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    times = librosa.times_like(mel_db, sr=sr, hop_length=hop_length)
    freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=sr / 2.0)
    return times, freqs, mel_db
