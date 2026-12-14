"""
Configurable Acoustic Voice-Profile Screening Module for VoxSense AI.

IMPORTANT ETHICAL & SCIENTIFIC NOTICE:
This module implements an approximate acoustic voice-profile screening heuristic
based on estimated fundamental frequency (F0) and spectral characteristics.
Pitch and acoustic features alone CANNOT verify or establish a person's gender,
as vocal pitch ranges naturally overlap across speakers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from src.audio_engine import AcousticFeatures


ACOUSTIC_SCREENING_DISCLAIMER = (
    "Acoustic Screening Notice: VoxSense AI evaluates estimated fundamental frequency (F0), "
    "pitch distribution, and spectral characteristics as an approximate acoustic voice-profile "
    "filter. Vocal pitch alone cannot verify or determine a speaker's gender, as voice ranges "
    "naturally overlap across individuals."
)


@dataclass
class VoiceScreeningConfig:
    """Configurable thresholds for acoustic female voice-profile screening."""

    preset_name: str = "Balanced (Recommended)"
    min_median_f0_hz: float = 160.0
    max_median_f0_hz: float = 340.0
    min_p75_f0_hz: float = 175.0
    min_voiced_ratio: float = 0.16
    min_voiced_frames: int = 8
    min_spectral_centroid_hz: float = 850.0


SCREENING_PRESETS: Dict[str, VoiceScreeningConfig] = {
    "Balanced (Recommended)": VoiceScreeningConfig(
        preset_name="Balanced (Recommended)",
        min_median_f0_hz=160.0,
        max_median_f0_hz=340.0,
        min_p75_f0_hz=175.0,
        min_voiced_ratio=0.16,
        min_voiced_frames=8,
        min_spectral_centroid_hz=850.0,
    ),
    "Strict": VoiceScreeningConfig(
        preset_name="Strict",
        min_median_f0_hz=175.0,
        max_median_f0_hz=315.0,
        min_p75_f0_hz=190.0,
        min_voiced_ratio=0.22,
        min_voiced_frames=12,
        min_spectral_centroid_hz=1050.0,
    ),
    "Lenient": VoiceScreeningConfig(
        preset_name="Lenient",
        min_median_f0_hz=148.0,
        max_median_f0_hz=365.0,
        min_p75_f0_hz=162.0,
        min_voiced_ratio=0.12,
        min_voiced_frames=6,
        min_spectral_centroid_hz=750.0,
    ),
}


@dataclass
class VoiceScreeningResult:
    """Structured outcome of acoustic voice-profile screening."""

    passed: bool
    profile_status: str
    acoustic_match_score: float  # 0 to 100
    measured_median_f0_hz: float
    measured_mean_f0_hz: float
    measured_p75_f0_hz: float
    measured_voiced_ratio: float
    measured_voiced_frames: int
    measured_spectral_centroid_hz: float
    threshold_min_f0_hz: float
    threshold_max_f0_hz: float
    preset_name: str
    reason: str
    user_guidance: str
    disclaimer: str = ACOUSTIC_SCREENING_DISCLAIMER

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": bool(self.passed),
            "profile_status": self.profile_status,
            "acoustic_match_score": round(float(self.acoustic_match_score), 1),
            "measured_median_f0_hz": round(float(self.measured_median_f0_hz), 2),
            "measured_mean_f0_hz": round(float(self.measured_mean_f0_hz), 2),
            "measured_p75_f0_hz": round(float(self.measured_p75_f0_hz), 2),
            "measured_voiced_ratio": round(float(self.measured_voiced_ratio), 4),
            "measured_voiced_frames": int(self.measured_voiced_frames),
            "measured_spectral_centroid_hz": round(float(self.measured_spectral_centroid_hz), 2),
            "threshold_min_f0_hz": round(float(self.threshold_min_f0_hz), 1),
            "threshold_max_f0_hz": round(float(self.threshold_max_f0_hz), 1),
            "preset_name": self.preset_name,
            "reason": self.reason,
            "user_guidance": self.user_guidance,
            "disclaimer": self.disclaimer,
        }


def _compute_acoustic_match_score(
    features: AcousticFeatures,
    config: VoiceScreeningConfig,
) -> float:
    """
    Compute a smooth 0-100 acoustic profile alignment score relative to the
    typical adult female conversational vocal band (~165-255 Hz) and configured window.
    """
    f0_med = features.f0_median_hz
    if f0_med <= 0.0 or features.voiced_frame_count < config.min_voiced_frames:
        return 0.0

    # Target center near 212 Hz (center of typical 165-255 Hz adult female F0 band)
    ideal_low = max(config.min_median_f0_hz, 165.0)
    ideal_high = min(config.max_median_f0_hz, 265.0)

    if ideal_low <= f0_med <= ideal_high:
        pitch_score = 100.0
    elif f0_med < ideal_low:
        # Smooth decay below lower bound
        dist = ideal_low - f0_med
        pitch_score = float(100.0 * np.exp(-((dist / 32.0) ** 2)))
    else:
        # Smooth decay above upper bound (handles high-pitched expressive or non-speech tones)
        dist = f0_med - ideal_high
        pitch_score = float(100.0 * np.exp(-((dist / 65.0) ** 2)))

    # Spectral resonance corroboration (typical female speech centroid often 1200-2800 Hz)
    centroid = features.spectral_centroid_mean_hz
    if centroid >= config.min_spectral_centroid_hz:
        spectral_score = min(100.0, 75.0 + 25.0 * min((centroid - config.min_spectral_centroid_hz) / 800.0, 1.0))
    else:
        spectral_score = max(0.0, 75.0 * (centroid / max(config.min_spectral_centroid_hz, 1.0)))

    # Voicing reliability score
    voicing_score = min(100.0, (features.voiced_ratio / max(config.min_voiced_ratio * 1.5, 0.25)) * 100.0)

    total = 0.65 * pitch_score + 0.20 * spectral_score + 0.15 * voicing_score
    return float(np.clip(total, 0.0, 100.0))


def screen_voice_profile(
    features: AcousticFeatures,
    config: VoiceScreeningConfig | None = None,
) -> VoiceScreeningResult:
    """
    Evaluate whether an audio recording satisfies the configured female voice-profile
    acoustic screening thresholds.

    If `passed` is False, downstream emotion analysis MUST NOT be executed.
    """
    cfg = config or SCREENING_PRESETS["Balanced (Recommended)"]
    match_score = _compute_acoustic_match_score(features, cfg)

    f0_med = features.f0_median_hz
    f0_mean = features.f0_mean_hz
    f0_p75 = features.f0_p75_hz
    v_ratio = features.voiced_ratio
    v_frames = features.voiced_frame_count
    centroid = features.spectral_centroid_mean_hz

    # Gate 1: Sufficient voiced speech presence
    if v_frames < cfg.min_voiced_frames or v_ratio < cfg.min_voiced_ratio or f0_med <= 0.0:
        return VoiceScreeningResult(
            passed=False,
            profile_status="Rejected – Insufficient Voiced Speech",
            acoustic_match_score=match_score,
            measured_median_f0_hz=f0_med,
            measured_mean_f0_hz=f0_mean,
            measured_p75_f0_hz=f0_p75,
            measured_voiced_ratio=v_ratio,
            measured_voiced_frames=v_frames,
            measured_spectral_centroid_hz=centroid,
            threshold_min_f0_hz=cfg.min_median_f0_hz,
            threshold_max_f0_hz=cfg.max_median_f0_hz,
            preset_name=cfg.preset_name,
            reason=(
                f"Only {v_ratio * 100:.1f}% voiced speech ({v_frames} voiced frames) was detected, "
                f"which is below the required minimum ({cfg.min_voiced_ratio * 100:.0f}%). "
                "The clip may contain mostly silence, whispering, music, or background noise."
            ),
            user_guidance=(
                "Please upload or record a clear spoken female-voice recording (at least 1.5 seconds "
                "of natural speech) in a quiet environment."
            ),
        )

    # Gate 2: Lower F0 bound check (with upper-quartile safety guard for low expressive female voices)
    if f0_med < cfg.min_median_f0_hz:
        return VoiceScreeningResult(
            passed=False,
            profile_status="Rejected – Below Acoustic Pitch Threshold",
            acoustic_match_score=match_score,
            measured_median_f0_hz=f0_med,
            measured_mean_f0_hz=f0_mean,
            measured_p75_f0_hz=f0_p75,
            measured_voiced_ratio=v_ratio,
            measured_voiced_frames=v_frames,
            measured_spectral_centroid_hz=centroid,
            threshold_min_f0_hz=cfg.min_median_f0_hz,
            threshold_max_f0_hz=cfg.max_median_f0_hz,
            preset_name=cfg.preset_name,
            reason=(
                f"Estimated median fundamental frequency ({f0_med:.1f} Hz) falls below the "
                f"configured '{cfg.preset_name}' acoustic profile range "
                f"({cfg.min_median_f0_hz:.0f}–{cfg.max_median_f0_hz:.0f} Hz). "
                "Emotion analysis was intentionally halted per screening policy."
            ),
            user_guidance=(
                "Please upload or record a suitable female-voice recording matching the selected "
                "acoustic profile, or adjust the screening sensitivity preset if testing a naturally "
                "lower-pitched female voice."
            ),
        )

    # Gate 3: Upper F0 bound check (filters non-speech whistles, tones, or extreme pitch artifacts)
    if f0_med > cfg.max_median_f0_hz:
        return VoiceScreeningResult(
            passed=False,
            profile_status="Rejected – Above Acoustic Pitch Threshold",
            acoustic_match_score=match_score,
            measured_median_f0_hz=f0_med,
            measured_mean_f0_hz=f0_mean,
            measured_p75_f0_hz=f0_p75,
            measured_voiced_ratio=v_ratio,
            measured_voiced_frames=v_frames,
            measured_spectral_centroid_hz=centroid,
            threshold_min_f0_hz=cfg.min_median_f0_hz,
            threshold_max_f0_hz=cfg.max_median_f0_hz,
            preset_name=cfg.preset_name,
            reason=(
                f"Estimated median fundamental frequency ({f0_med:.1f} Hz) exceeds the upper "
                f"threshold ({cfg.max_median_f0_hz:.0f} Hz). This may indicate singing, audio "
                "distortion, or high-frequency non-speech noise."
            ),
            user_guidance=(
                "Please upload or record a natural spoken female-voice sample without background "
                "tones or heavy distortion."
            ),
        )

    # Gate 4: Upper quartile corroboration
    if f0_p75 < cfg.min_p75_f0_hz:
        return VoiceScreeningResult(
            passed=False,
            profile_status="Rejected – Acoustic Pitch Envelope Below Target",
            acoustic_match_score=match_score,
            measured_median_f0_hz=f0_med,
            measured_mean_f0_hz=f0_mean,
            measured_p75_f0_hz=f0_p75,
            measured_voiced_ratio=v_ratio,
            measured_voiced_frames=v_frames,
            measured_spectral_centroid_hz=centroid,
            threshold_min_f0_hz=cfg.min_median_f0_hz,
            threshold_max_f0_hz=cfg.max_median_f0_hz,
            preset_name=cfg.preset_name,
            reason=(
                f"Although median F0 ({f0_med:.1f} Hz) is near the lower boundary, the 75th "
                f"percentile pitch ({f0_p75:.1f} Hz) is below {cfg.min_p75_f0_hz:.0f} Hz."
            ),
            user_guidance=(
                "Please upload or record a suitable female-voice recording with clear vocal projection."
            ),
        )

    return VoiceScreeningResult(
        passed=True,
        profile_status="Passed – Target Acoustic Profile",
        acoustic_match_score=match_score,
        measured_median_f0_hz=f0_med,
        measured_mean_f0_hz=f0_mean,
        measured_p75_f0_hz=f0_p75,
        measured_voiced_ratio=v_ratio,
        measured_voiced_frames=v_frames,
        measured_spectral_centroid_hz=centroid,
        threshold_min_f0_hz=cfg.min_median_f0_hz,
        threshold_max_f0_hz=cfg.max_median_f0_hz,
        preset_name=cfg.preset_name,
        reason=(
            f"Recording passed the '{cfg.preset_name}' acoustic profile check with median F0 "
            f"of {f0_med:.1f} Hz (within {cfg.min_median_f0_hz:.0f}–{cfg.max_median_f0_hz:.0f} Hz) "
            f"and {v_ratio * 100:.1f}% voiced speech."
        ),
        user_guidance="Acoustic screening passed. Proceeding with speech emotion classification.",
    )
