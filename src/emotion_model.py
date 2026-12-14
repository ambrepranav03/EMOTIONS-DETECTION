"""
Speech Emotion Classification & AI Acoustic Explanation Module for VoxSense AI.

Supports:
1. Hugging Face Transformers Wav2Vec2 Speech Emotion Recognition models
   (default: Dpngtm/wav2vec2-emotion-recognition trained on RAVDESS, CREMA-D, TESS, SAVEE)
2. Locally fine-tuned Hugging Face Wav2Vec2 checkpoints in `models/wav2vec2_ser/`
3. Locally trained PyTorch Acoustic MLP checkpoints (`models/acoustic_mlp_ser.pt`)
4. Locally trained Scikit-learn checkpoints (`models/sklearn_ser.joblib`)

Every prediction is generated exclusively from trained model weights and restricted
strictly to the active model's trained emotion labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.audio_engine import AcousticFeatures, build_feature_vector
from src.preprocessing import TARGET_SAMPLE_RATE


DEFAULT_HF_MODEL_ID = "Dpngtm/wav2vec2-emotion-recognition"
ALT_HF_MODEL_ID = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"

EMOTION_CANONICAL_MAP: Dict[str, str] = {
    "hap": "Happy",
    "happy": "Happy",
    "happiness": "Happy",
    "sad": "Sad",
    "sadness": "Sad",
    "ang": "Angry",
    "angry": "Angry",
    "anger": "Angry",
    "neu": "Neutral",
    "neutral": "Neutral",
    "calm": "Calm",
    "fea": "Fearful",
    "fear": "Fearful",
    "fearful": "Fearful",
    "dis": "Disgust",
    "disgust": "Disgust",
    "disgusted": "Disgust",
    "sur": "Surprised",
    "surprise": "Surprised",
    "surprised": "Surprised",
}

EMOTION_PALETTE: Dict[str, str] = {
    "Happy": "#22D3EE",
    "Sad": "#60A5FA",
    "Angry": "#F43F5E",
    "Neutral": "#94A3B8",
    "Calm": "#34D399",
    "Fearful": "#A855F7",
    "Disgust": "#84CC16",
    "Surprised": "#F59E0B",
}

PSYCHOLOGICAL_DISTINCTION_DISCLAIMER = (
    "Acoustic Evidence vs. Psychological Interpretation: This explanation describes measurable "
    "vocal acoustics (pitch, pitch variation, loudness energy, spectral brightness, and speech "
    "rhythm) that statistically align with the predicted vocal emotion category in labelled "
    "speech corpora. It does not infer the speaker's private thoughts, internal emotional state, "
    "personal experiences, or real-world reasons for speaking this way."
)


def canonicalize_emotion_label(raw_label: str) -> str:
    """Normalize raw dataset/model emotion label names without inventing new classes."""
    cleaned = str(raw_label).strip().lower().replace("-", "_").replace(" ", "_")
    return EMOTION_CANONICAL_MAP.get(cleaned, str(raw_label).strip().title())


class AcousticEmotionMLP(nn.Module):
    """
    PyTorch multi-layer perceptron trained on extracted acoustic feature vectors
    (MFCCs + deltas + F0 pitch stats + spectral + energy features).
    """

    def __init__(self, input_dim: int, num_classes: int, hidden_dims: Tuple[int, int] = (256, 128), dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class EmotionExplanation:
    """Evidence-backed acoustic explanation for a speech emotion prediction."""

    evidence_points: List[str]
    narrative: str
    confidence_interpretation: str
    secondary_note: str
    scientific_disclaimer: str = PSYCHOLOGICAL_DISTINCTION_DISCLAIMER

    def to_dict(self) -> Dict[str, object]:
        return {
            "evidence_points": list(self.evidence_points),
            "narrative": self.narrative,
            "confidence_interpretation": self.confidence_interpretation,
            "secondary_note": self.secondary_note,
            "scientific_disclaimer": self.scientific_disclaimer,
        }


@dataclass
class EmotionPrediction:
    """Complete speech emotion classification result."""

    predicted_emotion: str
    confidence: float  # 0.0 to 1.0
    probabilities: Dict[str, float]  # sorted descending
    supported_labels: List[str]
    model_name: str
    backend_type: str
    top2_margin: float
    explanation: EmotionExplanation

    def to_dict(self) -> Dict[str, object]:
        return {
            "predicted_emotion": self.predicted_emotion,
            "confidence": round(float(self.confidence), 4),
            "confidence_pct": round(float(self.confidence) * 100.0, 2),
            "probabilities": {k: round(float(v), 4) for k, v in self.probabilities.items()},
            "supported_labels": list(self.supported_labels),
            "model_name": self.model_name,
            "backend_type": self.backend_type,
            "top2_margin": round(float(self.top2_margin), 4),
            "explanation": self.explanation.to_dict(),
        }


@dataclass
class ModelOption:
    """Descriptor for an available pretrained or locally trained SER model."""

    display_name: str
    backend_type: str  # "hf_wav2vec2", "local_wav2vec2", "local_pytorch_mlp", "local_sklearn"
    source: str
    description: str


def discover_available_models(models_dir: str | Path = "models") -> List[ModelOption]:
    """Discover local trained checkpoints in `models/` alongside curated Hugging Face models."""
    options: List[ModelOption] = []
    mdir = Path(models_dir)

    if mdir.exists():
        # 1. Local fine-tuned Hugging Face Wav2Vec2 directory
        local_hf = mdir / "wav2vec2_ser"
        if local_hf.is_dir() and (local_hf / "config.json").exists():
            options.append(
                ModelOption(
                    display_name="Local Fine-Tuned Wav2Vec2 (models/wav2vec2_ser)",
                    backend_type="local_wav2vec2",
                    source=str(local_hf),
                    description="Custom speaker-independent Wav2Vec2 model trained via train_model.py.",
                )
            )

        # 2. Local PyTorch Acoustic MLP checkpoints
        for pt_path in sorted(mdir.glob("*.pt")):
            options.append(
                ModelOption(
                    display_name=f"Local PyTorch Acoustic MLP ({pt_path.name})",
                    backend_type="local_pytorch_mlp",
                    source=str(pt_path),
                    description="Speaker-independent PyTorch MLP trained on MFCC, pitch, and spectral features.",
                )
            )

        # 3. Local Scikit-learn checkpoints
        for jl_path in sorted(mdir.glob("*.joblib")):
            options.append(
                ModelOption(
                    display_name=f"Local Scikit-learn SER ({jl_path.name})",
                    backend_type="local_sklearn",
                    source=str(jl_path),
                    description="Speaker-independent Scikit-learn classifier trained on acoustic features.",
                )
            )

    # Curated Pretrained Hugging Face Wav2Vec2 SER models
    options.append(
        ModelOption(
            display_name="Wav2Vec2-Base SER (7 Emotions – RAVDESS/CREMA-D/TESS/SAVEE)",
            backend_type="hf_wav2vec2",
            source=DEFAULT_HF_MODEL_ID,
            description=(
                "Hugging Face Dpngtm/wav2vec2-emotion-recognition fine-tuned on ~12,000 English "
                "emotional speech recordings across 7 classes (fast CPU/GPU inference)."
            ),
        )
    )
    options.append(
        ModelOption(
            display_name="Wav2Vec2-Large XLSR SER (8 Emotions – RAVDESS)",
            backend_type="hf_wav2vec2",
            source=ALT_HF_MODEL_ID,
            description=(
                "Hugging Face ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition "
                "fine-tuned on RAVDESS across 8 emotions (requires ~1.2 GB RAM/download)."
            ),
        )
    )
    return options


def generate_emotion_explanation(
    predicted_emotion: str,
    probabilities: Dict[str, float],
    features: AcousticFeatures,
) -> EmotionExplanation:
    """
    Generate an evidence-grounded acoustic explanation directly from the measured
    acoustic properties of the recording without speculating on mental states.
    """
    sorted_probs = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_prob = sorted_probs[0]
    second_label, second_prob = sorted_probs[1] if len(sorted_probs) > 1 else ("None", 0.0)
    margin = top_prob - second_prob

    f0_med = features.f0_median_hz
    f0_std = features.f0_std_hz
    f0_iqr = features.f0_iqr_hz
    rms_db = features.rms_db
    dyn_db = features.energy_dynamic_range_db
    centroid = features.spectral_centroid_mean_hz
    onset_rate = features.onset_rate_per_sec
    harmonic = features.harmonic_ratio

    evidence: List[str] = []
    contributing_factors: List[str] = []

    # 1. Pitch level relative to typical adult female conversational baseline (~195-220 Hz)
    if f0_med >= 235.0:
        evidence.append(
            f"Higher estimated vocal pitch (median F0 = {f0_med:.1f} Hz, peak {features.f0_p90_hz:.1f} Hz)."
        )
        contributing_factors.append("elevated vocal pitch")
    elif f0_med >= 190.0:
        evidence.append(
            f"Mid-to-elevated conversational vocal pitch (median F0 = {f0_med:.1f} Hz)."
        )
        contributing_factors.append("balanced conversational pitch")
    else:
        evidence.append(
            f"Lower estimated vocal pitch within the screened range (median F0 = {f0_med:.1f} Hz)."
        )
        contributing_factors.append("lower vocal pitch")

    # 2. Pitch inflection / melodic variation
    if f0_std >= 32.0 or f0_iqr >= 40.0:
        evidence.append(
            f"Increased pitch variation and melodic inflection (F0 SD = {f0_std:.1f} Hz, IQR = {f0_iqr:.1f} Hz)."
        )
        contributing_factors.append("increased pitch variation")
    elif f0_std >= 16.0:
        evidence.append(
            f"Moderate pitch contour movement (F0 SD = {f0_std:.1f} Hz, IQR = {f0_iqr:.1f} Hz)."
        )
        contributing_factors.append("moderate pitch modulation")
    else:
        evidence.append(
            f"Relatively steady, constrained pitch contour (F0 SD = {f0_std:.1f} Hz, IQR = {f0_iqr:.1f} Hz)."
        )
        contributing_factors.append("steady pitch contour")

    # 3. Vocal energy & dynamic emphasis
    if dyn_db >= 20.0 or rms_db >= -18.5:
        evidence.append(
            f"Relatively strong vocal energy and dynamic emphasis (mean RMS = {rms_db:.1f} dBFS, dynamic range = {dyn_db:.1f} dB)."
        )
        contributing_factors.append("strong vocal energy")
    elif dyn_db >= 12.0:
        evidence.append(
            f"Moderate vocal energy and loudness dynamics (mean RMS = {rms_db:.1f} dBFS, dynamic range = {dyn_db:.1f} dB)."
        )
        contributing_factors.append("moderate vocal energy")
    else:
        evidence.append(
            f"Subdued, evenly paced vocal energy (mean RMS = {rms_db:.1f} dBFS, dynamic range = {dyn_db:.1f} dB)."
        )
        contributing_factors.append("subdued vocal energy")

    # 4. Delivery pacing & spectral brightness
    if onset_rate >= 3.4 and centroid >= 1750.0:
        evidence.append(
            f"Expressive, crisp vocal delivery ({onset_rate:.1f} acoustic onsets/sec; bright spectral centroid at {centroid:.0f} Hz)."
        )
        contributing_factors.append("expressive vocal delivery")
    elif onset_rate >= 2.2:
        evidence.append(
            f"Conversational speech articulation pace ({onset_rate:.1f} acoustic onsets/sec; spectral centroid at {centroid:.0f} Hz)."
        )
        contributing_factors.append("conversational speech rhythm")
    else:
        evidence.append(
            f"Slower, more deliberate vocal pacing ({onset_rate:.1f} acoustic onsets/sec; spectral centroid at {centroid:.0f} Hz)."
        )
        contributing_factors.append("deliberate vocal pacing")

    # 5. Harmonic / voice quality cue
    if harmonic >= 0.72:
        evidence.append(
            f"Clear harmonic vocal resonance (harmonic energy share = {harmonic * 100:.0f}%)."
        )
    elif harmonic <= 0.52:
        evidence.append(
            f"Higher broadband/fricative spectral texture (harmonic share = {harmonic * 100:.0f}%, ZCR = {features.zcr_mean:.3f})."
        )
    else:
        evidence.append(
            f"Balanced harmonic-to-noise vocal texture (harmonic share = {harmonic * 100:.0f}%)."
        )

    # Assemble natural, strictly evidence-based narrative
    key_cues = ", ".join(contributing_factors[:3])
    emotion_lower = predicted_emotion.lower()
    narrative = (
        f"The recording contains vocal characteristics associated with {emotion_lower}-sounding speech. "
        f"In this sample, {key_cues} alongside MFCC spectral patterns contributed to the model's "
        f"{predicted_emotion} prediction ({top_prob * 100:.1f}% probability)."
    )

    # Confidence interpretation
    if top_prob >= 0.75 and margin >= 0.25:
        conf_note = (
            f"High model confidence ({top_prob * 100:.1f}%), with a clear +{margin * 100:.1f}% "
            f"probability lead over the runner-up class ({second_label})."
        )
    elif top_prob >= 0.50:
        conf_note = (
            f"Moderate model confidence ({top_prob * 100:.1f}%). Acoustic cues lean toward "
            f"{predicted_emotion}, though secondary overlap exists with {second_label} ({second_prob * 100:.1f}%)."
        )
    else:
        conf_note = (
            f"Low-to-moderate model confidence ({top_prob * 100:.1f}%). The acoustic profile shows "
            f"mixed characteristics shared across {predicted_emotion} and {second_label} ({second_prob * 100:.1f}%)."
        )

    if second_prob >= 0.18 and second_label != "None":
        secondary_note = (
            f"Secondary acoustic alignment: {second_label} ({second_prob * 100:.1f}%). "
            "Overlapping vocal energy or pitch trajectories frequently create shared probability mass between related vocal styles."
        )
    else:
        secondary_note = (
            f"No strong competing secondary class detected (next highest: {second_label} at {second_prob * 100:.1f}%)."
        )

    return EmotionExplanation(
        evidence_points=evidence,
        narrative=narrative,
        confidence_interpretation=conf_note,
        secondary_note=secondary_note,
    )


class SpeechEmotionRecognizer:
    """Unified inference wrapper for Hugging Face Wav2Vec2, PyTorch MLP, and Scikit-learn SER models."""

    def __init__(self, option: ModelOption, device: Optional[str] = None):
        self.option = option
        self.backend_type = option.backend_type
        self.model_name = option.display_name
        self.source = option.source
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.supported_labels: List[str] = []
        self._hf_model = None
        self._hf_extractor = None
        self._mlp_model: Optional[AcousticEmotionMLP] = None
        self._mlp_scaler_mean: Optional[np.ndarray] = None
        self._mlp_scaler_scale: Optional[np.ndarray] = None
        self._sklearn_pipeline = None
        self._sklearn_labels: List[str] = []

        self._load_backend()

    def _load_backend(self) -> None:
        if self.backend_type in ("hf_wav2vec2", "local_wav2vec2"):
            try:
                from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            except ImportError as exc:
                raise ImportError(
                    "transformers is required for Wav2Vec2 inference. "
                    "Install dependencies via `pip install -r requirements.txt`."
                ) from exc

            self._hf_extractor = AutoFeatureExtractor.from_pretrained(self.source)
            self._hf_model = AutoModelForAudioClassification.from_pretrained(self.source)
            self._hf_model.to(self.device)
            self._hf_model.eval()

            id2label = self._hf_model.config.id2label
            ordered_ids = sorted(id2label.keys(), key=lambda k: int(k))
            self.supported_labels = [canonicalize_emotion_label(id2label[k]) for k in ordered_ids]

        elif self.backend_type == "local_pytorch_mlp":
            ckpt = torch.load(self.source, map_location=self.device, weights_only=False)
            input_dim = int(ckpt["input_dim"])
            raw_labels = list(ckpt["classes"])
            self.supported_labels = [canonicalize_emotion_label(lbl) for lbl in raw_labels]
            hidden_dims = tuple(ckpt.get("hidden_dims", (256, 128)))
            dropout = float(ckpt.get("dropout", 0.35))

            self._mlp_model = AcousticEmotionMLP(
                input_dim=input_dim,
                num_classes=len(self.supported_labels),
                hidden_dims=hidden_dims,
                dropout=dropout,
            )
            self._mlp_model.load_state_dict(ckpt["model_state_dict"])
            self._mlp_model.to(self.device)
            self._mlp_model.eval()

            self._mlp_scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
            self._mlp_scaler_scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)

        elif self.backend_type == "local_sklearn":
            import joblib

            artifact = joblib.load(self.source)
            self._sklearn_pipeline = artifact["pipeline"]
            raw_labels = list(artifact["classes"])
            self.supported_labels = [canonicalize_emotion_label(lbl) for lbl in raw_labels]
            self._sklearn_labels = self.supported_labels

        else:
            raise ValueError(f"Unsupported model backend type: {self.backend_type}")

    def _predict_wav2vec2_probs(self, audio: np.ndarray, sr: int) -> Dict[str, float]:
        """Run PyTorch Wav2Vec2 inference with sliding-window aggregation for long recordings."""
        target_sr = int(getattr(self._hf_extractor, "sampling_rate", TARGET_SAMPLE_RATE))
        if sr != target_sr:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr).astype(np.float32)
            sr = target_sr

        max_window_samples = int(8.0 * sr)
        hop_samples = int(4.0 * sr)

        if len(audio) <= max_window_samples:
            chunks = [audio]
        else:
            chunks = []
            for start in range(0, len(audio), hop_samples):
                segment = audio[start : start + max_window_samples]
                if len(segment) >= int(1.0 * sr):
                    chunks.append(segment)
                if start + max_window_samples >= len(audio):
                    break

        weighted_probs = None
        total_weight = 0.0

        with torch.no_grad():
            for chunk in chunks:
                inputs = self._hf_extractor(
                    chunk,
                    sampling_rate=sr,
                    return_tensors="pt",
                    padding=True,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                logits = self._hf_model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

                chunk_weight = float(np.sqrt(np.mean(chunk**2)) + 1e-4)
                if weighted_probs is None:
                    weighted_probs = probs * chunk_weight
                else:
                    weighted_probs += probs * chunk_weight
                total_weight += chunk_weight

        avg_probs = weighted_probs / max(total_weight, 1e-8)

        # Merge canonicalized labels safely if a model had duplicate normalized names
        prob_map: Dict[str, float] = {}
        for label, prob in zip(self.supported_labels, avg_probs):
            prob_map[label] = prob_map.get(label, 0.0) + float(prob)

        # Normalize to sum to 1.0
        total = sum(prob_map.values())
        if total > 0:
            prob_map = {k: v / total for k, v in prob_map.items()}
        return prob_map

    def _predict_mlp_probs(self, features: AcousticFeatures) -> Dict[str, float]:
        vec = build_feature_vector(features)
        safe_scale = np.where(self._mlp_scaler_scale == 0, 1.0, self._mlp_scaler_scale)
        norm_vec = (vec - self._mlp_scaler_mean) / safe_scale
        tensor = torch.from_numpy(norm_vec).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self._mlp_model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        return {label: float(p) for label, p in zip(self.supported_labels, probs)}

    def _predict_sklearn_probs(self, features: AcousticFeatures) -> Dict[str, float]:
        vec = build_feature_vector(features).reshape(1, -1)
        probs = self._sklearn_pipeline.predict_proba(vec)[0]
        return {label: float(p) for label, p in zip(self._sklearn_labels, probs)}

    def predict(
        self,
        clean_audio: np.ndarray,
        sr: int,
        features: AcousticFeatures,
    ) -> EmotionPrediction:
        """Classify apparent vocal emotion and produce an acoustic evidence explanation."""
        if self.backend_type in ("hf_wav2vec2", "local_wav2vec2"):
            prob_map = self._predict_wav2vec2_probs(clean_audio, sr)
        elif self.backend_type == "local_pytorch_mlp":
            prob_map = self._predict_mlp_probs(features)
        elif self.backend_type == "local_sklearn":
            prob_map = self._predict_sklearn_probs(features)
        else:
            raise RuntimeError(f"Unknown backend type: {self.backend_type}")

        sorted_items = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
        sorted_probs = dict(sorted_items)
        predicted_label, top_conf = sorted_items[0]
        second_conf = sorted_items[1][1] if len(sorted_items) > 1 else 0.0
        top2_margin = float(top_conf - second_conf)

        explanation = generate_emotion_explanation(
            predicted_emotion=predicted_label,
            probabilities=sorted_probs,
            features=features,
        )

        return EmotionPrediction(
            predicted_emotion=predicted_label,
            confidence=float(top_conf),
            probabilities=sorted_probs,
            supported_labels=sorted(set(self.supported_labels)),
            model_name=self.model_name,
            backend_type=self.backend_type,
            top2_margin=top2_margin,
            explanation=explanation,
        )
