"""
VoxSense AI – Speaker-Independent Speech Emotion Recognition Training & Evaluation Pipeline.

Supports:
  - RAVDESS dataset (automatic emotion + actor ID + actor gender parsing)
  - CREMA-D dataset (automatic emotion + actor ID + optional VideoDemographics.csv parsing)
  - Custom CSV manifest (`filepath,emotion,speaker_id,gender`)

Trainable Backends:
  1. `acoustic_mlp` : PyTorch BatchNorm+GELU Neural Network over 259-dim Librosa MFCC/Pitch/Spectral features
  2. `sklearn`      : Scikit-learn StandardScaler + RBF SVM (or ExtraTrees) classifier
  3. `wav2vec2`     : Hugging Face PyTorch fine-tuning of `facebook/wav2vec2-base`

Evaluation:
  - Strict speaker-independent Train / Validation / Test splits (`GroupShuffleSplit` on speaker_id)
  - Zero speaker leakage assertions
  - Reports Accuracy, Macro-F1, Weighted-F1, Precision, Recall, Per-Class Report, and Confusion Matrix PNG + JSON

Example Usage:
  python train_model.py --dataset ravdess --data-dir data/ravdess --backend acoustic_mlp --female-only
  python train_model.py --dataset crema-d --data-dir data/crema-d --backend sklearn
  python train_model.py --dataset ravdess --data-dir data/ravdess --backend wav2vec2 --epochs 8
  python train_model.py --dataset ravdess --data-dir data/ravdess --evaluate-only --checkpoint models/acoustic_mlp_ser.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from src.audio_engine import build_feature_vector, extract_acoustic_features, load_audio_from_path
from src.emotion_model import AcousticEmotionMLP, canonicalize_emotion_label
from src.preprocessing import AudioValidationError, PreprocessingConfig, preprocess_audio


RAVDESS_EMOTION_MAP: Dict[str, str] = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised",
}

CREMAD_EMOTION_MAP: Dict[str, str] = {
    "ANG": "Angry",
    "DIS": "Disgust",
    "FEA": "Fearful",
    "HAP": "Happy",
    "NEU": "Neutral",
    "SAD": "Sad",
}


@dataclass
class SampleMeta:
    filepath: Path
    emotion: str
    speaker_id: str
    gender: str  # "female", "male", or "unknown"


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_ravdess(data_dir: Path, merge_calm_neutral: bool = True) -> List[SampleMeta]:
    """
    Parse RAVDESS audio files (`03-01-EE-II-SS-RR-AA.wav`).
    In RAVDESS: odd actor IDs (01..23) are male, even actor IDs (02..24) are female.
    """
    samples: List[SampleMeta] = []
    for wav_path in sorted(data_dir.rglob("*.wav")):
        parts = wav_path.stem.split("-")
        if len(parts) != 7:
            continue
        modality, vocal_channel, emo_code, _, _, _, actor_code = parts
        # Audio-only speech or full-AV speech tracks
        if vocal_channel != "01" or emo_code not in RAVDESS_EMOTION_MAP:
            continue
        emotion = RAVDESS_EMOTION_MAP[emo_code]
        if merge_calm_neutral and emotion == "Calm":
            emotion = "Neutral"
        try:
            actor_num = int(actor_code)
        except ValueError:
            continue
        gender = "female" if (actor_num % 2 == 0) else "male"
        samples.append(
            SampleMeta(
                filepath=wav_path,
                emotion=emotion,
                speaker_id=f"RAVDESS_A{actor_num:02d}",
                gender=gender,
            )
        )
    return samples


def parse_cremad(data_dir: Path) -> List[SampleMeta]:
    """
    Parse CREMA-D audio files (`1001_DFA_ANG_XX.wav`).
    Optionally reads `VideoDemographics.csv` in `data_dir` (or parent) to resolve actor gender.
    """
    gender_lookup: Dict[str, str] = {}
    for candidate in [data_dir / "VideoDemographics.csv", data_dir.parent / "VideoDemographics.csv"]:
        if candidate.exists():
            with candidate.open("r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    aid = str(row.get("ActorID", "")).strip()
                    sex = str(row.get("Sex", "")).strip().lower()
                    if aid and sex in ("female", "male"):
                        gender_lookup[aid] = sex
            break

    samples: List[SampleMeta] = []
    for wav_path in sorted(data_dir.rglob("*.wav")):
        parts = wav_path.stem.split("_")
        if len(parts) < 3:
            continue
        actor_id, _, emo_code = parts[0], parts[1], parts[2].upper()
        if emo_code not in CREMAD_EMOTION_MAP:
            continue
        samples.append(
            SampleMeta(
                filepath=wav_path,
                emotion=CREMAD_EMOTION_MAP[emo_code],
                speaker_id=f"CREMAD_{actor_id}",
                gender=gender_lookup.get(actor_id, "unknown"),
            )
        )
    return samples


def parse_manifest(manifest_path: Path) -> List[SampleMeta]:
    """Parse a custom CSV manifest with columns: filepath, emotion, speaker_id, gender."""
    samples: List[SampleMeta] = []
    base = manifest_path.parent
    with manifest_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_path = Path(row["filepath"].strip())
            full_path = raw_path if raw_path.is_absolute() else (base / raw_path)
            if not full_path.exists():
                continue
            samples.append(
                SampleMeta(
                    filepath=full_path,
                    emotion=canonicalize_emotion_label(row["emotion"]),
                    speaker_id=str(row["speaker_id"]).strip(),
                    gender=str(row.get("gender", "unknown")).strip().lower(),
                )
            )
    return samples


def speaker_independent_split(
    samples: List[SampleMeta],
    test_size: float = 0.20,
    val_size: float = 0.15,
    seed: int = 42,
) -> Tuple[List[SampleMeta], List[SampleMeta], List[SampleMeta]]:
    """
    Create strict speaker-independent Train / Validation / Test splits using GroupShuffleSplit.
    Asserts ZERO overlap of speaker IDs across partitions.
    """
    indices = np.arange(len(samples))
    groups = np.array([s.speaker_id for s in samples])
    unique_speakers = np.unique(groups)

    if len(unique_speakers) < 4:
        raise ValueError(
            f"At least 4 unique speakers are required for speaker-independent splits "
            f"(found {len(unique_speakers)})."
        )

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(indices, groups=groups))

    tv_groups = groups[trainval_idx]
    adjusted_val = val_size / max(1.0 - test_size, 0.1)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=adjusted_val, random_state=seed + 1)
    tr_rel_idx, val_rel_idx = next(gss_val.split(trainval_idx, groups=tv_groups))

    train_idx = trainval_idx[tr_rel_idx]
    val_idx = trainval_idx[val_rel_idx]

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]

    tr_spk = {s.speaker_id for s in train_samples}
    va_spk = {s.speaker_id for s in val_samples}
    te_spk = {s.speaker_id for s in test_samples}

    assert tr_spk.isdisjoint(te_spk), "Speaker leakage detected between train and test!"
    assert va_spk.isdisjoint(te_spk), "Speaker leakage detected between val and test!"
    assert tr_spk.isdisjoint(va_spk), "Speaker leakage detected between train and val!"

    print(
        f"[Split] Speaker-independent split verified (0 leakage):\n"
        f"  Train: {len(train_samples)} clips ({len(tr_spk)} speakers)\n"
        f"  Val  : {len(val_samples)} clips ({len(va_spk)} speakers)\n"
        f"  Test : {len(test_samples)} clips ({len(te_spk)} speakers)"
    )
    return train_samples, val_samples, test_samples


def extract_dataset_features(
    samples: List[SampleMeta],
    label_encoder: LabelEncoder,
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess and extract 259-dim acoustic feature vectors for a list of clips."""
    cfg = PreprocessingConfig(enable_noise_reduction=True)
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    skipped = 0

    for i, sample in enumerate(samples, start=1):
        try:
            raw_y, raw_sr = load_audio_from_path(sample.filepath)
            pre = preprocess_audio(raw_y, raw_sr, config=cfg)
            feats = extract_acoustic_features(pre.clean_audio, sr=pre.sr)
            vec = build_feature_vector(feats)
            X_list.append(vec)
            y_list.append(int(label_encoder.transform([sample.emotion])[0]))
        except (AudioValidationError, Exception) as exc:
            skipped += 1
            if skipped <= 5:
                print(f"  [Warn] Skipped {sample.filepath.name}: {exc}")
        if i % 100 == 0 or i == len(samples):
            print(f"  Extracted features for {i}/{len(samples)} clips (skipped={skipped})")

    return np.vstack(X_list).astype(np.float32), np.asarray(y_list, dtype=np.int64)


def save_evaluation_artifacts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    eval_dir: Path,
    run_tag: str,
) -> Dict[str, object]:
    """Compute and export Accuracy, Macro-F1, Precision, Recall, and Confusion Matrix."""
    eval_dir.mkdir(parents=True, exist_ok=True)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report_str = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names, zero_division=0, digits=4
    )

    metrics = {
        "run_tag": run_tag,
        "test_samples": int(len(y_true)),
        "classes": list(class_names),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "confusion_matrix": cm.tolist(),
    }

    (eval_dir / f"{run_tag}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (eval_dir / f"{run_tag}_classification_report.txt").write_text(report_str, encoding="utf-8")

    # Plot dark-styled confusion matrix PNG
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=180, facecolor="#0B1120")
    ax.set_facecolor("#0F172A")
    im = ax.imshow(cm, interpolation="nearest", cmap="magma")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#CBD5E1", labelsize=8)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right", color="#E2E8F0", fontsize=9)
    ax.set_yticklabels(class_names, color="#E2E8F0", fontsize=9)
    ax.set_xlabel("Predicted Emotion", color="#94A3B8", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Emotion", color="#94A3B8", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Speaker-Independent Confusion Matrix ({run_tag})\n"
        f"Accuracy: {acc * 100:.2f}%  |  Macro-F1: {macro_f1 * 100:.2f}%",
        color="#F8FAFC",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="#0B1120" if cm[i, j] > thresh else "#F8FAFC",
                fontsize=9.5,
                fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(eval_dir / f"{run_tag}_confusion_matrix.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n================ SPEAKER-INDEPENDENT TEST EVALUATION ================")
    print(f"Accuracy        : {acc * 100:.2f}%")
    print(f"Macro-F1        : {macro_f1 * 100:.2f}%")
    print(f"Weighted-F1     : {weighted_f1 * 100:.2f}%")
    print(f"Macro Precision : {macro_prec * 100:.2f}%")
    print(f"Macro Recall    : {macro_rec * 100:.2f}%")
    print("\nPer-Class Classification Report:\n")
    print(report_str)
    print(f"Saved evaluation metrics & confusion matrix to: {eval_dir}")
    return metrics


def train_acoustic_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    output_path: Path,
    eval_dir: Path,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> None:
    """Train a PyTorch BatchNorm+GELU MLP with class-weighted loss and Macro-F1 early stopping."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PyTorch Acoustic MLP] Training on device={device}, input_dim={X_train.shape[1]}, classes={len(class_names)}")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train).astype(np.float32)
    X_va_s = scaler.transform(X_val).astype(np.float32)
    X_te_s = scaler.transform(X_test).astype(np.float32)

    # Compute inverse-frequency class weights for balanced recall
    counts = np.bincount(y_train, minlength=len(class_names)).astype(np.float32)
    weights = np.where(counts > 0, len(y_train) / (len(class_names) * np.maximum(counts, 1.0)), 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    model = AcousticEmotionMLP(input_dim=X_train.shape[1], num_classes=len(class_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_val_f1 = -1.0
    best_state = None
    patience = 15
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(X_va_s).to(device))
            val_preds = torch.argmax(val_logits, dim=-1).cpu().numpy()
        val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            avg_loss = total_loss / max(len(y_train), 1)
            print(f"  Epoch {epoch:03d}/{epochs} | Train Loss: {avg_loss:.4f} | Val Macro-F1: {val_f1:.4f} (Best: {best_val_f1:.4f})")

        if no_improve >= patience:
            print(f"  Early stopping triggered at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(torch.from_numpy(X_te_s).to(device))
        test_preds = torch.argmax(test_logits, dim=-1).cpu().numpy()

    metrics = save_evaluation_artifacts(y_test, test_preds, class_names, eval_dir, run_tag="acoustic_mlp")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "input_dim": int(X_train.shape[1]),
            "hidden_dims": (256, 128),
            "dropout": 0.35,
            "classes": list(class_names),
            "scaler_mean": scaler.mean_.astype(np.float32),
            "scaler_scale": scaler.scale_.astype(np.float32),
            "model_state_dict": model.state_dict(),
            "evaluation_metrics": metrics,
        },
        output_path,
    )
    print(f"[Saved] PyTorch Acoustic MLP checkpoint -> {output_path}")


def train_sklearn_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    output_path: Path,
    eval_dir: Path,
) -> None:
    """Train and select the best Scikit-learn RBF SVM over validation Macro-F1."""
    print("[Scikit-learn] Selecting best RBF-SVM regularization parameter on validation speakers...")
    best_c = 1.0
    best_val_f1 = -1.0

    for c_val in (0.5, 1.0, 2.0, 5.0, 10.0):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(C=c_val, kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
            ]
        )
        pipe.fit(X_train, y_train)
        val_preds = pipe.predict(X_val)
        val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
        print(f"  C={c_val:<4} -> Val Macro-F1 = {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_val

    # Retrain on train + val using best C before final speaker-independent test evaluation
    X_trval = np.vstack([X_train, X_val])
    y_trval = np.concatenate([y_train, y_val])
    final_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(C=best_c, kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
        ]
    )
    final_pipe.fit(X_trval, y_trval)
    test_preds = final_pipe.predict(X_test)

    metrics = save_evaluation_artifacts(y_test, test_preds, class_names, eval_dir, run_tag="sklearn_svm")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": final_pipe, "classes": list(class_names), "best_C": best_c, "evaluation_metrics": metrics},
        output_path,
    )
    print(f"[Saved] Scikit-learn checkpoint -> {output_path}")


def train_wav2vec2_model(
    train_samples: List[SampleMeta],
    val_samples: List[SampleMeta],
    test_samples: List[SampleMeta],
    class_names: List[str],
    output_dir: Path,
    eval_dir: Path,
    base_model: str = "facebook/wav2vec2-base",
    epochs: int = 8,
    batch_size: int = 4,
    lr: float = 3e-5,
) -> None:
    """Fine-tune a Hugging Face Wav2Vec2 sequence classification model in PyTorch."""
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Wav2Vec2 Fine-Tuning] Base={base_model} | Device={device} | Epochs={epochs}")

    label2id = {lbl: idx for idx, lbl in enumerate(class_names)}
    id2label = {idx: lbl for idx, lbl in enumerate(class_names)}

    extractor = AutoFeatureExtractor.from_pretrained(base_model)
    model = AutoModelForAudioClassification.from_pretrained(
        base_model,
        num_labels=len(class_names),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )
    # Freeze convolutional feature encoder to prevent overfitting on small SER corpora
    if hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()
    model.to(device)

    cfg = PreprocessingConfig(enable_noise_reduction=False)
    max_len = 16000 * 6  # Cap clips to 6s during fine-tuning

    def load_waveforms(sample_list: List[SampleMeta]) -> Tuple[List[np.ndarray], List[int]]:
        waves, labels = [], []
        for s in sample_list:
            try:
                y, sr = load_audio_from_path(s.filepath)
                pre = preprocess_audio(y, sr, config=cfg)
                waves.append(pre.clean_audio[:max_len])
                labels.append(label2id[s.emotion])
            except Exception:
                continue
        return waves, labels

    tr_w, tr_y = load_waveforms(train_samples)
    va_w, va_y = load_waveforms(val_samples)
    te_w, te_y = load_waveforms(test_samples)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr_w))
        total_loss = 0.0
        for start in range(0, len(tr_w), batch_size):
            batch_ids = perm[start : start + batch_size]
            batch_waves = [tr_w[i] for i in batch_ids]
            batch_labels = torch.tensor([tr_y[i] for i in batch_ids], dtype=torch.long, device=device)

            enc = extractor(batch_waves, sampling_rate=16000, return_tensors="pt", padding=True)
            enc = {k: v.to(device) for k, v in enc.items()}

            optimizer.zero_grad()
            logits = model(**enc).logits
            loss = criterion(logits, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_ids)

        # Evaluate validation speakers
        model.eval()
        val_preds: List[int] = []
        with torch.no_grad():
            for start in range(0, len(va_w), batch_size):
                enc = extractor(va_w[start : start + batch_size], sampling_rate=16000, return_tensors="pt", padding=True)
                enc = {k: v.to(device) for k, v in enc.items()}
                preds = torch.argmax(model(**enc).logits, dim=-1).cpu().tolist()
                val_preds.extend(preds)

        val_f1 = float(f1_score(va_y, val_preds, average="macro", zero_division=0))
        print(f"  Epoch {epoch:02d}/{epochs} | Train Loss: {total_loss / max(len(tr_w), 1):.4f} | Val Macro-F1: {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    test_preds: List[int] = []
    with torch.no_grad():
        for start in range(0, len(te_w), batch_size):
            enc = extractor(te_w[start : start + batch_size], sampling_rate=16000, return_tensors="pt", padding=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            preds = torch.argmax(model(**enc).logits, dim=-1).cpu().tolist()
            test_preds.extend(preds)

    save_evaluation_artifacts(np.array(te_y), np.array(test_preds), class_names, eval_dir, run_tag="wav2vec2_ser")
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    extractor.save_pretrained(output_dir)
    print(f"[Saved] Fine-tuned Wav2Vec2 checkpoint -> {output_dir}")


def evaluate_existing_checkpoint(
    checkpoint_path: Path,
    test_samples: List[SampleMeta],
    eval_dir: Path,
) -> None:
    """Evaluate an existing `.pt`, `.joblib`, or Wav2Vec2 directory on the test split."""
    from src.emotion_model import ModelOption, SpeechEmotionRecognizer

    if checkpoint_path.is_dir():
        opt = ModelOption("Local Wav2Vec2", "local_wav2vec2", str(checkpoint_path), "")
    elif checkpoint_path.suffix == ".pt":
        opt = ModelOption("Local PyTorch MLP", "local_pytorch_mlp", str(checkpoint_path), "")
    elif checkpoint_path.suffix == ".joblib":
        opt = ModelOption("Local Scikit-learn", "local_sklearn", str(checkpoint_path), "")
    else:
        raise ValueError(f"Unrecognized checkpoint format: {checkpoint_path}")

    recognizer = SpeechEmotionRecognizer(opt)
    supported = recognizer.supported_labels
    label_to_idx = {lbl: idx for idx, lbl in enumerate(supported)}

    cfg = PreprocessingConfig(enable_noise_reduction=True)
    y_true: List[int] = []
    y_pred: List[int] = []

    for sample in test_samples:
        if sample.emotion not in label_to_idx:
            continue
        try:
            raw_y, raw_sr = load_audio_from_path(sample.filepath)
            pre = preprocess_audio(raw_y, raw_sr, config=cfg)
            feats = extract_acoustic_features(pre.clean_audio, sr=pre.sr)
            pred = recognizer.predict(pre.clean_audio, pre.sr, feats)
            if pred.predicted_emotion in label_to_idx:
                y_true.append(label_to_idx[sample.emotion])
                y_pred.append(label_to_idx[pred.predicted_emotion])
        except Exception:
            continue

    save_evaluation_artifacts(
        np.asarray(y_true),
        np.asarray(y_pred),
        supported,
        eval_dir,
        run_tag=f"eval_{checkpoint_path.stem}",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VoxSense AI – Speaker-Independent Speech Emotion Training & Evaluation Pipeline"
    )
    parser.add_argument("--dataset", choices=["ravdess", "crema-d", "manifest"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset folder (or CSV path for manifest)")
    parser.add_argument("--backend", choices=["acoustic_mlp", "sklearn", "wav2vec2"], default="acoustic_mlp")
    parser.add_argument("--female-only", action="store_true", help="Restrict training/eval to female actor recordings")
    parser.add_argument("--keep-calm", action="store_true", help="Keep RAVDESS Calm separate from Neutral (8 classes)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--evaluate-only", action="store_true", help="Skip training and evaluate --checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint path for --evaluate-only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.dataset == "ravdess":
        samples = parse_ravdess(args.data_dir, merge_calm_neutral=not args.keep_calm)
    elif args.dataset == "crema-d":
        samples = parse_cremad(args.data_dir)
    else:
        samples = parse_manifest(args.data_dir)

    if args.female_only:
        before = len(samples)
        samples = [s for s in samples if s.gender == "female"]
        print(f"[Filter] --female-only applied: kept {len(samples)}/{before} recordings.")

    if not samples:
        print(f"[Error] No valid audio recordings found in '{args.data_dir}' for dataset '{args.dataset}'.")
        sys.exit(1)

    train_s, val_s, test_s = speaker_independent_split(samples, seed=args.seed)
    eval_dir = args.models_dir / "evaluation"

    if args.evaluate_only:
        if args.checkpoint is None:
            print("[Error] Please supply --checkpoint when using --evaluate-only.")
            sys.exit(1)
        evaluate_existing_checkpoint(args.checkpoint, test_s, eval_dir)
        return

    le = LabelEncoder()
    le.fit(sorted({s.emotion for s in samples}))
    class_names = list(le.classes_)
    print(f"[Labels] Supported trained emotion classes ({len(class_names)}): {class_names}")

    if args.backend == "wav2vec2":
        train_wav2vec2_model(
            train_samples=train_s,
            val_samples=val_s,
            test_samples=test_s,
            class_names=class_names,
            output_dir=args.models_dir / "wav2vec2_ser",
            eval_dir=eval_dir,
            epochs=args.epochs,
            batch_size=min(args.batch_size, 8),
            lr=3e-5 if args.lr == 1e-3 else args.lr,
        )
        return

    print("[Features] Extracting acoustic features for train / val / test partitions...")
    X_tr, y_tr = extract_dataset_features(train_s, le)
    X_va, y_va = extract_dataset_features(val_s, le)
    X_te, y_te = extract_dataset_features(test_s, le)

    if args.backend == "acoustic_mlp":
        train_acoustic_mlp(
            X_tr, y_tr, X_va, y_va, X_te, y_te,
            class_names=class_names,
            output_path=args.models_dir / "acoustic_mlp_ser.pt",
            eval_dir=eval_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
    elif args.backend == "sklearn":
        train_sklearn_model(
            X_tr, y_tr, X_va, y_va, X_te, y_te,
            class_names=class_names,
            output_path=args.models_dir / "sklearn_ser.joblib",
            eval_dir=eval_dir,
        )


if __name__ == "__main__":
    main()
