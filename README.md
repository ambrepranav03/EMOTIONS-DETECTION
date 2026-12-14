# VoxSense AI – Female Voice Emotion Detection System

An end-to-end, industry-standard **Speech Emotion Recognition (SER)** application built with **PyTorch, Hugging Face Transformers, Librosa, Scikit-learn, Plotly, ReportLab, and Streamlit**. VoxSense AI analyzes uploaded or live-recorded female voice clips, screens recordings through a configurable acoustic voice-profile filter, classifies apparent vocal emotion strictly over trained model labels, and generates transparent **acoustic-evidence explanations** alongside executive **PDF, JSON, and CSV reports**.

---

## Key Capabilities

- **Dual Audio Capture**: Upload recorded voice notes (`.wav`, `.flac`, `.ogg`, `.mp3`, `.m4a`) or record directly via microphone (`16 kHz` native capture via `st.audio_input`).
- **Audio Conditioning & Signal Processing (`src/preprocessing.py`, `src/audio_engine.py`)**:
  - Mono downmix, `16 kHz` resampling, DC offset removal, and 4th-order Butterworth high-pass rumble filter (`70 Hz`).
  - STFT spectral noise gating with automatic broad-band SNR estimation.
  - Silence trimming & silence-ratio telemetry plus RMS loudness normalization (`-20 dBFS` with peak limiting).
  - 40 MFCCs + Delta + Delta-Delta features, probabilistic YIN (`pYIN`) fundamental frequency (`F0`) pitch tracking, spectral centroid/bandwidth/rolloff/flatness, zero-crossing rate, harmonic ratio, RMS dynamic range, and vocal onset rate.
- **Configurable Acoustic Voice-Profile Screening (`src/voice_screening.py`)**:
  - Presets (**Balanced**, **Strict**, **Lenient**) plus **Custom** median `F0` Hz & voiced-ratio sliders.
  - Automatically halts emotion inference and displays a clear warning if a recording fails the configured threshold.
  - **Scientific Notice**: Clearly documented throughout the UI and reports as an *approximate acoustic voice-profile heuristic, not gender verification*, since vocal pitch ranges naturally overlap across speakers.
- **Speech Emotion Classification (`src/emotion_model.py`)**:
  - Ready-to-run default pretrained **Wav2Vec 2.0** SER model (`Dpngtm/wav2vec2-emotion-recognition`, trained on RAVDESS + CREMA-D + TESS + SAVEE across 7 emotions: **Angry, Disgust, Fearful, Happy, Neutral, Sad, Surprised**).
  - Automatic discovery of locally trained checkpoints saved by `train_model.py` (PyTorch Acoustic MLP, Scikit-learn RBF-SVM, or fine-tuned Wav2Vec2).
  - Sliding-window RMS-weighted aggregation for recordings longer than 8 seconds.
- **AI Acoustic Emotion Explanation**:
  - Translates real measured acoustic features (pitch level, pitch SD/IQR, vocal energy, dynamic range, delivery onset rate, spectral brightness, harmonic ratio) into bulleted evidence and a readable summary.
  - Explicitly separates **measurable acoustic evidence** from **psychological interpretation**—never speculating on private thoughts or life events.
- **Executive Reporting (`src/reporting.py`)**:
  - One-click **PDF** (with embedded dark-styled waveform/pitch & probability charts), **JSON**, **Single CSV**, and **Full Session History CSV** downloads.

---

## Project Architecture

```text
voice_emotion_ai/
├── app.py                     # 5-page futuristic glassmorphic Streamlit SaaS dashboard
├── train_model.py             # Speaker-independent RAVDESS / CREMA-D / CSV training & evaluation CLI
├── requirements.txt           # Pinned Windows 11 / Python 3.10–3.12 dependencies
├── run_windows.bat            # One-click Windows 11 setup & launcher script
├── README.md                  # Full setup, training, evaluation & troubleshooting guide
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Validation, high-pass filter, STFT denoising, silence trim, normalization
│   ├── audio_engine.py        # Multi-format audio loader, MFCC/Δ/ΔΔ, pYIN pitch, spectral & prosodic extraction
│   ├── voice_screening.py     # Configurable acoustic female voice-profile heuristic & screening gates
│   ├── emotion_model.py       # Unified Wav2Vec2 / PyTorch MLP / Scikit-learn inference & AI explanation engine
│   └── reporting.py           # ReportLab PDF generator (with embedded charts), JSON & CSV exporters
├── models/                    # Auto-discovered local checkpoints & evaluation outputs
├── data/                      # Place RAVDESS or CREMA-D datasets here for local training
├── assets/
│   └── styles.css             # Dark glassmorphism, neon purple/blue/cyan theme & animated equalizer
└── reports/
    ├── sample_voxsense_report.pdf
    ├── sample_voxsense_report.json
    └── sample_voxsense_report.csv
```

---

## Windows 11 & VS Code Setup Instructions

### Prerequisites
- **Windows 11** (64-bit)
- **Python 3.10, 3.11, or 3.12** ([python.org](https://www.python.org/downloads/) — check **"Add Python to PATH"** during install)
- **VS Code** with the official **Python** extension installed
- *(Optional)* **FFmpeg** on PATH only if you want to upload `.mp3` or `.m4a` files (`.wav`, `.flac`, `.ogg`, and live microphone recordings work natively without FFmpeg).

### Option 1: One-Click Windows Launch (Easiest for Beginners)
1. Extract `voice_emotion_ai.zip` to a folder such as `C:\Projects\voice_emotion_ai`.
2. Double-click **`run_windows.bat`**.
3. On first run, it automatically creates `.venv`, installs `requirements.txt`, and opens **VoxSense AI** at `http://localhost:8501`.

### Option 2: Opening & Running in VS Code
1. Extract the ZIP and open the `voice_emotion_ai` folder in **VS Code** (`File -> Open Folder`).
2. Open the integrated terminal (`Ctrl + ~`) using **Command Prompt** or **PowerShell**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt: `.venv\Scripts\activate.bat`.)*
3. Launch the application:
   ```powershell
   streamlit run app.py
   ```
4. Your browser will open `http://localhost:8501`. Allow microphone permission in Chrome/Edge when using the **Record via Microphone** tab.

> **First-Run Model Download Note:** The first time you click **Analyze Voice Emotion** with the default Hugging Face Wav2Vec2 model (`Dpngtm/wav2vec2-emotion-recognition`), `transformers` downloads ~360 MB of weights into your local Hugging Face cache. Subsequent runs load in ~2 seconds and work offline.

---

## Training Pipeline Instructions (Speaker-Independent)

VoxSense AI includes a complete training script (`train_model.py`) that enforces **zero-leakage speaker-independent Train / Validation / Test splits** using `GroupShuffleSplit` over speaker/actor IDs.

### Step 1: Download a Labelled Dataset
- **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song):
  Download *Audio_Speech_Actors_01-24.zip* from [Zenodo (1188976)](https://zenodo.org/records/1188976) and extract into `data/ravdess/`.
  *(RAVDESS encodes actor gender directly in the filename: even actor numbers `02..24` are female, odd `01..23` are male.)*
- **CREMA-D**:
  Download from [GitHub / Kaggle CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) and place `AudioWAV/` plus `VideoDemographics.csv` inside `data/crema-d/`.

### Step 2: Train a Model

**A. PyTorch Acoustic MLP (Fast on CPU, ~1–3 minutes on RAVDESS):**
```powershell
python train_model.py --dataset ravdess --data-dir data/ravdess --backend acoustic_mlp --female-only --epochs 80
```
Outputs `models/acoustic_mlp_ser.pt` (automatically detected in the app sidebar!).

**B. Scikit-learn RBF-SVM Baseline (~1–2 minutes on CPU):**
```powershell
python train_model.py --dataset ravdess --data-dir data/ravdess --backend sklearn --female-only
```
Outputs `models/sklearn_ser.joblib`.

**C. Hugging Face Wav2Vec2 Fine-Tuning (Best accuracy; NVIDIA GPU recommended):**
```powershell
python train_model.py --dataset ravdess --data-dir data/ravdess --backend wav2vec2 --epochs 8 --batch-size 4 --lr 3e-5
```
Outputs `models/wav2vec2_ser/`.

**D. Train on CREMA-D or a Custom CSV Manifest:**
```powershell
python train_model.py --dataset crema-d --data-dir data/crema-d --backend acoustic_mlp --female-only
python train_model.py --dataset manifest --data-dir data/my_manifest.csv --backend acoustic_mlp
```
*(Manifest CSV header: `filepath,emotion,speaker_id,gender`)*

---

## Model Evaluation Instructions

Every training run automatically evaluates the saved best checkpoint on the **unseen held-out test speakers** and saves artifacts into `models/evaluation/`:
- `<run_tag>_metrics.json`: Accuracy, Macro-F1, Weighted-F1, Macro Precision, Macro Recall, Confusion Matrix array.
- `<run_tag>_classification_report.txt`: Full per-class Precision, Recall, F1, and support table.
- `<run_tag>_confusion_matrix.png`: High-resolution confusion matrix heatmap.

To evaluate any existing checkpoint independently without retraining:
```powershell
python train_model.py --dataset ravdess --data-dir data/ravdess --female-only --evaluate-only --checkpoint models/acoustic_mlp_ser.pt
```

---

## Scientific Limitations & Ethical Guidelines

1. **Acoustic Voice Screening Is Not Gender Verification**: Pitch (`F0`) and spectral heuristics provide an approximate acoustic voice-profile filter only. Fundamental frequency ranges naturally overlap across people; pitch alone cannot verify gender.
2. **Acoustic Evidence vs. Psychological State**: VoxSense AI measures vocal acoustics (pitch, variation, energy, spectrum, rhythm) correlated with emotional speech labels. It never claims to read private thoughts, internal feelings, or real-world causes.
3. **Acted Corpus Generalization**: Standard SER corpora (RAVDESS, CREMA-D) feature acted English utterances. Subtle everyday speech, heavy background noise, overlapping talkers, or non-English speech may lower prediction reliability.

---

## Troubleshooting (Windows 11)

- **Microphone widget not recording**: Ensure Windows *Settings -> Privacy & Security -> Microphone* allows browser access, and open the app at `http://localhost:8501` (browsers allow mic access on `localhost`).
- **MP3 / M4A decoding error**: Install FFmpeg via `winget install Gyan.FFmpeg`, restart VS Code, or upload `.wav` / `.flac` / `.ogg` files directly.
- **Slow first run**: The initial Hugging Face model download (~360 MB) happens once and is cached locally in `%USERPROFILE%\.cache\huggingface\`.
