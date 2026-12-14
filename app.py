"""
VoxSense AI – Female Voice Emotion Detection System
Main Streamlit SaaS Dashboard Application.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from src.audio_engine import (
    AcousticFeatures,
    audio_to_wav_bytes,
    extract_acoustic_features,
    get_waveform_envelope,
    load_audio_from_bytes,
)
from src.emotion_model import (
    EMOTION_PALETTE,
    ModelOption,
    SpeechEmotionRecognizer,
    discover_available_models,
)
from src.preprocessing import AudioValidationError, PreprocessingConfig, preprocess_audio
from src.reporting import (
    AnalysisRecord,
    export_record_json,
    export_records_csv,
    generate_pdf_report,
)
from src.voice_screening import (
    ACOUSTIC_SCREENING_DISCLAIMER,
    SCREENING_PRESETS,
    VoiceScreeningConfig,
    screen_voice_profile,
)


# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VoxSense AI – Female Voice Emotion Detection",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    "🏠 Home Dashboard",
    "🎙️ Voice Analysis",
    "✨ Emotion Results",
    "📄 Reports",
    "ℹ️ About",
]

EMOTION_ICONS: Dict[str, str] = {
    "Happy": "😊",
    "Sad": "😢",
    "Angry": "😠",
    "Neutral": "😐",
    "Calm": "😌",
    "Fearful": "😨",
    "Disgust": "🤢",
    "Surprised": "😲",
}


def load_custom_css() -> None:
    css_path = Path(__file__).parent / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def init_session_state() -> None:
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = NAV_PAGES[0]
    if "history" not in st.session_state:
        st.session_state["history"] = []  # List[AnalysisRecord], newest first
    if "selected_id" not in st.session_state:
        st.session_state["selected_id"] = None
    if "audio_store" not in st.session_state:
        st.session_state["audio_store"] = {}  # analysis_id -> wav bytes for replay


def navigate_to(page_name: str) -> None:
    st.session_state["current_page"] = page_name
    st.rerun()


@st.cache_resource(show_spinner=False)
def load_recognizer_cached(backend_type: str, source: str, display_name: str, description: str) -> SpeechEmotionRecognizer:
    """Cache the active PyTorch / Hugging Face / Scikit-learn model across Streamlit reruns."""
    option = ModelOption(
        display_name=display_name,
        backend_type=backend_type,
        source=source,
        description=description,
    )
    return SpeechEmotionRecognizer(option)


# ---------------------------------------------------------------------------
# Plotly Interactive Visualizations
# ---------------------------------------------------------------------------
def build_waveform_figure(
    times: np.ndarray,
    upper: np.ndarray,
    lower: np.ndarray,
    title: str = "Audio Waveform Envelope",
    height: int = 250,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=times,
            y=upper,
            mode="lines",
            line=dict(color="#22D3EE", width=1.4),
            name="Upper Peak",
            hovertemplate="Time: %{x:.2f}s<br>Amplitude: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=lower,
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(139, 92, 246, 0.28)",
            line=dict(color="#8B5CF6", width=1.4),
            name="Lower Peak",
            hovertemplate="Time: %{x:.2f}s<br>Amplitude: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk", size=15, color="#F1F5F9")),
        height=height,
        margin=dict(l=16, r=16, t=42, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        showlegend=False,
        xaxis=dict(
            title="Time (s)",
            color="#94A3B8",
            gridcolor="rgba(148, 163, 184, 0.12)",
            zeroline=False,
        ),
        yaxis=dict(
            title="Amplitude",
            color="#94A3B8",
            gridcolor="rgba(148, 163, 184, 0.12)",
            range=[-1.05, 1.05],
            zerolinecolor="rgba(34, 211, 238, 0.25)",
        ),
    )
    return fig


def build_probability_figure(probabilities: Dict[str, float]) -> go.Figure:
    items = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=False)
    labels = [k for k, _ in items]
    values = [v * 100.0 for _, v in items]
    bar_colors = [EMOTION_PALETTE.get(lbl, "#8B5CF6") for lbl in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=bar_colors,
                line=dict(color="rgba(255,255,255,0.18)", width=1),
            ),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(family="JetBrains Mono", size=12, color="#F8FAFC"),
            hovertemplate="<b>%{y}</b>: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Trained Emotion Class Probabilities",
            font=dict(family="Space Grotesk", size=16, color="#F8FAFC"),
        ),
        height=310,
        margin=dict(l=16, r=42, t=46, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        xaxis=dict(
            title="Probability (%)",
            range=[0, 112],
            color="#94A3B8",
            gridcolor="rgba(148, 163, 184, 0.12)",
        ),
        yaxis=dict(
            color="#F1F5F9",
            tickfont=dict(family="Space Grotesk", size=13),
        ),
    )
    return fig


def build_confidence_gauge(confidence_pct: float, accent_hex: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence_pct,
            number=dict(suffix="%", font=dict(family="Space Grotesk", size=34, color="#F8FAFC")),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor="#475569", tickfont=dict(color="#94A3B8", size=10)),
                bar=dict(color=accent_hex, thickness=0.3),
                bgcolor="rgba(15, 23, 42, 0.7)",
                borderwidth=1,
                bordercolor="rgba(148, 163, 184, 0.22)",
                steps=[
                    dict(range=[0, 45], color="rgba(244, 63, 94, 0.14)"),
                    dict(range=[45, 75], color="rgba(245, 158, 11, 0.14)"),
                    dict(range=[75, 100], color="rgba(16, 185, 129, 0.16)"),
                ],
            ),
        )
    )
    fig.update_layout(
        height=210,
        margin=dict(l=18, r=18, t=18, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC"),
    )
    return fig


def build_pitch_figure(record: AnalysisRecord) -> go.Figure:
    fig = go.Figure()
    fig.add_hrect(
        y0=record.screening.threshold_min_f0_hz,
        y1=record.screening.threshold_max_f0_hz,
        fillcolor="rgba(139, 92, 246, 0.14)",
        line_width=0,
        annotation_text="Screened Acoustic Band",
        annotation_position="top left",
        annotation_font=dict(color="#C4B5FD", size=11),
    )
    if record.f0_times is not None and record.f0_contour is not None:
        fig.add_trace(
            go.Scatter(
                x=record.f0_times,
                y=record.f0_contour,
                mode="lines+markers",
                marker=dict(size=3.5, color="#22D3EE"),
                line=dict(color="#38BDF8", width=2.2),
                name="Estimated F0 (Hz)",
                connectgaps=False,
                hovertemplate="Time: %{x:.2f}s<br>F0: %{y:.1f} Hz<extra></extra>",
            )
        )
    fig.add_hline(
        y=record.screening.measured_median_f0_hz,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Median F0: {record.screening.measured_median_f0_hz:.1f} Hz",
        annotation_position="bottom right",
        annotation_font=dict(color="#FCD34D", size=11),
    )
    fig.update_layout(
        title=dict(text="Fundamental Frequency (F0) Pitch Contour", font=dict(family="Space Grotesk", size=15, color="#F8FAFC")),
        height=275,
        margin=dict(l=16, r=16, t=42, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        xaxis=dict(title="Time (s)", color="#94A3B8", gridcolor="rgba(148, 163, 184, 0.12)"),
        yaxis=dict(title="Pitch F0 (Hz)", color="#94A3B8", gridcolor="rgba(148, 163, 184, 0.12)", range=[60, 420]),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar: Navigation, Model Engine & Acoustic Screening Controls
# ---------------------------------------------------------------------------
def render_sidebar() -> tuple[ModelOption, VoiceScreeningConfig, PreprocessingConfig]:
    with st.sidebar:
        st.markdown(
            """
            <div class="vx-brand-box">
                <div class="vx-brand-title">🎙️ VoxSense AI</div>
                <div class="vx-brand-sub">Female Voice Emotion Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Navigation Radio synced with session_state
        current_idx = NAV_PAGES.index(st.session_state["current_page"])
        selected_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=current_idx,
            label_visibility="collapsed",
        )
        if selected_page != st.session_state["current_page"]:
            st.session_state["current_page"] = selected_page
            st.rerun()

        st.markdown("---")
        st.markdown("##### 🧠 Emotion AI Model")
        model_options = discover_available_models(Path(__file__).parent / "models")
        option_names = [opt.display_name for opt in model_options]
        selected_model_name = st.selectbox(
            "Active Classifier",
            options=option_names,
            index=0,
            help="Select a pretrained Hugging Face Wav2Vec2 SER model or a locally trained checkpoint from models/.",
        )
        active_model = next(opt for opt in model_options if opt.display_name == selected_model_name)
        st.caption(active_model.description)

        st.markdown("---")
        st.markdown("##### 🛡️ Voice-Profile Screening")
        preset_choice = st.selectbox(
            "Screening Sensitivity",
            options=list(SCREENING_PRESETS.keys()) + ["Custom"],
            index=0,
            help="Approximate acoustic pitch/spectral filter for female-range vocal profiles.",
        )

        if preset_choice == "Custom":
            f0_min, f0_max = st.slider(
                "Target Median F0 Band (Hz)",
                min_value=120,
                max_value=420,
                value=(160, 340),
                step=5,
            )
            min_voiced = st.slider(
                "Minimum Voiced Speech (%)",
                min_value=10,
                max_value=40,
                value=16,
                step=2,
            )
            screening_cfg = VoiceScreeningConfig(
                preset_name="Custom",
                min_median_f0_hz=float(f0_min),
                max_median_f0_hz=float(f0_max),
                min_p75_f0_hz=float(f0_min + 12.0),
                min_voiced_ratio=float(min_voiced) / 100.0,
            )
        else:
            screening_cfg = SCREENING_PRESETS[preset_choice]
            st.caption(
                f"Band: **{screening_cfg.min_median_f0_hz:.0f}–{screening_cfg.max_median_f0_hz:.0f} Hz** · "
                f"Min Voiced: **{screening_cfg.min_voiced_ratio * 100:.0f}%**"
            )

        with st.expander("⚙️ Audio Conditioning", expanded=False):
            enable_nr = st.toggle("Spectral Noise Reduction", value=True)
            trim_db = st.slider("Silence Trim Threshold (dB)", min_value=18, max_value=40, value=28)
        prep_cfg = PreprocessingConfig(
            enable_noise_reduction=enable_nr,
            trim_top_db=float(trim_db),
        )

        st.markdown("---")
        device_label = "CUDA GPU" if torch.cuda.is_available() else "CPU"
        st.markdown(
            f"""
            <div style="font-size:0.78rem; color:#94A3B8; line-height:1.6;">
                <b>Runtime:</b> <span class="vx-mono" style="color:#22D3EE;">PyTorch ({device_label})</span><br/>
                <b>Session Analyses:</b> <span class="vx-mono" style="color:#C084FC;">{len(st.session_state["history"])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return active_model, screening_cfg, prep_cfg


# ---------------------------------------------------------------------------
# Page A: Home Dashboard
# ---------------------------------------------------------------------------
def render_home_page(active_model: ModelOption) -> None:
    history: List[AnalysisRecord] = st.session_state["history"]

    st.markdown(
        """
        <div class="vx-hero">
            <div class="vx-hero-badge">⚡ Acoustic Signal Intelligence · Deep Speech Emotion Recognition</div>
            <div class="vx-hero-title">VoxSense AI – Female Voice Emotion Detection</div>
            <p class="vx-hero-desc">
                Analyze spoken female voice recordings using signal-conditioned MFCC & fundamental frequency (F0)
                extraction, configurable acoustic voice-profile screening, transformer-based emotion classification,
                and transparent acoustic-evidence explanations.
            </p>
            <div class="vx-eq-wrap" aria-hidden="true">
                <div class="vx-eq-bar"></div><div class="vx-eq-bar"></div><div class="vx-eq-bar"></div>
                <div class="vx-eq-bar"></div><div class="vx-eq-bar"></div><div class="vx-eq-bar"></div>
                <div class="vx-eq-bar"></div><div class="vx-eq-bar"></div><div class="vx-eq-bar"></div>
                <div class="vx-eq-bar"></div><div class="vx-eq-bar"></div><div class="vx-eq-bar"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col1, cta_col2, _ = st.columns([1.4, 1.4, 3.2])
    with cta_col1:
        if st.button("🎙️ Start Voice Analysis", type="primary", use_container_width=True):
            navigate_to("🎙️ Voice Analysis")
    with cta_col2:
        if history:
            if st.button("✨ Open Latest Result", type="secondary", use_container_width=True):
                st.session_state["selected_id"] = history[0].analysis_id
                navigate_to("✨ Emotion Results")
        else:
            if st.button("ℹ️ Explore Architecture", type="secondary", use_container_width=True):
                navigate_to("ℹ️ About")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Animated KPI Row
    total_runs = len(history)
    passed_runs = [r for r in history if r.screening.passed and r.prediction is not None]
    pass_rate = f"{(len(passed_runs) / total_runs) * 100:.0f}%" if total_runs > 0 else "—"
    avg_conf = (
        f"{np.mean([r.prediction.confidence * 100.0 for r in passed_runs]):.1f}%"
        if passed_runs
        else "—"
    )
    top_emotion = (
        pd.Series([r.prediction.predicted_emotion for r in passed_runs]).mode().iloc[0]
        if passed_runs
        else "Ready"
    )

    k1, k2, k3, k4 = st.columns(4)
    kpi_items = [
        (k1, "Session Analyses", str(total_runs), "Live recordings & uploads"),
        (k2, "Screening Pass Rate", pass_rate, "Target acoustic profile"),
        (k3, "Mean Confidence", avg_conf, "Across passed predictions"),
        (k4, "Dominant Detection", top_emotion, active_model.backend_type.replace("_", " ").upper()),
    ]
    for col, label, val, sub in kpi_items:
        with col:
            st.markdown(
                f"""
                <div class="vx-kpi-card">
                    <div class="vx-kpi-label">{label}</div>
                    <div class="vx-kpi-value">{val}</div>
                    <div class="vx-kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    st.markdown("### 🔬 End-to-End Acoustic Intelligence Pipeline")
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        ("01", "Capture & Condition", "Upload WAV/MP3/FLAC/OGG or record live via mic. Applies 16 kHz resampling, high-pass filtering, STFT denoising, and silence trimming."),
        ("02", "Acoustic Screening", "Evaluates median F0 pitch, upper-quartile pitch, and voicing ratio against configurable female acoustic profile thresholds."),
        ("03", "Neural SER Inference", "Runs PyTorch / Hugging Face Wav2Vec2 (or locally trained speaker-independent checkpoints) strictly over trained emotion labels."),
        ("04", "Evidence & Reports", "Explains predictions strictly from measured pitch, energy, and rhythm cues — exportable to executive PDF, JSON, and CSV."),
    ]
    for col, (num, title, desc) in zip([s1, s2, s3, s4], steps):
        with col:
            st.markdown(
                f"""
                <div class="vx-step-card">
                    <div class="vx-step-num">{num}</div>
                    <div style="font-family:'Space Grotesk'; font-weight:600; font-size:1.03rem; color:#F8FAFC; margin-bottom:6px;">{title}</div>
                    <div style="font-size:0.86rem; color:#94A3B8; line-height:1.55;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)
    st.markdown("### 🕒 Recent Analysis History")
    if not history:
        st.markdown(
            """
            <div class="vx-glass-card" style="text-align:center; padding:32px;">
                <div style="font-size:1.1rem; font-weight:600; color:#E2E8F0; margin-bottom:6px;">No Voice Analyses Recorded Yet</div>
                <div style="color:#94A3B8; font-size:0.9rem;">
                    Head to <b>Voice Analysis</b> to upload a voice note or record directly from your microphone.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for rec in history[:5]:
            c_info, c_stat, c_btn = st.columns([3.2, 2.0, 1.1])
            with c_info:
                emo_str = (
                    f"{EMOTION_ICONS.get(rec.prediction.predicted_emotion, '✨')} {rec.prediction.predicted_emotion} "
                    f"({rec.prediction.confidence * 100:.1f}%)"
                    if rec.screening.passed and rec.prediction
                    else "⚠️ Screening Rejected"
                )
                st.markdown(
                    f"""
                    <div class="vx-glass-card" style="padding:14px 18px; margin-bottom:8px;">
                        <div style="font-weight:600; color:#F8FAFC;">{rec.source_name} <span class="vx-mono" style="color:#64748B; font-size:0.78rem;">· {rec.analysis_id}</span></div>
                        <div style="font-size:0.82rem; color:#94A3B8; margin-top:3px;">{rec.timestamp} · {rec.input_mode} · {rec.trimmed_duration_sec:.2f}s · Median F0: {rec.screening.measured_median_f0_hz:.1f} Hz</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_stat:
                st.markdown(
                    f"""
                    <div class="vx-glass-card" style="padding:14px 18px; margin-bottom:8px; text-align:center;">
                        <div style="font-family:'Space Grotesk'; font-weight:600; color:#22D3EE;">{emo_str}</div>
                        <div style="font-size:0.76rem; color:#94A3B8;">{rec.screening.profile_status}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_btn:
                st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
                if st.button("Inspect", key=f"home_open_{rec.analysis_id}", use_container_width=True):
                    st.session_state["selected_id"] = rec.analysis_id
                    navigate_to("✨ Emotion Results")


# ---------------------------------------------------------------------------
# Page B: Voice Analysis
# ---------------------------------------------------------------------------
def render_voice_analysis_page(
    active_model: ModelOption,
    screening_cfg: VoiceScreeningConfig,
    prep_cfg: PreprocessingConfig,
) -> None:
    st.markdown("## 🎙️ Voice Analysis Studio")
    st.caption(
        "Upload a voice recording or capture live audio through your microphone. "
        "VoxSense AI validates acoustic quality, runs female voice-profile screening, and predicts apparent vocal emotion."
    )

    tab_upload, tab_record = st.tabs(["📂 Upload Voice Note", "🎤 Record via Microphone"])

    audio_bytes: Optional[bytes] = None
    source_name: str = ""
    input_mode: str = ""

    with tab_upload:
        uploaded = st.file_uploader(
            "Drop or browse an audio recording (WAV, FLAC, OGG, MP3, M4A)",
            type=["wav", "flac", "ogg", "mp3", "m4a"],
            help="WAV, FLAC, and OGG decode natively on Windows 11. MP3/M4A require FFmpeg on PATH.",
        )
        if uploaded is not None:
            audio_bytes = uploaded.getvalue()
            source_name = uploaded.name
            input_mode = "Upload"

    with tab_record:
        st.markdown(
            """
            <div class="vx-disclaimer-box" style="margin-bottom:12px;">
                <b>Recording Tip:</b> Speak naturally for 2–8 seconds at normal volume, roughly 15–25 cm from your microphone,
                in a quiet room for the most accurate pitch tracking and emotion inference.
            </div>
            """,
            unsafe_allow_html=True,
        )
        if hasattr(st, "audio_input"):
            recorded = st.audio_input("Click the microphone icon to record your voice", sample_rate=16000)
            if recorded is not None:
                audio_bytes = recorded.getvalue()
                source_name = f"mic_recording_{datetime.now().strftime('%H%M%S')}.wav"
                input_mode = "Microphone"
        else:
            st.warning(
                "Your installed Streamlit version does not include `st.audio_input`. "
                "Please upgrade Streamlit (`pip install -U streamlit>=1.40.0`) to enable live microphone capture."
            )

    if audio_bytes is None:
        st.markdown(
            f"""
            <div class="vx-glass-card" style="margin-top:16px;">
                <div style="font-family:'Space Grotesk'; font-weight:600; color:#E2E8F0; margin-bottom:6px;">
                    Ready for Audio Input
                </div>
                <div style="font-size:0.88rem; color:#94A3B8; line-height:1.6;">
                    <b>Active Model:</b> {active_model.display_name}<br/>
                    <b>Screening Preset:</b> {screening_cfg.preset_name} ({screening_cfg.min_median_f0_hz:.0f}–{screening_cfg.max_median_f0_hz:.0f} Hz)<br/>
                    <span style="font-size:0.8rem; color:#64748B;">{ACOUSTIC_SCREENING_DISCLAIMER}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Decode & Preview Audio Immediately
    try:
        raw_y, raw_sr = load_audio_from_bytes(audio_bytes, filename=source_name)
    except AudioValidationError as exc:
        st.error(f"**Audio Decoding Error:** {exc}")
        return

    raw_duration = len(raw_y) / float(raw_sr) if raw_sr > 0 else 0.0

    st.markdown("### 🔊 Audio Preview & Signal Waveform")
    p1, p2, p3 = st.columns([2.2, 1.0, 1.0])
    with p1:
        st.audio(audio_bytes)
    with p2:
        st.metric("Duration", f"{raw_duration:.2f} s")
    with p3:
        st.metric("Sample Rate", f"{raw_sr:,} Hz")

    wf_t, wf_u, wf_l = get_waveform_envelope(raw_y, raw_sr, num_points=800)
    st.plotly_chart(
        build_waveform_figure(wf_t, wf_u, wf_l, title=f"Input Signal Preview — {source_name}", height=220),
        use_container_width=True,
    )

    # Analyze Action Button
    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
    btn_col, info_col = st.columns([1.6, 2.8])
    with btn_col:
        run_clicked = st.button("⚡ Analyze Voice Emotion", type="primary", use_container_width=True)
    with info_col:
        st.markdown(
            f"<div style='padding-top:10px; font-size:0.84rem; color:#94A3B8;'>"
            f"Screening: <b style='color:#67E8F9;'>{screening_cfg.preset_name}</b> "
            f"({screening_cfg.min_median_f0_hz:.0f}–{screening_cfg.max_median_f0_hz:.0f} Hz) · "
            f"Model: <b style='color:#C084FC;'>{active_model.display_name}</b></div>",
            unsafe_allow_html=True,
        )

    if not run_clicked:
        return

    # Execute Real Multi-Stage Pipeline
    with st.status("Running VoxSense AI Acoustic & Emotion Pipeline...", expanded=True) as status:
        try:
            st.write("1️⃣ Conditioning audio (16 kHz resampling, high-pass filter, spectral noise gating, silence trimming)...")
            pre = preprocess_audio(raw_y, raw_sr, config=prep_cfg)

            st.write("2️⃣ Extracting MFCCs (40 + Δ + ΔΔ), pYIN fundamental frequency (F0), spectral & prosodic telemetry...")
            features: AcousticFeatures = extract_acoustic_features(pre.clean_audio, sr=pre.sr)

            st.write(f"3️⃣ Running '{screening_cfg.preset_name}' acoustic voice-profile screening...")
            screening_res = screen_voice_profile(features, config=screening_cfg)

            prediction = None
            if screening_res.passed:
                st.write(f"4️⃣ Loading & executing emotion classifier ({active_model.display_name})...")
                recognizer = load_recognizer_cached(
                    active_model.backend_type,
                    active_model.source,
                    active_model.display_name,
                    active_model.description,
                )
                prediction = recognizer.predict(pre.clean_audio, pre.sr, features)
                st.write("5️⃣ Generating evidence-grounded acoustic explanation & charts...")
                status.update(
                    label=f"Analysis Complete — Predicted: {prediction.predicted_emotion} ({prediction.confidence * 100:.1f}%)",
                    state="complete",
                    expanded=False,
                )
            else:
                st.write("⛔ Recording did not meet the configured acoustic voice-profile threshold. Emotion inference halted.")
                status.update(
                    label="Acoustic Voice-Profile Screening Not Met — Emotion Analysis Halted",
                    state="error",
                    expanded=False,
                )

            c_t, c_u, c_l = get_waveform_envelope(pre.clean_audio, pre.sr, num_points=800)
            record = AnalysisRecord(
                analysis_id=AnalysisRecord.create_id(),
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                source_name=source_name,
                input_mode=input_mode,
                duration_sec=pre.original_duration,
                trimmed_duration_sec=pre.trimmed_duration,
                sample_rate_hz=pre.sr,
                estimated_snr_db=pre.estimated_snr_db,
                silence_ratio=pre.silence_ratio,
                preprocessing_warnings=pre.warnings,
                screening=screening_res,
                acoustic_summary=features.to_summary_dict(),
                prediction=prediction,
                waveform_times=c_t,
                waveform_upper=c_u,
                waveform_lower=c_l,
                f0_times=features.f0_times,
                f0_contour=features.f0_contour,
            )

            st.session_state["history"].insert(0, record)
            st.session_state["selected_id"] = record.analysis_id
            st.session_state["audio_store"][record.analysis_id] = audio_to_wav_bytes(pre.clean_audio, pre.sr)

        except AudioValidationError as exc:
            status.update(label="Audio Validation Failed", state="error")
            st.error(f"**Validation Error:** {exc}")
            return
        except Exception as exc:
            status.update(label="Analysis Error", state="error")
            st.error(f"**Processing Error:** {exc}")
            return

    # Jump straight into Emotion Results page so user immediately sees the outcome!
    navigate_to("✨ Emotion Results")


# ---------------------------------------------------------------------------
# Page C: Emotion Results
# ---------------------------------------------------------------------------
def render_results_page() -> None:
    history: List[AnalysisRecord] = st.session_state["history"]
    st.markdown("## ✨ Emotion Analysis Results")

    if not history:
        st.markdown(
            """
            <div class="vx-glass-card" style="text-align:center; padding:36px;">
                <div style="font-size:1.15rem; font-weight:600; color:#F8FAFC; margin-bottom:8px;">No Analysis Selected</div>
                <div style="color:#94A3B8; margin-bottom:16px;">Record or upload a voice note in the Voice Analysis Studio to inspect emotion predictions and acoustic evidence.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🎙️ Go to Voice Analysis", type="primary"):
            navigate_to("🎙️ Voice Analysis")
        return

    # Record selector
    id_map = {r.analysis_id: r for r in history}
    options = list(id_map.keys())
    default_idx = options.index(st.session_state["selected_id"]) if st.session_state["selected_id"] in id_map else 0

    sel_col, replay_col = st.columns([2.4, 1.6])
    with sel_col:
        chosen_id = st.selectbox(
            "Viewing Analysis Record",
            options=options,
            index=default_idx,
            format_func=lambda rid: (
                f"{id_map[rid].source_name}  |  {id_map[rid].timestamp}  |  "
                f"{id_map[rid].prediction.predicted_emotion if id_map[rid].prediction else 'Screening Blocked'}"
            ),
        )
        st.session_state["selected_id"] = chosen_id
    record = id_map[chosen_id]

    with replay_col:
        if chosen_id in st.session_state["audio_store"]:
            st.caption("Conditioned Audio Playback (16 kHz)")
            st.audio(st.session_state["audio_store"][chosen_id], format="audio/wav")

    # Preprocessing warnings if any
    for warn in record.preprocessing_warnings:
        st.warning(f"Audio Quality Notice: {warn}")

    # Voice Screening Gate Presentation
    scr = record.screening
    if not scr.passed or record.prediction is None:
        st.markdown(
            f"""
            <div class="vx-status-reject">
                <div style="font-family:'Space Grotesk'; font-size:1.25rem; font-weight:700; color:#FDA4AF; margin-bottom:8px;">
                    ⚠️ {scr.profile_status}
                </div>
                <div style="color:#F8FAFC; font-size:0.96rem; line-height:1.6; margin-bottom:10px;">
                    {scr.reason}
                </div>
                <div style="background:rgba(15,23,42,0.55); border-radius:12px; padding:12px 16px; margin-bottom:12px; color:#FDE68A; font-size:0.92rem;">
                    <b>Please upload or record a suitable female-voice recording.</b><br/>
                    {scr.user_guidance}
                </div>
                <div style="font-size:0.8rem; color:#CBD5E1; opacity:0.88;">
                    {scr.disclaimer}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Measured Median F0", f"{scr.measured_median_f0_hz:.1f} Hz")
        m2.metric("Required F0 Band", f"{scr.threshold_min_f0_hz:.0f}–{scr.threshold_max_f0_hz:.0f} Hz")
        m3.metric("Voiced Speech", f"{scr.measured_voiced_ratio * 100:.1f}%")
        m4.metric("Profile Match Score", f"{scr.acoustic_match_score:.1f} / 100")

        st.plotly_chart(build_pitch_figure(record), use_container_width=True)

        b1, b2, _ = st.columns([1.4, 1.4, 2.5])
        with b1:
            if st.button("🎙️ Try Another Recording", type="primary", use_container_width=True):
                navigate_to("🎙️ Voice Analysis")
        with b2:
            if st.button("📄 Export Screening Report", type="secondary", use_container_width=True):
                navigate_to("📄 Reports")
        return

    # Screening Passed Banner
    st.markdown(
        f"""
        <div class="vx-status-pass">
            <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px; align-items:center;">
                <div>
                    <span style="font-family:'Space Grotesk'; font-weight:700; color:#34D399; font-size:1.05rem;">
                        ✅ {scr.profile_status}
                    </span>
                    <div style="color:#CBD5E1; font-size:0.86rem; margin-top:4px;">{scr.reason}</div>
                </div>
                <div class="vx-mono" style="color:#67E8F9; font-size:0.9rem; font-weight:600;">
                    Match Score: {scr.acoustic_match_score:.1f}/100 · Median F0: {scr.measured_median_f0_hz:.1f} Hz
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pred = record.prediction
    accent = EMOTION_PALETTE.get(pred.predicted_emotion, "#8B5CF6")
    icon = EMOTION_ICONS.get(pred.predicted_emotion, "✨")

    # Main Prediction Row: Hero Card + Gauge + Probability Chart
    c_hero, c_prob = st.columns([1.15, 1.85])
    with c_hero:
        st.markdown(
            f"""
            <div class="vx-emotion-hero" style="border-color:{accent};">
                <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.1em; color:#94A3B8;">
                    Predicted Apparent Vocal Emotion
                </div>
                <div class="vx-emotion-label" style="color:{accent};">
                    {icon} {pred.predicted_emotion}
                </div>
                <div style="font-size:0.84rem; color:#CBD5E1;">
                    Top-2 Margin: <span class="vx-mono" style="color:#67E8F9;">+{pred.top2_margin * 100:.1f}%</span> ·
                    Model: <span style="color:#C4B5FD;">{pred.backend_type.replace('_', ' ').upper()}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_confidence_gauge(pred.confidence * 100.0, accent), use_container_width=True)

    with c_prob:
        st.markdown('<div class="vx-glass-card" style="padding:14px 16px;">', unsafe_allow_html=True)
        st.plotly_chart(build_probability_figure(pred.probabilities), use_container_width=True)
        st.caption(f"Supported trained labels: {', '.join(pred.supported_labels)}")
        st.markdown("</div>", unsafe_allow_html=True)

    # Special Feature: AI Acoustic Emotion Explanation
    st.markdown("### 🧠 AI Acoustic Emotion Explanation")
    expl = pred.explanation
    st.markdown(
        f"""
        <div class="vx-explanation-box">
            <div style="font-family:'Space Grotesk'; font-size:0.82rem; text-transform:uppercase; letter-spacing:0.08em; color:#C4B5FD; margin-bottom:6px;">
                Readable Acoustic Interpretation
            </div>
            <div>{expl.narrative}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ev_col, ctx_col = st.columns([1.45, 1.15])
    with ev_col:
        st.markdown("##### 📊 Measured Acoustic Evidence")
        for point in expl.evidence_points:
            st.markdown(f'<div class="vx-evidence-pill">🔹 {point}</div>', unsafe_allow_html=True)

    with ctx_col:
        st.markdown("##### 🎯 Confidence & Boundary Notes")
        st.markdown(
            f"""
            <div class="vx-glass-card" style="padding:16px 18px;">
                <div style="font-size:0.88rem; color:#E2E8F0; line-height:1.55; margin-bottom:10px;">
                    <b>Confidence:</b> {expl.confidence_interpretation}
                </div>
                <div style="font-size:0.86rem; color:#CBD5E1; line-height:1.55; margin-bottom:12px;">
                    <b>Secondary Class:</b> {expl.secondary_note}
                </div>
                <div class="vx-disclaimer-box">
                    {expl.scientific_disclaimer}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Deep Acoustic Diagnostics Tabs
    st.markdown("### 📈 Acoustic Signal Diagnostics")
    t_pitch, t_wave, t_metrics = st.tabs(["Pitch (F0) Contour", "Conditioned Waveform", "Acoustic Feature Telemetry"])
    with t_pitch:
        st.plotly_chart(build_pitch_figure(record), use_container_width=True)
        st.caption(ACOUSTIC_SCREENING_DISCLAIMER)
    with t_wave:
        if record.waveform_times is not None and record.waveform_upper is not None:
            st.plotly_chart(
                build_waveform_figure(
                    record.waveform_times,
                    record.waveform_upper,
                    record.waveform_lower,
                    title="Preprocessed & Noise-Conditioned Speech Waveform",
                    height=265,
                ),
                use_container_width=True,
            )
    with t_metrics:
        feat_df = pd.DataFrame(
            [{"Feature": k, "Measured Value": v} for k, v in record.acoustic_summary.items()]
        )
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    # Quick Action Footer
    q1, q2, _ = st.columns([1.3, 1.3, 3.0])
    with q1:
        if st.button("📄 Download Reports (PDF/JSON/CSV)", type="primary", use_container_width=True):
            navigate_to("📄 Reports")
    with q2:
        if st.button("🎙️ Analyze Another Voice", type="secondary", use_container_width=True):
            navigate_to("🎙️ Voice Analysis")


# ---------------------------------------------------------------------------
# Page D: Reports & Session History
# ---------------------------------------------------------------------------
def render_reports_page() -> None:
    history: List[AnalysisRecord] = st.session_state["history"]
    st.markdown("## 📄 Reports & Export Center")
    st.caption("Export executive PDF diagnostic reports with embedded acoustic charts, structured JSON payloads, or CSV spreadsheets.")

    if not history:
        st.markdown(
            """
            <div class="vx-glass-card" style="text-align:center; padding:34px;">
                <div style="font-size:1.1rem; font-weight:600; color:#F8FAFC; margin-bottom:6px;">No Reports Available Yet</div>
                <div style="color:#94A3B8;">Complete at least one voice analysis to generate downloadable PDF, JSON, and CSV reports.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sample_pdf = Path(__file__).parent / "reports" / "sample_voxsense_report.pdf"
        if sample_pdf.exists():
            st.download_button(
                "📥 Download Included Sample PDF Report",
                data=sample_pdf.read_bytes(),
                file_name="sample_voxsense_report.pdf",
                mime="application/pdf",
            )
        return

    id_map = {r.analysis_id: r for r in history}
    options = list(id_map.keys())
    default_idx = options.index(st.session_state["selected_id"]) if st.session_state["selected_id"] in id_map else 0

    chosen_id = st.selectbox(
        "Select Analysis Report to Export",
        options=options,
        index=default_idx,
        format_func=lambda rid: (
            f"{id_map[rid].analysis_id} — {id_map[rid].source_name} ({id_map[rid].timestamp})"
        ),
    )
    record = id_map[chosen_id]

    # Generate downloadable bytes on demand
    pdf_bytes = generate_pdf_report(record)
    json_bytes = export_record_json(record)
    single_csv_bytes = export_records_csv([record])
    all_csv_bytes = export_records_csv(history)

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button(
            "📕 Download PDF Report",
            data=pdf_bytes,
            file_name=f"{record.analysis_id}_report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "🧾 Download JSON",
            data=json_bytes,
            file_name=f"{record.analysis_id}_report.json",
            mime="application/json",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "📊 Download Single CSV",
            data=single_csv_bytes,
            file_name=f"{record.analysis_id}_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d4:
        st.download_button(
            "📚 Export Full History CSV",
            data=all_csv_bytes,
            file_name=f"voxsense_session_history_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    with st.expander("🔍 Preview Structured JSON Payload", expanded=False):
        st.json(record.to_dict())

    st.markdown("### 🗂️ Session Analysis History")
    summary_rows = [
        {
            "Analysis ID": r.analysis_id,
            "Timestamp": r.timestamp,
            "Source": r.source_name,
            "Input": r.input_mode,
            "Duration (s)": round(r.trimmed_duration_sec, 2),
            "Median F0 (Hz)": round(r.screening.measured_median_f0_hz, 1),
            "Screening": "Passed" if r.screening.passed else "Rejected",
            "Predicted Emotion": r.prediction.predicted_emotion if r.prediction else "Blocked",
            "Confidence (%)": round(r.prediction.confidence * 100.0, 1) if r.prediction else 0.0,
        }
        for r in history
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    c_open, c_clear, _ = st.columns([1.3, 1.3, 3.0])
    with c_open:
        if st.button("✨ Inspect Selected in Results", use_container_width=True):
            st.session_state["selected_id"] = chosen_id
            navigate_to("✨ Emotion Results")
    with c_clear:
        if st.button("🗑️ Clear Session History", use_container_width=True):
            st.session_state["history"] = []
            st.session_state["selected_id"] = None
            st.session_state["audio_store"] = {}
            st.rerun()


# ---------------------------------------------------------------------------
# Page E: About
# ---------------------------------------------------------------------------
def render_about_page(active_model: ModelOption) -> None:
    st.markdown("## ℹ️ About VoxSense AI")
    st.markdown(
        """
        <div class="vx-glass-card">
            <h3 style="margin-top:0;">Project Overview</h3>
            <p style="color:#CBD5E1; line-height:1.68;">
                <b>VoxSense AI – Female Voice Emotion Detection System</b> is an end-to-end machine learning
                and digital signal processing platform designed to analyze spoken female voice recordings,
                classify apparent vocal emotion across trained categories, and explain predictions transparently
                using measurable acoustic features.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_arch, col_stack = st.columns([1.25, 1.0])
    with col_arch:
        st.markdown(
            f"""
            <div class="vx-glass-card">
                <h4 style="margin-top:0; color:#67E8F9 !important;">🧬 Model Architecture & Training Pipeline</h4>
                <ul style="color:#CBD5E1; line-height:1.7; padding-left:18px;">
                    <li><b>Active Inference Model:</b> {active_model.display_name}</li>
                    <li><b>Default Pretrained Transformer:</b> Wav2Vec 2.0 (<code>Dpngtm/wav2vec2-emotion-recognition</code>)
                        fine-tuned on ~12,000 English utterances from RAVDESS, CREMA-D, TESS, and SAVEE covering
                        <b>Angry, Disgust, Fearful, Happy, Neutral, Sad, Surprised</b>.</li>
                    <li><b>Custom Training Pipeline (<code>train_model.py</code>):</b> Supports RAVDESS, CREMA-D, and custom CSV
                        manifests across three backends — PyTorch Acoustic MLP (259-dim MFCC + Δ + ΔΔ + F0 + spectral features),
                        Scikit-learn RBF-SVM, and Hugging Face Wav2Vec2 fine-tuning.</li>
                    <li><b>Zero-Leakage Evaluation:</b> Enforces strict speaker-independent splits via
                        <code>GroupShuffleSplit</code> by actor ID and outputs Accuracy, Macro-F1, Precision, Recall,
                        and Confusion Matrix heatmaps.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_stack:
        st.markdown(
            """
            <div class="vx-glass-card">
                <h4 style="margin-top:0; color:#C084FC !important;">🛠️ Technology Stack</h4>
                <ul style="color:#CBD5E1; line-height:1.7; padding-left:18px;">
                    <li><b>Deep Learning & NLP/Audio:</b> PyTorch, Hugging Face Transformers (Wav2Vec2)</li>
                    <li><b>Classical ML & Metrics:</b> Scikit-learn, Joblib</li>
                    <li><b>Audio Signal Processing:</b> Librosa, SoundFile, SciPy, NumPy</li>
                    <li><b>Interactive SaaS Frontend:</b> Streamlit, Plotly, Custom Glassmorphism CSS</li>
                    <li><b>Executive Reporting:</b> ReportLab PDF Engine, Matplotlib, Pandas</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="vx-glass-card" style="border-color: rgba(245, 158, 11, 0.35);">
            <h4 style="margin-top:0; color:#FCD34D !important;">⚖️ Scientific Boundaries & Known Limitations</h4>
            <ul style="color:#CBD5E1; line-height:1.7; padding-left:18px;">
                <li><b>Approximate Acoustic Screening ≠ Gender Verification:</b> The female voice screening filter uses
                    configurable fundamental frequency (F0) and spectral heuristics. Vocal pitch ranges naturally overlap across
                    speakers, so pitch alone can never establish or verify someone's gender.</li>
                <li><b>Acoustic Evidence ≠ Psychological Mind-Reading:</b> Predictions reflect statistical similarity to acted
                    and labelled vocal expressions in speech corpora. VoxSense AI never infers private thoughts, intentions,
                    mental health, or personal reasons behind an emotion.</li>
                <li><b>Acted Corpus Domain Gap:</b> Datasets such as RAVDESS and CREMA-D consist of acted English speech;
                    subtle spontaneous everyday emotions, regional accents, or non-English utterances may yield lower confidence.</li>
                <li><b>Recording Quality Sensitivity:</b> Heavy reverberation, overlapping speakers, background music, or severe
                    microphone clipping can degrade pitch tracking and emotion accuracy.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    load_custom_css()
    init_session_state()
    active_model, screening_cfg, prep_cfg = render_sidebar()

    page = st.session_state["current_page"]
    if page == NAV_PAGES[0]:
        render_home_page(active_model)
    elif page == NAV_PAGES[1]:
        render_voice_analysis_page(active_model, screening_cfg, prep_cfg)
    elif page == NAV_PAGES[2]:
        render_results_page()
    elif page == NAV_PAGES[3]:
        render_reports_page()
    else:
        render_about_page(active_model)


if __name__ == "__main__":
    main()
