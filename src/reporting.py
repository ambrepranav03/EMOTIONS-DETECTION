"""
Reporting & Export Module for VoxSense AI.

Generates:
- Executive multi-section PDF reports with embedded waveform/pitch and probability charts
- Structured JSON analysis reports
- Single-record and full session-history CSV exports
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.emotion_model import EMOTION_PALETTE, EmotionPrediction
from src.voice_screening import ACOUSTIC_SCREENING_DISCLAIMER, VoiceScreeningResult


@dataclass
class AnalysisRecord:
    """Complete immutable record of one VoxSense AI voice analysis session."""

    analysis_id: str
    timestamp: str
    source_name: str
    input_mode: str  # "Upload" or "Microphone"
    duration_sec: float
    trimmed_duration_sec: float
    sample_rate_hz: int
    estimated_snr_db: float
    silence_ratio: float
    preprocessing_warnings: List[str]
    screening: VoiceScreeningResult
    acoustic_summary: Dict[str, float]
    prediction: Optional[EmotionPrediction] = None

    # Lightweight visualization caches (excluded from JSON/CSV serialization)
    waveform_times: Optional[np.ndarray] = field(default=None, repr=False)
    waveform_upper: Optional[np.ndarray] = field(default=None, repr=False)
    waveform_lower: Optional[np.ndarray] = field(default=None, repr=False)
    f0_times: Optional[np.ndarray] = field(default=None, repr=False)
    f0_contour: Optional[np.ndarray] = field(default=None, repr=False)

    @classmethod
    def create_id(cls) -> str:
        return f"VX-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_metadata": {
                "system": "VoxSense AI – Female Voice Emotion Detection System",
                "analysis_id": self.analysis_id,
                "timestamp": self.timestamp,
                "source_name": self.source_name,
                "input_mode": self.input_mode,
            },
            "audio_telemetry": {
                "original_duration_sec": round(float(self.duration_sec), 3),
                "trimmed_duration_sec": round(float(self.trimmed_duration_sec), 3),
                "sample_rate_hz": int(self.sample_rate_hz),
                "estimated_snr_db": round(float(self.estimated_snr_db), 2),
                "silence_ratio": round(float(self.silence_ratio), 4),
                "preprocessing_warnings": list(self.preprocessing_warnings),
            },
            "voice_screening": self.screening.to_dict(),
            "emotion_analysis": self.prediction.to_dict() if self.prediction else None,
            "acoustic_features": dict(self.acoustic_summary),
        }

    def to_flat_row(self) -> Dict[str, Any]:
        row: Dict[str, Any] = {
            "analysis_id": self.analysis_id,
            "timestamp": self.timestamp,
            "source_name": self.source_name,
            "input_mode": self.input_mode,
            "duration_sec": round(float(self.duration_sec), 3),
            "trimmed_duration_sec": round(float(self.trimmed_duration_sec), 3),
            "estimated_snr_db": round(float(self.estimated_snr_db), 2),
            "silence_ratio_pct": round(float(self.silence_ratio) * 100.0, 1),
            "screening_passed": self.screening.passed,
            "screening_status": self.screening.profile_status,
            "screening_preset": self.screening.preset_name,
            "acoustic_match_score": round(float(self.screening.acoustic_match_score), 1),
            "median_f0_hz": round(float(self.screening.measured_median_f0_hz), 2),
            "mean_f0_hz": round(float(self.screening.measured_mean_f0_hz), 2),
            "f0_std_hz": self.acoustic_summary.get("f0_std_hz", 0.0),
            "rms_db": self.acoustic_summary.get("rms_db", 0.0),
            "spectral_centroid_hz": self.acoustic_summary.get("spectral_centroid_mean_hz", 0.0),
            "onset_rate_per_sec": self.acoustic_summary.get("onset_rate_per_sec", 0.0),
            "predicted_emotion": self.prediction.predicted_emotion if self.prediction else "N/A (Screening Blocked)",
            "confidence_pct": round(self.prediction.confidence * 100.0, 2) if self.prediction else 0.0,
            "model_name": self.prediction.model_name if self.prediction else "Not Executed",
            "ai_explanation": self.prediction.explanation.narrative if self.prediction else self.screening.reason,
        }
        if self.prediction:
            for emo, prob in self.prediction.probabilities.items():
                row[f"prob_{emo.lower()}"] = round(float(prob) * 100.0, 2)
        return row


def export_record_json(record: AnalysisRecord) -> bytes:
    """Serialize a single AnalysisRecord into formatted UTF-8 JSON bytes."""
    return json.dumps(record.to_dict(), indent=2, ensure_ascii=False).encode("utf-8")


def export_records_csv(records: List[AnalysisRecord]) -> bytes:
    """Serialize one or more AnalysisRecord objects to UTF-8 CSV bytes."""
    if not records:
        return b""
    rows = [r.to_flat_row() for r in records]
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def _render_waveform_chart_png(record: AnalysisRecord) -> Optional[io.BytesIO]:
    """Render a crisp dark-styled waveform + pitch contour figure into an in-memory PNG."""
    if record.waveform_times is None or record.waveform_upper is None:
        return None

    fig, axes = plt.subplots(
        2 if record.f0_times is not None else 1,
        1,
        figsize=(7.2, 3.0 if record.f0_times is not None else 1.7),
        dpi=180,
        facecolor="#0B1120",
        gridspec_kw={"height_ratios": [1.0, 1.0]} if record.f0_times is not None else None,
    )
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    # Panel 1: Waveform envelope
    ax0 = axes[0]
    ax0.set_facecolor("#0F172A")
    t = record.waveform_times
    up = record.waveform_upper
    lo = record.waveform_lower if record.waveform_lower is not None else -up
    ax0.fill_between(t, lo, up, color="#38BDF8", alpha=0.45, linewidth=0)
    ax0.plot(t, up, color="#818CF8", linewidth=0.8, alpha=0.9)
    ax0.plot(t, lo, color="#22D3EE", linewidth=0.8, alpha=0.9)
    ax0.set_title("Conditioned Speech Waveform Envelope", color="#E2E8F0", fontsize=9.5, fontweight="bold", pad=6)
    ax0.set_ylabel("Amplitude", color="#94A3B8", fontsize=8)
    ax0.tick_params(colors="#94A3B8", labelsize=7.5)
    ax0.grid(color="#1E293B", linestyle="--", linewidth=0.5, alpha=0.7)
    for spine in ax0.spines.values():
        spine.set_color("#334155")

    # Panel 2: Pitch F0 contour
    if record.f0_times is not None and record.f0_contour is not None and len(axes) > 1:
        ax1 = axes[1]
        ax1.set_facecolor("#0F172A")
        ax1.axhspan(
            record.screening.threshold_min_f0_hz,
            record.screening.threshold_max_f0_hz,
            color="#8B5CF6",
            alpha=0.14,
            label="Screened F0 Band",
        )
        ax1.plot(record.f0_times, record.f0_contour, color="#22D3EE", linewidth=1.6, label="Estimated F0 (Hz)")
        ax1.axhline(
            record.screening.measured_median_f0_hz,
            color="#F59E0B",
            linestyle="--",
            linewidth=1.0,
            label=f"Median F0 ({record.screening.measured_median_f0_hz:.1f} Hz)",
        )
        ax1.set_title("Fundamental Frequency (F0) Pitch Trajectory", color="#E2E8F0", fontsize=9.5, fontweight="bold", pad=6)
        ax1.set_xlabel("Time (seconds)", color="#94A3B8", fontsize=8)
        ax1.set_ylabel("Pitch (Hz)", color="#94A3B8", fontsize=8)
        ax1.set_ylim(60, max(380, float(np.nanmax(record.f0_contour)) + 30 if np.any(np.isfinite(record.f0_contour)) else 380))
        ax1.tick_params(colors="#94A3B8", labelsize=7.5)
        ax1.grid(color="#1E293B", linestyle="--", linewidth=0.5, alpha=0.7)
        ax1.legend(loc="upper right", fontsize=6.8, facecolor="#0B1120", edgecolor="#334155", labelcolor="#E2E8F0")
        for spine in ax1.spines.values():
            spine.set_color("#334155")

    plt.tight_layout(pad=1.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_probability_chart_png(prediction: EmotionPrediction) -> io.BytesIO:
    """Render a sleek horizontal bar chart of predicted emotion probabilities."""
    items = sorted(prediction.probabilities.items(), key=lambda kv: kv[1], reverse=False)
    labels = [k for k, _ in items]
    values = [v * 100.0 for _, v in items]
    bar_colors = [EMOTION_PALETTE.get(lbl, "#8B5CF6") for lbl in labels]

    fig, ax = plt.subplots(figsize=(7.2, 2.45), dpi=180, facecolor="#0B1120")
    ax.set_facecolor("#0F172A")
    bars = ax.barh(labels, values, color=bar_colors, height=0.62, edgecolor="none", alpha=0.92)

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.4, 96.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            color="#F8FAFC",
            fontsize=8,
            fontweight="bold",
        )

    ax.set_xlim(0, 108)
    ax.set_xlabel("Model Probability (%)", color="#94A3B8", fontsize=8.5)
    ax.set_title("Emotion Classification Probability Distribution", color="#E2E8F0", fontsize=10, fontweight="bold", pad=8)
    ax.tick_params(colors="#E2E8F0", labelsize=8.5)
    ax.grid(axis="x", color="#1E293B", linestyle="--", linewidth=0.6, alpha=0.75)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    plt.tight_layout(pad=0.9)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _add_page_footer(canvas, doc) -> None:
    """Draw a subtle branded footer with page numbering on every PDF page."""
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)

    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(
        18 * mm,
        9.5 * mm,
        "VoxSense AI – Female Voice Emotion Detection System | Acoustic Evidence Diagnostic Report",
    )
    canvas.drawRightString(A4[0] - 18 * mm, 9.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(record: AnalysisRecord) -> bytes:
    """Generate a polished executive PDF diagnostic report for an AnalysisRecord."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title=f"VoxSense AI Report - {record.analysis_id}",
        author="VoxSense AI",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0F172A")
    purple = colors.HexColor("#6D28D9")
    cyan = colors.HexColor("#0891B2")
    slate = colors.HexColor("#334155")
    muted = colors.HexColor("#64748B")
    bg_light = colors.HexColor("#F8FAFC")
    border_col = colors.HexColor("#CBD5E1")

    h1_style = ParagraphStyle(
        "VxH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=17,
        textColor=colors.white,
        leading=21,
        spaceAfter=2,
    )
    sub_style = ParagraphStyle(
        "VxSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#CBD5E1"),
        leading=12,
    )
    sec_style = ParagraphStyle(
        "VxSec",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        textColor=navy,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "VxBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        textColor=slate,
        leading=13.5,
        spaceAfter=4,
    )
    bullet_style = ParagraphStyle(
        "VxBullet",
        parent=body_style,
        leftIndent=12,
        bulletIndent=4,
        spaceAfter=2.5,
    )
    disclaimer_style = ParagraphStyle(
        "VxDisclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.0,
        textColor=colors.HexColor("#475569"),
        leading=11.5,
    )

    story: List[Any] = []
    usable_w = A4[0] - 36 * mm

    # 1. Top Branded Banner
    banner_data = [
        [
            Paragraph("VOXSENSE AI", h1_style),
            Paragraph(
                f"<b>Report ID:</b> {record.analysis_id}<br/>"
                f"<b>Generated:</b> {record.timestamp}<br/>"
                f"<b>Source:</b> {record.source_name} ({record.input_mode})",
                ParagraphStyle("MetaR", parent=sub_style, alignment=TA_RIGHT),
            ),
        ],
        [
            Paragraph("Female Voice Emotion Detection & Acoustic Evidence Report", sub_style),
            Paragraph("", sub_style),
        ],
    ]
    banner_tbl = Table(banner_data, colWidths=[usable_w * 0.58, usable_w * 0.42])
    banner_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), navy),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
                ("LINEBELOW", (0, -1), (-1, -1), 2.5, purple),
            ]
        )
    )
    story.append(banner_tbl)
    story.append(Spacer(1, 8))

    # 2. Executive KPI Summary Row
    if record.screening.passed and record.prediction is not None:
        pred_label = record.prediction.predicted_emotion.upper()
        conf_str = f"{record.prediction.confidence * 100:.1f}%"
        screen_str = "PASSED"
        screen_color = colors.HexColor("#059669")
    else:
        pred_label = "WITHHELD"
        conf_str = "N/A"
        screen_str = "REJECTED"
        screen_color = colors.HexColor("#DC2626")

    kpi_label_style = ParagraphStyle("KL", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.5, textColor=muted, alignment=TA_CENTER)
    kpi_val_style = ParagraphStyle("KV", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=13, textColor=navy, alignment=TA_CENTER)

    kpi_tbl = Table(
        [
            [
                Paragraph("PREDICTED EMOTION", kpi_label_style),
                Paragraph("CONFIDENCE", kpi_label_style),
                Paragraph("VOICE SCREENING", kpi_label_style),
                Paragraph("MEDIAN PITCH (F0)", kpi_label_style),
                Paragraph("SPEECH DURATION", kpi_label_style),
            ],
            [
                Paragraph(pred_label, ParagraphStyle("KVE", parent=kpi_val_style, textColor=purple)),
                Paragraph(conf_str, ParagraphStyle("KVC", parent=kpi_val_style, textColor=cyan)),
                Paragraph(screen_str, ParagraphStyle("KVS", parent=kpi_val_style, textColor=screen_color)),
                Paragraph(f"{record.screening.measured_median_f0_hz:.1f} Hz", kpi_val_style),
                Paragraph(f"{record.trimmed_duration_sec:.2f} s", kpi_val_style),
            ],
        ],
        colWidths=[usable_w / 5.0] * 5,
    )
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg_light),
                ("BOX", (0, 0), (-1, -1), 0.75, border_col),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 6))

    # 3. Acoustic Voice-Profile Screening Section
    story.append(Paragraph("1. Acoustic Voice-Profile Screening Result", sec_style))
    story.append(
        Paragraph(
            f"<b>Status:</b> {record.screening.profile_status} &nbsp;|&nbsp; "
            f"<b>Preset:</b> {record.screening.preset_name} "
            f"({record.screening.threshold_min_f0_hz:.0f}–{record.screening.threshold_max_f0_hz:.0f} Hz) &nbsp;|&nbsp; "
            f"<b>Profile Match Score:</b> {record.screening.acoustic_match_score:.1f}/100",
            body_style,
        )
    )
    story.append(Paragraph(record.screening.reason, body_style))

    if not record.screening.passed:
        warn_tbl = Table(
            [[Paragraph(f"<b>Action Required:</b> {record.screening.user_guidance}", body_style)]],
            colWidths=[usable_w],
        )
        warn_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                    ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#DC2626")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        story.append(Spacer(1, 4))
        story.append(warn_tbl)

    story.append(Spacer(1, 4))
    story.append(Paragraph(ACOUSTIC_SCREENING_DISCLAIMER, disclaimer_style))

    # 4. Emotion Classification & AI Explanation (ONLY if screening passed)
    if record.screening.passed and record.prediction is not None:
        pred = record.prediction
        story.append(Spacer(1, 4))
        story.append(HRFlowable(width="100%", thickness=0.6, color=border_col))
        story.append(Paragraph("2. AI Acoustic Emotion Explanation", sec_style))
        story.append(
            Paragraph(
                f"<b>Active Model:</b> {pred.model_name} &nbsp;|&nbsp; "
                f"<b>Trained Labels:</b> {', '.join(pred.supported_labels)}",
                ParagraphStyle("ModMeta", parent=body_style, fontSize=8.3, textColor=muted),
            )
        )

        # Narrative callout box
        narr_tbl = Table(
            [[Paragraph(f"<b>Acoustic Summary:</b> {pred.explanation.narrative}", body_style)]],
            colWidths=[usable_w],
        )
        narr_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F5F3FF")),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.0, purple),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDD6FE")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        story.append(narr_tbl)
        story.append(Spacer(1, 5))

        story.append(Paragraph("<b>Measured Acoustic Evidence:</b>", body_style))
        for pt in pred.explanation.evidence_points:
            story.append(Paragraph(f"&bull; {pt}", bullet_style))

        story.append(Spacer(1, 3))
        story.append(Paragraph(f"<b>Confidence Assessment:</b> {pred.explanation.confidence_interpretation}", body_style))
        story.append(Paragraph(pred.explanation.scientific_disclaimer, disclaimer_style))

        # Probability chart image
        story.append(Spacer(1, 6))
        story.append(Paragraph("3. Emotion Probability Distribution", sec_style))
        prob_buf = _render_probability_chart_png(pred)
        story.append(RLImage(prob_buf, width=usable_w, height=usable_w * 0.34))

    # 5. Waveform & Pitch Trajectory Chart
    wf_buf = _render_waveform_chart_png(record)
    if wf_buf is not None:
        story.append(Spacer(1, 6))
        sec_num = "4" if (record.screening.passed and record.prediction is not None) else "2"
        story.append(Paragraph(f"{sec_num}. Waveform & Fundamental Frequency (F0) Profile", sec_style))
        aspect = 0.42 if record.f0_times is not None else 0.24
        story.append(RLImage(wf_buf, width=usable_w, height=usable_w * aspect))

    # 6. Acoustic Telemetry Table
    story.append(Spacer(1, 6))
    sec_num_tbl = "5" if (record.screening.passed and record.prediction is not None) else "3"
    story.append(Paragraph(f"{sec_num_tbl}. Extracted Acoustic Telemetry", sec_style))
    feat = record.acoustic_summary
    telemetry_rows = [
        ["Metric", "Measured Value", "Metric", "Measured Value"],
        [
            "Median Pitch (F0)",
            f"{feat.get('f0_median_hz', 0.0):.1f} Hz",
            "Spectral Centroid",
            f"{feat.get('spectral_centroid_mean_hz', 0.0):.1f} Hz",
        ],
        [
            "Mean Pitch (F0)",
            f"{feat.get('f0_mean_hz', 0.0):.1f} Hz",
            "Spectral Rolloff",
            f"{feat.get('spectral_rolloff_mean_hz', 0.0):.1f} Hz",
        ],
        [
            "Pitch Std Dev (F0 SD)",
            f"{feat.get('f0_std_hz', 0.0):.1f} Hz",
            "Spectral Bandwidth",
            f"{feat.get('spectral_bandwidth_mean_hz', 0.0):.1f} Hz",
        ],
        [
            "Pitch IQR (25th–75th)",
            f"{feat.get('f0_iqr_hz', 0.0):.1f} Hz",
            "Zero-Crossing Rate",
            f"{feat.get('zcr_mean', 0.0):.4f}",
        ],
        [
            "Vocal Energy (RMS)",
            f"{feat.get('rms_db', 0.0):.1f} dBFS",
            "Harmonic Ratio",
            f"{feat.get('harmonic_ratio', 0.0) * 100:.1f}%",
        ],
        [
            "Energy Dynamic Range",
            f"{feat.get('energy_dynamic_range_db', 0.0):.1f} dB",
            "Onset Delivery Rate",
            f"{feat.get('onset_rate_per_sec', 0.0):.2f} / sec",
        ],
        [
            "Estimated SNR",
            f"{record.estimated_snr_db:.1f} dB",
            "Silence Ratio",
            f"{record.silence_ratio * 100:.1f}%",
        ],
    ]
    t_tbl = Table(telemetry_rows, colWidths=[usable_w * 0.27, usable_w * 0.23, usable_w * 0.27, usable_w * 0.23])
    t_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("TEXTCOLOR", (0, 1), (-1, -1), slate),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, bg_light]),
                ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t_tbl)

    doc.build(story, onFirstPage=_add_page_footer, onLaterPages=_add_page_footer)
    return buffer.getvalue()
