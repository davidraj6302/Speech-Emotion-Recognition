"""Generate a professional 16:9 PowerPoint presentation (.pptx) from verified SER & ASR artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

from config.settings import FIGURES_DIR, REPORTS_DIR

# Palette (Executive Navy + Slate + Teal Accent)
NAVY = RGBColor(15, 23, 42)        # #0F172A
NAVY_MID = RGBColor(30, 41, 59)    # #1E293B
ACCENT = RGBColor(14, 165, 233)    # #0EA5E9
ACCENT_DARK = RGBColor(3, 105, 161)
BG_LIGHT = RGBColor(248, 250, 252) # #F8FAFC
WHITE = RGBColor(255, 255, 255)
BORDER = RGBColor(203, 213, 225)   # #CBD5E1
TEXT_DARK = RGBColor(15, 23, 42)
TEXT_MUTED = RGBColor(71, 85, 105)
SUCCESS = RGBColor(21, 128, 61)
AMBER = RGBColor(180, 83, 9)


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, section_tag: str, title_text: str, slide_num: int, total_slides: int) -> None:
    _set_bg(slide, BG_LIGHT)
    # Top navy banner
    banner = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.fill.background()

    # Thin accent strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.05))
    strip.fill.solid()
    strip.fill.fore_color.rgb = ACCENT
    strip.line.fill.background()

    # Section pill
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.18), Inches(2.55), Inches(0.28))
    pill.fill.solid()
    pill.fill.fore_color.rgb = ACCENT_DARK
    pill.line.fill.background()
    tf_p = pill.text_frame
    tf_p.word_wrap = False
    tf_p.margin_left = tf_p.margin_right = tf_p.margin_top = tf_p.margin_bottom = 0
    p_p = tf_p.paragraphs[0]
    p_p.alignment = PP_ALIGN.CENTER
    r_p = p_p.add_run()
    r_p.text = section_tag.upper()
    r_p.font.size = Pt(9.5)
    r_p.font.bold = True
    r_p.font.color.rgb = WHITE

    # Slide title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.46), Inches(11.8), Inches(0.52))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_text
    r.font.size = Pt(23)
    r.font.bold = True
    r.font.color.rgb = WHITE

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(10.5), Inches(0.28))
    ft_tf = ft.text_frame
    ft_p = ft_tf.paragraphs[0]
    ft_r = ft_p.add_run()
    ft_r.text = "Speech Recognition & Speech Emotion Classification | Electronics & Communication Engineering"
    ft_r.font.size = Pt(9.5)
    ft_r.font.color.rgb = TEXT_MUTED

    pg = slide.shapes.add_textbox(Inches(11.8), Inches(7.12), Inches(1.0), Inches(0.28))
    pg_p = pg.text_frame.paragraphs[0]
    pg_p.alignment = PP_ALIGN.RIGHT
    pg_r = pg_p.add_run()
    pg_r.text = f"{slide_num} / {total_slides}"
    pg_r.font.size = Pt(9.5)
    pg_r.font.bold = True
    pg_r.font.color.rgb = TEXT_MUTED


def _add_card(slide, left: float, top: float, width: float, height: float, title: str, bullets: list[str], title_color: RGBColor = ACCENT_DARK) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.0)

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(height - 0.30))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(8)
    r0 = p0.add_run()
    r0.text = title
    r0.font.size = Pt(14.5)
    r0.font.bold = True
    r0.font.color.rgb = title_color

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(5.5)
        p.line_spacing = 1.15
        if ":" in b and not b.startswith("http"):
            head, rest = b.split(":", 1)
            r_b = p.add_run()
            r_b.text = "• " + head + ":"
            r_b.font.size = Pt(11.5)
            r_b.font.bold = True
            r_b.font.color.rgb = TEXT_DARK
            r_r = p.add_run()
            r_r.text = rest
            r_r.font.size = Pt(11.5)
            r_r.font.color.rgb = TEXT_MUTED
        else:
            r = p.add_run()
            r.text = "• " + b
            r.font.size = Pt(11.5)
            r.font.color.rgb = TEXT_DARK


def _add_kpi_box(slide, left: float, top: float, width: float, height: float, label: str, value: str, color: RGBColor = ACCENT_DARK) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = BORDER
    box.line.width = Pt(1.0)

    tb = slide.shapes.add_textbox(Inches(left + 0.1), Inches(top + 0.1), Inches(width - 0.2), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = value
    r1.font.size = Pt(20)
    r1.font.bold = True
    r1.font.color.rgb = color

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.size = Pt(9.5)
    r2.font.color.rgb = TEXT_MUTED


def build_presentation(out_path: Path = REPORTS_DIR / "Speech_Emotion_Recognition_Presentation.pptx") -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total_slides = 9

    # ------------------------------------------------------------------
    # Slide 1: Title Slide
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(1.65), Inches(0.12), Inches(3.8))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = ACCENT
    accent_bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.2), Inches(1.65), Inches(11.0), Inches(4.2))
    tf = tb.text_frame
    tf.word_wrap = True

    p_kicker = tf.paragraphs[0]
    p_kicker.space_after = Pt(14)
    rk = p_kicker.add_run()
    rk.text = "MINOR PROJECT  |  ELECTRONICS & COMMUNICATION ENGINEERING"
    rk.font.size = Pt(13)
    rk.font.bold = True
    rk.font.color.rgb = ACCENT

    p_title = tf.add_paragraph()
    p_title.space_after = Pt(16)
    rt = p_title.add_run()
    rt.text = "Speech Recognition & Speech Emotion Classification System"
    rt.font.size = Pt(38)
    rt.font.bold = True
    rt.font.color.rgb = WHITE

    p_sub = tf.add_paragraph()
    p_sub.space_after = Pt(28)
    rs = p_sub.add_run()
    rs.text = (
        "Strict Neutral-Only Anomaly Detection, Local Offline Whisper ASR, "
        "13D/39D MFCC Signal Processing, and Multi-Model SER Evaluation"
    )
    rs.font.size = Pt(17)
    rs.font.color.rgb = RGBColor(203, 213, 225)

    p_meta = tf.add_paragraph()
    rm = p_meta.add_run()
    rm.text = "Datasets: Berlin EmoDB (535 utterances, 10 speakers) & Custom English (15 clips)  |  Interface: Streamlit Web App"
    rm.font.size = Pt(12)
    rm.font.color.rgb = RGBColor(148, 163, 184)

    # ------------------------------------------------------------------
    # Slide 2: (1) Introduction
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "1. Introduction", "Introduction to Speech Recognition & Emotion Analysis", 2, total_slides)

    _add_card(
        s2, 0.55, 1.35, 6.2, 5.45,
        "Overview & Motivation",
        [
            "Dual Speech Channels: Spoken audio carries both linguistic content (what is said) and paralinguistic cues (how it is said via pitch, energy, and spectral envelope).",
            "Decoupled Architecture: Speech-to-Text (ASR) transcribes spoken words independently from vocal affect / emotion analysis.",
            "DSP & MFCC Foundation: Short-time Fourier analysis and Mel-Frequency Cepstral Coefficients (13 static + Δ + ΔΔ = 39D) compactly capture vocal tract dynamics.",
            "Scientific Scope: Vocal pattern classifiers estimate acoustic expression patterns—not definitive internal psychological states.",
            "Real-World Applications: Human-computer interaction, voice assistants, call-center quality monitoring, and assistive communication.",
        ],
    )

    mfcc_img = FIGURES_DIR / "mfcc_39_example.png"
    if mfcc_img.is_file():
        frame = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.0), Inches(1.35), Inches(5.78), Inches(5.45))
        frame.adjustments[0] = 0.03
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = BORDER
        s2.shapes.add_picture(str(mfcc_img), Inches(7.12), Inches(1.50), width=Inches(5.54))
        cap = s2.shapes.add_textbox(Inches(7.12), Inches(6.25), Inches(5.54), Inches(0.45))
        cp = cap.text_frame.paragraphs[0]
        cp.alignment = PP_ALIGN.CENTER
        cr = cp.add_run()
        cr.text = "39-Dimensional MFCC Representation (13 Static + 13 Delta + 13 Delta-Delta)"
        cr.font.size = Pt(10)
        cr.font.color.rgb = TEXT_MUTED

    # ------------------------------------------------------------------
    # Slide 3: (2) Problem Statement and Objective
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "2. Problem Statement & Objective", "Problem Statement and Project Objectives", 3, total_slides)

    _add_card(
        s3, 0.55, 1.35, 5.95, 5.45,
        "Problem Statement & Identified Gaps",
        [
            "Data & Label Scarcity: Emotional labels are expensive and unbalanced; often only neutral speech is reliably available for baseline calibration.",
            "Speaker & Calibration Leakage: Splitting utterances randomly or tuning thresholds on emotional data inflates accuracy and fails on unseen speakers.",
            "Browser Microphone & Decoding Issues: Hardware sample-rate locks (44.1/48 kHz) and missing codecs break browser audio capture and WebM/MP3 loading.",
            "Suboptimal Transcription: Lightweight tiny ASR models and aggressive silence trimming degrade word accuracy on real speech.",
            "Feature & Model Fragmentation: Legacy 893-dim vectors lack temporal modeling (HMM / Hierarchical Neural Networks) and standardized evaluation.",
        ],
        title_color=AMBER,
    )

    _add_card(
        s3, 6.8, 1.35, 5.98, 5.45,
        "Core Project Objectives",
        [
            "Strict Neutral-Only Baseline: Train and calibrate a one-class anomaly detector exclusively on neutral speech, tested against unseen neutral and emotional clips.",
            "Unified Audio Pipeline: Standardize mono conversion, 16 kHz resampling, silence trimming, peak normalization, and corrupt/silent audio checks.",
            "Standardized MFCC Extractors: Implement and unit-test 13D static and 39D dynamic MFCC extractors while preserving legacy 893D baselines.",
            "Accurate Offline ASR: Upgrade to local faster-whisper (small) on untrimmed audio and benchmark WER/CER on verified German & English clips.",
            "Comprehensive Benchmark & UI: Evaluate SVM, RF, Gaussian HMM, PyTorch DNN, HNN, and DNN-HNN-HMM Hybrid in an interactive 11-tab Streamlit app.",
        ],
        title_color=SUCCESS,
    )

    # ------------------------------------------------------------------
    # Slide 4: (3) Methodology — Datasets & Pipeline
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "3. Methodology", "System Architecture, Datasets & Speaker-Disjoint Splits", 4, total_slides)

    _add_card(
        s4, 0.55, 1.35, 6.25, 5.45,
        "Leakage-Free Dataset & Pipeline Design",
        [
            "Berlin EmoDB (535 clips, 16 kHz, 7 classes): Angry, Boredom, Disgust, Fear, Happy, Neutral, Sad (Surprise absent—never fabricated).",
            "Strict Speaker-Disjoint Partitions: Train = 243 clips (5 speakers: 03, 08, 09, 10, 11); Val = 61 clips (speaker 13); Held-out Test = 231 clips (4 unseen speakers: 12, 14, 15, 16).",
            "Strict Neutral-Only Split: Train = 43 neutral (5 speakers); Val = 9 neutral (speaker 13); LOSO CV = 52 neutral; Test = 27 neutral + 204 unseen emotional.",
            "Custom English Pilot (15 clips): Angry, Happy, Sad—used for cross-language evaluation and qualitative ASR testing.",
            "Common Preprocessing: Soundfile + PyAV + Librosa loader, 16 kHz mono, untrimmed ASR signal preserved, top_db=30 trimming & peak norm for SER.",
        ],
    )

    dist_img = FIGURES_DIR / "dataset_distribution.png"
    if dist_img.is_file():
        frame = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.05), Inches(1.35), Inches(5.73), Inches(5.45))
        frame.adjustments[0] = 0.03
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = BORDER
        s4.shapes.add_picture(str(dist_img), Inches(7.18), Inches(1.85), width=Inches(5.48))
        cap = s4.shapes.add_textbox(Inches(7.18), Inches(5.95), Inches(5.48), Inches(0.6))
        cp = cap.text_frame.paragraphs[0]
        cp.alignment = PP_ALIGN.CENTER
        cr = cp.add_run()
        cr.text = "EmoDB Speaker-Disjoint Class Distribution (0 Speaker Overlap)"
        cr.font.size = Pt(10.5)
        cr.font.color.rgb = TEXT_MUTED

    # ------------------------------------------------------------------
    # Slide 5: (3) Methodology — Models & ASR
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "3. Methodology", "Feature Extraction, Modeling & Local Speech-to-Text", 5, total_slides)

    _add_card(
        s5, 0.55, 1.35, 3.9, 5.45,
        "1. Neutral-Only Anomaly Model",
        [
            "Strict Neutral Training: StandardScaler + PCA (90% var, 16 comps) fit on 43 neutral clips only.",
            "Neutral-Only Selection: LOSO CV across 6 neutral speakers compared Mahalanobis, One-Class SVM, and Gaussian NLL (selected gaussian_nll).",
            "Neutral-Only Threshold: Set at 85th percentile (38.8333) of unseen neutral val speaker 13.",
            "Outputs: Neutral-like vs Deviates from neutral baseline (never fakes emotion classes).",
        ],
    )

    _add_card(
        s5, 4.7, 1.35, 4.05, 5.45,
        "2. Supervised SER Architectures",
        [
            "MFCC Extraction: n_mfcc=13 (65D pooled) and 39D MFCC+Δ+ΔΔ (195D pooled & frame sequences).",
            "Classical ML: Balanced RBF SVM & Random Forest tuned via 5-fold speaker GroupKFold.",
            "Gaussian HMM: Class-conditional diagonal HMMs over 39D sequences (n_states=2 on val).",
            "PyTorch DNN & HNN: Pooled MLP (195→128→64→7) and 2-level masked Conv1D + Attention HNN.",
            "DNN-HNN-HMM Hybrid: Temperature-calibrated convex blend selected on validation macro-F1.",
        ],
    )

    _add_card(
        s5, 9.0, 1.35, 3.78, 5.45,
        "3. Local Whisper ASR & UI",
        [
            "Offline Engine: faster-whisper (small default, int8 CPU, cached locally in models/whisper_cache/).",
            "Languages: Auto-detect plus manual English, German, Telugu, Hindi, French, Spanish.",
            "Hallucination Guards: condition_on_previous_text=False, beam_size=5, uncertainty alerts (<70%).",
            "Browser Microphone: Native sample_rate=None capture + Clear / Record Again state management.",
        ],
    )

    # ------------------------------------------------------------------
    # Slide 6: (4) Experimental Results — Neutral Baseline & ASR
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "4. Experimental Results", "Strict Neutral-Only Baseline & Whisper ASR Results", 6, total_slides)

    _add_kpi_box(s6, 0.55, 1.30, 2.35, 1.0, "Neutral Recall (Spec.)", "96.30%", SUCCESS)
    _add_kpi_box(s6, 3.05, 1.30, 2.35, 1.0, "Emotional Recall (TPR)", "53.43%", ACCENT_DARK)
    _add_kpi_box(s6, 5.55, 1.30, 2.35, 1.0, "Balanced Accuracy", "74.86%", ACCENT_DARK)
    _add_kpi_box(s6, 8.05, 1.30, 2.35, 1.0, "Neutral ROC-AUC / PR", "0.837 / 0.975", ACCENT_DARK)
    _add_kpi_box(s6, 10.55, 1.30, 2.23, 1.0, "Whisper Small WER", "5.73%", SUCCESS)

    nb_img = FIGURES_DIR / "neutral_baseline_analysis.png"
    if nb_img.is_file():
        frame = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(2.45), Inches(6.55), Inches(4.45))
        frame.adjustments[0] = 0.03
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = BORDER
        s6.shapes.add_picture(str(nb_img), Inches(0.68), Inches(2.53), height=Inches(4.28))

    _add_card(
        s6, 7.30, 2.45, 5.48, 4.45,
        "Strict Test & ASR Findings",
        [
            "Neutral-Only Test (27 Neutral, 204 Emotional): Precision 99.09%, F1 69.43%, FPR 3.70%, FNR 46.57%, Confusion Matrix [[26, 1], [95, 109]].",
            "Per-Emotion Sensitivity: High-arousal deviations (Angry, Sad, Happy) separate strongly; low-arousal Boredom overlaps more with Neutral.",
            "German EmoDB ASR (20 test clips, db.yaml refs): Whisper tiny achieved 18.23% WER / 6.92% CER (4/20 exact); Whisper small reduced error to 5.73% WER / 2.60% CER (12/20 exact), 100% language accuracy.",
            "English Custom Audio (15 clips): 15/15 non-empty transcriptions and 15/15 English detected.",
        ],
    )

    # ------------------------------------------------------------------
    # Slide 7: (4) Experimental Results — Supervised Benchmark
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "4. Experimental Results", "Supervised Multiclass Benchmark (EmoDB Held-Out Test, n = 231)", 7, total_slides)

    # Compact comparison table on the left
    rows_data = [
        ["Model", "Features", "Acc.", "Macro F1", "ROC-AUC"],
        ["DNN-HNN-HMM Hybrid", "39D Seq+Pool", "70.13%", "67.76%", "0.9307"],
        ["SVM (39-dim MFCC)", "39D Pooled", "69.70%", "66.20%", "0.9309"],
        ["DNN (39-dim MFCC)", "39D Pooled", "67.97%", "65.18%", "0.9232"],
        ["DNN-HNN Hybrid (Pred)", "39D Seq+Pool", "66.23%", "63.82%", "0.9373"],
        ["Random Forest (39-dim)", "39D Pooled", "67.10%", "63.66%", "0.9247"],
        ["HNN (Hierarchical)", "39D Seq", "65.80%", "63.23%", "0.9192"],
        ["Legacy SVM (Baseline)", "893D DSP", "67.10%", "63.03%", "0.9228"],
        ["SVM (Static 13 MFCC)", "13D Pooled", "66.67%", "62.55%", "0.8962"],
        ["Gaussian HMM (Seq)", "39D Seq", "64.07%", "61.57%", "0.9000"],
        ["Legacy Random Forest", "893D DSP", "58.44%", "52.78%", "0.9213"],
    ]

    tbl_shape = s7.shapes.add_table(len(rows_data), 5, Inches(0.55), Inches(1.35), Inches(6.25), Inches(5.35))
    tbl = tbl_shape.table
    col_widths = [Inches(2.25), Inches(1.30), Inches(0.85), Inches(0.95), Inches(0.90)]
    for idx, w in enumerate(col_widths):
        tbl.columns[idx].width = w

    for r_idx, row in enumerate(rows_data):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            fill = cell.fill
            fill.solid()
            if r_idx == 0:
                fill.fore_color.rgb = NAVY
            elif r_idx == 1:
                fill.fore_color.rgb = RGBColor(224, 242, 254)
            elif r_idx % 2 == 0:
                fill.fore_color.rgb = WHITE
            else:
                fill.fore_color.rgb = RGBColor(241, 245, 249)

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx < 2 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = val
            run.font.size = Pt(10)
            run.font.bold = r_idx in (0, 1)
            run.font.color.rgb = WHITE if r_idx == 0 else TEXT_DARK

    comp_img = FIGURES_DIR / "model_comparison.png"
    if comp_img.is_file():
        frame = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.0), Inches(1.35), Inches(5.78), Inches(5.35))
        frame.adjustments[0] = 0.03
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = BORDER
        s7.shapes.add_picture(str(comp_img), Inches(7.10), Inches(1.65), width=Inches(5.58))

    # ------------------------------------------------------------------
    # Slide 8: (5) Conclusion
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "5. Conclusion", "Conclusion, Limitations & Future Scope", 8, total_slides)

    _add_card(
        s8, 0.55, 1.35, 6.0, 5.45,
        "Key Conclusions",
        [
            "Strict Neutral-Only Detection Works: Trained exclusively on 43 neutral utterances, Gaussian NLL achieved 96.30% neutral specificity and 0.8368 ROC-AUC on unseen speakers without any emotional leakage.",
            "Dynamic MFCCs Outperform Static & Legacy Features: 39D MFCC+Δ+ΔΔ improved SVM (69.70% vs 67.10%) and Random Forest (67.10% vs 58.44%).",
            "Hybrid Sequence + Neural Fusion Leads: Calibrated DNN-HNN-HMM reached 70.13% accuracy and 67.76% macro-F1 on speaker-disjoint EmoDB.",
            "Accurate Local ASR & Working Mic UI: Whisper small lowered German WER from 18.23% to 5.73%; native-rate mic capture and 16/16 pytest checks pass.",
        ],
        title_color=SUCCESS,
    )

    _add_card(
        s8, 6.8, 1.35, 5.98, 5.45,
        "Limitations & Future Work",
        [
            "Low-Arousal Acoustic Overlap: Without emotional training data, Boredom and Disgust overlap partially with neutral speech (53.43% overall anomaly recall).",
            "Dataset Scope & Domain Shift: EmoDB uses 535 acted German studio clips (no Surprise class); cross-language transfer to custom English remains challenging.",
            "Future Scope — Larger Multi-Speaker Neutral Corpora: Expand neutral training across diverse microphones, accents, and spontaneous conversational speech.",
            "Future Scope — Self-Supervised Speech Encoders: Evaluate wav2vec 2.0 / HuBERT embeddings alongside MFCC features for cross-lingual robustness.",
        ],
        title_color=ACCENT_DARK,
    )

    # ------------------------------------------------------------------
    # Slide 9: (6) References
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "6. References", "References & Open-Source Frameworks", 9, total_slides)

    _add_card(
        s9, 0.55, 1.35, 12.23, 5.45,
        "Academic Literature & Software Libraries",
        [
            "[1] Burkhardt, F., Paeschke, A., Rolfes, M., Sendlmeier, W., & Weiss, B. (2005). A Database of German Emotional Speech (Berlin EmoDB). Interspeech, 1517–1520.",
            "[2] Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. IEEE TASSP, 28(4), 357–366.",
            "[3] Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE, 77(2), 257–286.",
            "[4] Radford, A., et al. (2023). Robust Speech Recognition via Large-Scale Weak Supervision (Whisper). ICML / faster-whisper CTranslate2 engine.",
            "[5] Schuller, B., Rigoll, G., & Lang, M. (2003). Hidden Markov model-based speech emotion recognition. IEEE ICASSP.",
            "[6] McFee, B., et al. (2015). librosa: Audio and Music Signal Analysis in Python. SciPy Proceedings.",
            "[7] Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825–2830.",
            "[8] Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.",
            "[9] Streamlit Inc. (2026). Streamlit Audio Input & Interactive Web Application Framework (v1.67.0).",
        ],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Presentation saved successfully: {out_path} ({len(prs.slides)} slides)")
    return out_path


if __name__ == "__main__":
    build_presentation()
    sys.exit(0)
