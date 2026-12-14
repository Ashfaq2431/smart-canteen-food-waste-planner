"""Generate the 11-slide PowerPoint presentation aligned with the user's template and real ML-05 project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from src.config_loader import ROOT_DIR, load_config


WHITE = RGBColor(236, 244, 246)
PURE_WHITE = RGBColor(255, 255, 255)
TEAL_ACCENT = RGBColor(103, 232, 249)
MUTED_LIGHT = RGBColor(186, 210, 216)
ROW_DARK = RGBColor(18, 48, 56)
ROW_ALT = RGBColor(26, 63, 72)
HDR_DARK = RGBColor(10, 32, 38)


def _create_teal_gradient_bg(out_path: Path, width: int = 1600, height: int = 900) -> Path:
    """Create a smooth dark teal radial-gradient slide background matching the user's theme."""
    y, x = np.ogrid[:height, :width]
    cx, cy = width * 0.52, height * 0.48
    dist = np.sqrt(((x - cx) / (width * 0.62)) ** 2 + ((y - cy) / (height * 0.65)) ** 2)
    dist = np.clip(dist, 0.0, 1.0)

    # Center glow (#2d6469) -> Edge dark (#102630)
    r = (45 * (1 - dist) + 16 * dist).astype(np.uint8)
    g = (100 * (1 - dist) + 38 * dist).astype(np.uint8)
    b = (105 * (1 - dist) + 48 * dist).astype(np.uint8)
    rgb = np.dstack([r, g, b])
    Image.fromarray(rgb, mode="RGB").save(out_path)
    return out_path


def _create_workflow_diagram(out_path: Path) -> Path:
    """Render a clean vertical flowchart matching the actual ML-05 project pipeline."""
    fig, ax = plt.subplots(figsize=(6.4, 7.6), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12.6)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    # Header bar
    hdr = patches.FancyBboxPatch((0.6, 11.75), 8.8, 0.68, boxstyle="round,pad=0.08,rounding_size=0.18", fc="#0a3d62", ec="none")
    ax.add_patch(hdr)
    ax.text(5.0, 12.09, "Smart Canteen Food Waste Planner (ML-05)\nActual System Workflow", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")

    steps = [
        ("Start", "#b8e994", "#1e3799", True),
        ("Ingest Immutable Raw Logs + 2-Day Spot Counts", "#dff9fb", "#130f40", False),
        ("FR-01 Balance Check & NFR-03 Closure Override", "#e0d4fc", "#2c2c54", False),
        ("FR-03 Stock-Out Censoring & Tobit Calibration", "#d1f2eb", "#0e6251", False),
        ("Causal Feature Engineering (.shift(1) Lags + Calendar)", "#fdebd0", "#7e5109", False),
        ("Quantile HGB Forecast + Conformal P10–P90 Intervals", "#d6eaf8", "#1b4f72", False),
        ("Newsvendor Safe Qty + NFR-01 Shelf-Life Caps", "#e8daef", "#4a235a", False),
        ("Streamlit Dashboard (app.py) & Manager Override (FR-05)", "#d4efdf", "#145a32", False),
        ("3-Policy Cost Simulator & Verification (AT-01..AT-03)", "#fcf3cf", "#7d6608", False),
        ("Generate Evidence Report & PDF (final_report.pdf)", "#ebdef0", "#512e5f", False),
        ("End", "#f5b7b1", "#78281f", True),
    ]

    ys = np.linspace(11.15, 0.55, len(steps))
    box_h = 0.64
    for idx, (label, fc, tc, is_pill) in enumerate(steps):
        y = ys[idx]
        w = 3.2 if is_pill else 7.8
        x0 = 5.0 - w / 2
        r_size = 0.30 if is_pill else 0.12
        box = patches.FancyBboxPatch((x0, y - box_h / 2), w, box_h, boxstyle=f"round,pad=0.04,rounding_size={r_size}", fc=fc, ec="#34495e", lw=1.1)
        ax.add_patch(box)
        ax.text(5.0, y, label, ha="center", va="center", color=tc, fontsize=8.8 if not is_pill else 9.5, fontweight="bold")

        if idx < len(steps) - 1:
            y_next = ys[idx + 1]
            ax.annotate(
                "",
                xy=(5.0, y_next + box_h / 2 + 0.04),
                xytext=(5.0, y - box_h / 2 - 0.04),
                arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=1.5),
            )

    plt.tight_layout(pad=0.2)
    plt.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def _set_bg(slide, bg_img_path: Path) -> None:
    slide.shapes.add_picture(str(bg_img_path), Inches(0), Inches(0), width=Inches(13.333), height=Inches(7.5))


def _add_slide_title(slide, title: str) -> None:
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.45), Inches(12.0), Inches(0.95))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Segoe UI"
    p.font.size = Pt(34)
    p.font.bold = True
    p.font.color.rgb = WHITE


def _add_numbered_bullets(
    slide,
    items: List[str],
    left: float = 0.65,
    top: float = 1.55,
    width: float = 11.8,
    height: float = 5.3,
    font_size: int = 18,
    intro: str | None = None,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True

    if intro:
        p0 = tf.paragraphs[0]
        p0.text = intro
        p0.font.name = "Segoe UI"
        p0.font.size = Pt(font_size)
        p0.font.color.rgb = TEAL_ACCENT
        p0.font.bold = True
        p0.space_after = Pt(10)
        first = False

    for idx, text in enumerate(items, start=1):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        if ":" in text and not text.startswith("http"):
            lead, rest = text.split(":", 1)
            r1 = p.add_run()
            r1.text = f"{idx}) {lead}:"
            r1.font.name = "Segoe UI"
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = TEAL_ACCENT

            r2 = p.add_run()
            r2.text = rest
            r2.font.name = "Segoe UI"
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = WHITE
        else:
            p.text = f"{idx}) {text}"
            p.font.name = "Segoe UI"
            p.font.size = Pt(font_size)
            p.font.color.rgb = WHITE
        p.space_after = Pt(9)


def _add_footer(slide, slide_num: int) -> None:
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(7.08), Inches(12.0), Inches(0.3))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = f"ML-05: Smart Canteen Food Waste Planner  |  Cybernaut Mini Project  |  Slide {slide_num} of 11"
    p.font.name = "Segoe UI"
    p.font.size = Pt(10)
    p.font.color.rgb = MUTED_LIGHT


def _add_dark_table(slide, left: float, top: float, width: float, height: float, df: pd.DataFrame, font_pt: int = 11) -> None:
    rows, cols = len(df) + 1, len(df.columns)
    tbl_shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table

    for c_idx, col_name in enumerate(df.columns):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = HDR_DARK
        p = cell.text_frame.paragraphs[0]
        p.text = str(col_name)
        p.font.name = "Segoe UI"
        p.font.size = Pt(font_pt)
        p.font.bold = True
        p.font.color.rgb = TEAL_ACCENT

    for r_idx, (_, row) in enumerate(df.iterrows(), start=1):
        for c_idx, val in enumerate(row.values):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = ROW_ALT if r_idx % 2 == 0 else ROW_DARK
            p = cell.text_frame.paragraphs[0]
            p.text = "" if pd.isna(val) else str(val)
            p.font.name = "Segoe UI"
            p.font.size = Pt(font_pt)
            p.font.color.rgb = WHITE


def generate_presentation(
    config: Dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> Path:
    """Create the 11-slide presentation aligned to the user's template and real ML-05 artifacts."""
    cfg = config or load_config()
    root = root_dir or ROOT_DIR
    art_dir = root / "artifacts"
    fig_dir = art_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    bg_path = _create_teal_gradient_bg(fig_dir / "slide_bg_teal.png")
    wf_path = _create_workflow_diagram(fig_dir / "fig6_ml05_workflow_diagram.png")

    recon_log = json.loads((root / "data" / "processed" / "cleaning_log.json").read_text(encoding="utf-8"))
    results_df = pd.read_csv(art_dir / "results_table.csv")
    policy_df = pd.read_csv(art_dir / "policy_simulation_holdout.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: Cover Slide
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, bg_path)
    tb = s1.shapes.add_textbox(Inches(0.75), Inches(1.55), Inches(11.8), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True

    p_title = tf.paragraphs[0]
    p_title.text = "SMART CANTEEN FOOD WASTE\nPLANNER"
    p_title.font.name = "Segoe UI"
    p_title.font.size = Pt(48)
    p_title.font.bold = True
    p_title.font.color.rgb = WHITE
    p_title.space_after = Pt(34)

    for line in [
        "Presented by: S. Gokula Krishnan",
        f"Mini Project  |  Project Code: {cfg['project']['code']} (Model v{cfg['project']['model_version']})",
        "CYBERNAUT ENDEAVOUR – TO EXPLORE",
    ]:
        p = tf.add_paragraph()
        p.text = line
        p.font.name = "Segoe UI"
        p.font.size = Pt(18)
        p.font.color.rgb = MUTED_LIGHT if "CYBERNAUT" not in line else TEAL_ACCENT
        p.space_after = Pt(8)

    # ------------------------------------------------------------------
    # SLIDE 2: Introduction
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, bg_path)
    _add_slide_title(s2, "Introduction:")
    _add_numbered_bullets(
        s2,
        [
            "Campus Canteen Challenge: Food waste from over-preparation and student dissatisfaction from early stock-outs happen daily across lunch and evening snack services.",
            "Dynamic Demand Drivers: Campus demand fluctuates across exam schedules, campus events, weekend dips, and rainy monsoon weather.",
            "Censoring Blind Spot: When popular items sell out early (47.84% of our open services), raw POS sales only show units prepared—not true unconstrained demand.",
            "Our ML-05 Solution: Combines a 56-day daily log (6 items, 2 meal slots) + 2-day counter spot counts with Quantile HistGradientBoosting and Newsvendor optimization.",
            "Measurable Impact: Cuts 14-day holdout stock-outs from 50.0% to 25.0% and lowers mismatch cost from INR 28,903 to INR 27,585 under strict shelf-life safety caps.",
        ],
        font_size=17,
    )
    _add_footer(s2, 2)

    # ------------------------------------------------------------------
    # SLIDE 3: Problem Statement
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, bg_path)
    _add_slide_title(s3, "Problem Statement:")
    _add_numbered_bullets(
        s3,
        [
            "Manual Rolling Estimates Lag: Canteens relying on simple recent averages under-prepare on event/rainy peaks and over-prepare during exam lunch dips.",
            "Perishable Waste Cost: Expensive items like Veg Paneer Thali (₹55 cost, 3.5h shelf life) and Masala Dosa (2.0h) cannot carry over across services.",
            "Frequent Stock-Outs: Under-preparing fast-moving snacks (Samosa Plate stocked out on 66.7% of open days) causes lost revenue and student turn-aways.",
            "Unreconciled Logs & Closures: Unplanned closures (e.g., 2026-09-04 utility shutdown) and ledger mismatches distort naive forecasts if not audited.",
            "Core Research Question: How much of each menu item should a campus canteen prepare to reduce waste without causing frequent stock-outs or violating food-safety limits?",
        ],
        font_size=17,
    )
    _add_footer(s3, 3)

    # ------------------------------------------------------------------
    # SLIDE 4: Objectives
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, bg_path)
    _add_slide_title(s4, "Objectives:")
    _add_numbered_bullets(
        s4,
        [
            "FR-01 Inventory Reconciliation: Verify prepared = sold + leftover + documented_disposal and flag mismatches for manager audit.",
            "FR-02 Baseline & ML Forecasting: Build a seasonal/rolling baseline and candidate ML models (Ridge, Random Forest, Quantile HistGradientBoosting).",
            "FR-03 Stock-Out Censoring & Safe Rules: Calibrate censored demand with 2-day spot counts (1.2736x uplift) and compute Newsvendor critical fractiles.",
            "FR-04 Three-Policy Cost Simulation: Compare waste cost vs. lost-sales cost across Baseline, ML Median, and Cost-Aware Safe policies.",
            "FR-05 Uncertainty & Manager Override: Present per-item P10–P90 conformal prediction intervals and log manager overrides in app.py / cli.py.",
            "NFR-01 to NFR-03 Safety & Governance: Enforce shelf-life/batch caps (no automated food-safety judgments), declare cost horizons, and allow manual closure corrections.",
        ],
        font_size=16,
    )
    _add_footer(s4, 4)

    # ------------------------------------------------------------------
    # SLIDE 5: System Architecture
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5, bg_path)
    _add_slide_title(s5, "System Architecture:")
    _add_numbered_bullets(
        s5,
        [
            "Immutable Data & Spot Counts: Loads 56-day raw logs (336 rows), event/weather calendar, and 2-day manual turn-away spot counts (data/raw/).",
            "Reconciliation & Closure Engine: Applies FR-01 balance checks (16 fixes logged) and NFR-03 closure corrections (src/reconcile_and_clean.py).",
            "Uncensoring & Causal Features: Estimates unconstrained demand via spot-count + Tobit right-tail calibration and builds .shift(1) open-day lags (src/features.py).",
            "Demand Forecasting Engine: Trains Quantile HistGradientBoosting (v1.0.0) with validation split-conformal calibration (+/- 4.36 units, src/models.py).",
            "Decision & Safety Optimizer: Computes Newsvendor prep quantities constrained by NFR-01 shelf-life & max batch caps (src/policies.py).",
            "Manager Dashboard & CLI: Serves live forecasts, 3-policy simulation, and override logging via Streamlit (app.py) and CLI (cli.py).",
        ],
        font_size=16,
        intro="Our end-to-end ML-05 pipeline operates in six reproducible stages:",
    )
    _add_footer(s5, 5)

    # ------------------------------------------------------------------
    # SLIDE 6: Demand Forecasting
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6, bg_path)
    _add_slide_title(s6, "Demand Forecasting:")
    _add_numbered_bullets(
        s6,
        [
            "Strict Chronological Split: Train (Days 1–35, 204 rows), Val (36–42, 42 rows), Holdout (43–56, 78 rows) with zero future target leakage.",
            "Five Benchmarked Models: Seasonal Rolling Baseline, Naive Censored GBR (control), Ridge, Random Forest, and Quantile HistGradientBoosting.",
            "Why Uncensoring Matters (AT-01): Naive GBR trained on raw sales suffers -7.71 bias (17.00% WAPE), whereas Champion achieves 12.03% WAPE & 4.55 Pinball q75.",
            "Conformal P10–P90 Intervals: Quantile outputs are split-conformal calibrated on validation residuals to quantify per-item demand risk.",
        ],
        left=0.65,
        top=1.45,
        width=6.05,
        height=5.2,
        font_size=15,
    )
    s6.shapes.add_picture(str(fig_dir / "fig4_baseline_vs_ml_holdout.png"), Inches(6.85), Inches(1.5), width=Inches(5.9))
    _add_footer(s6, 6)

    # ------------------------------------------------------------------
    # SLIDE 7: Preparation Recommendations (Three Policies)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    _set_bg(s7, bg_path)
    _add_slide_title(s7, "Preparation Recommendations:")
    _add_numbered_bullets(
        s7,
        [
            "Policy A — Seasonal Rolling Baseline: Weekday/weekend rolling average prep; produces INR 28,903 mismatch cost and 50.0% stock-outs.",
            "Policy B — Uncensored ML Median (Q50): Targets 50th percentile uncensored demand; cuts cost to INR 27,741 (35.7% stock-outs) but ignores asymmetric costs.",
            "Policy C — Cost-Aware Safe Quantity (Newsvendor + NFR-01): Uses critical fractile tau* = ((p-c)+s)/(p+w+s) clamped by shelf-life/batch caps; lowest cost INR 27,585, halves stock-outs to 25.0%, +INR 1,318 profit.",
            "Manager Override (FR-05): Kitchen managers can adjust any item quantity within NFR-01 batch caps with logged justification.",
        ],
        left=0.65,
        top=1.4,
        width=6.05,
        height=5.3,
        font_size=14.5,
        intro="Three simulated preparation policies over the 14-day holdout:",
    )
    s7.shapes.add_picture(str(fig_dir / "fig5_policy_cost_tradeoff.png"), Inches(6.85), Inches(1.85), width=Inches(5.9))
    _add_footer(s7, 7)

    # ------------------------------------------------------------------
    # SLIDE 8: Workflow Diagram
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    _set_bg(s8, bg_path)
    _add_slide_title(s8, "Workflow Diagram:")
    s8.shapes.add_picture(str(wf_path), Inches(3.8), Inches(0.65), height=Inches(6.35))
    _add_footer(s8, 8)

    # ------------------------------------------------------------------
    # SLIDE 9: Worked Example (Real ML-05 Items)
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    _set_bg(s9, bg_path)
    _add_slide_title(s9, "Example: Smart Canteen Food Waste Planner")

    sub_tb = s9.shapes.add_textbox(Inches(0.65), Inches(1.22), Inches(12.0), Inches(0.45))
    sp = sub_tb.text_frame.paragraphs[0]
    sp.text = "Real worked example using Samosa Plate (ITEM-05, Evening Snack: ₹12 cost, ₹30 price, ₹2 disposal, ₹15 shortage penalty, 4.5h shelf life) on Event Day 2026-09-22:"
    sp.font.name = "Segoe UI"
    sp.font.size = Pt(13.5)
    sp.font.color.rgb = TEAL_ACCENT

    ex_df = pd.DataFrame(
        [
            ("1. Load Calendar & Weather", "Service Date: 2026-09-22 | Meal Slot: evening_snack | Event Flag = 1 | Day Type = event"),
            ("2. Historical Audit (FR-01)", "Verifies past logs: prepared = sold + leftover; flags prior Samosa stock-outs (66.7% censored rate)"),
            ("3. Uncensoring (FR-03)", "Applies 2-day spot-count uplift (1.2736x) + Tobit tail so prior sell-outs do not pull forecast down"),
            ("4. Quantile HGB Forecast", "Predicts Mean = 140.4 units with conformal P10–P90 uncertainty interval"),
            ("5. Newsvendor Rule (tau*)", "tau* = ((30 - 12) + 15) / (30 + 2 + 15) = 0.7021 -> Safe Prep = 148 units (within 195 batch cap)"),
            ("6. Event Cancelled (AT-02)", "If event_flag toggles 1 -> 0, Samosa forecast drops 140.4 -> 118.2 and Safe Prep drops 148 -> 131 (-17)"),
            ("7. Manager Override (FR-05)", "Manager can log custom adjustment (e.g., 155 units for club rush) in artifacts/manager_overrides.csv"),
            ("8. Post-Service Audit", "End-of-day sold + leftover logged back to reconciled_ledger.csv for continuous holdout evaluation"),
        ],
        columns=["Pipeline Step", "Actual ML-05 Execution (ITEM-05: Samosa Plate)"],
    )
    _add_dark_table(s9, 0.65, 1.78, 12.0, 5.05, ex_df, font_pt=11.5)
    _add_footer(s9, 9)

    # ------------------------------------------------------------------
    # SLIDE 10: Conclusion and Future Enhancement
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    _set_bg(s10, bg_path)
    _add_slide_title(s10, "Conclusion and Future Enhancement:")

    _add_numbered_bullets(
        s10,
        [
            "Halves Stock-Outs Safely: Policy C cuts holdout stock-outs from 50.0% to 25.0% while respecting NFR-01 shelf-life limits.",
            "Verified Savings: Saves INR 1,318 over 14 holdout days (~INR 34,268 annualized) with full NFR-02 cost transparency.",
            "All Verification Passed: AT-01, AT-02, AT-03 acceptance tests and 10/10 pytest checks pass cleanly.",
            "Ready for Operations: Deployed with 4-tab Streamlit UI (app.py), validated CLI (cli.py), and 8-section final_report.pdf.",
        ],
        left=0.65,
        top=1.4,
        width=5.8,
        height=5.2,
        font_size=15.5,
        intro="Conclusion:",
    )
    _add_numbered_bullets(
        s10,
        [
            "Live POS Timestamp Integration: Replace daily manual sheets with real-time POS bill timestamps to detect exact sell-out times.",
            "Expanded Spot-Count Audits: Increase counter turn-away audits from 2 days to 5–7 days to tighten P10–P90 tail coverage (66.7% -> 80%).",
            "Intra-Day Batch-2 Re-Forecasting: Update afternoon prep using morning lunch turnout and live weather API feeds.",
            "Multi-Canteen Rollout: Extend cost matrices across hostel messes and campus coffee kiosks.",
        ],
        left=6.8,
        top=1.4,
        width=5.85,
        height=5.2,
        font_size=15.5,
        intro="Future Enhancements:",
    )
    _add_footer(s10, 10)

    # ------------------------------------------------------------------
    # SLIDE 11: Thank You
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    _set_bg(s11, bg_path)
    tb11 = s11.shapes.add_textbox(Inches(1.0), Inches(2.6), Inches(11.3), Inches(2.2))
    tf11 = tb11.text_frame
    tf11.word_wrap = True
    p11 = tf11.paragraphs[0]
    p11.alignment = PP_ALIGN.CENTER
    p11.text = "Thank You"
    p11.font.name = "Segoe UI"
    p11.font.size = Pt(52)
    p11.font.bold = True
    p11.font.color.rgb = WHITE
    p11.space_after = Pt(14)

    p11_sub = tf11.add_paragraph()
    p11_sub.alignment = PP_ALIGN.CENTER
    p11_sub.text = "ML-05: Smart Canteen Food Waste Planner  •  S. Gokula Krishnan  •  CYBERNAUT ENDEAVOUR – TO EXPLORE"
    p11_sub.font.name = "Segoe UI"
    p11_sub.font.size = Pt(15)
    p11_sub.font.color.rgb = TEAL_ACCENT

    out_path = root / "ML05_Smart_Canteen_Presentation.pptx"
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    p = generate_presentation()
    print(f"Saved presentation: {p} (size={p.stat().st_size} bytes)")
