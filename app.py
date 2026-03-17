from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import fitz
import numpy as np
import streamlit as st

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ocr_utils import read_text_from_image, read_ocr_words
from field_extractor import extract_fields_from_text, find_field_boxes
from anomaly_explainer import (
    build_anomaly_summary,
    build_short_label,
    build_review_recommendation,
    build_risk_gauge,
)


def median(xs: List[float]) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    n = len(xs)
    m = n // 2
    if n % 2:
        return float(xs[m])
    return 0.5 * (xs[m - 1] + xs[m])


def mad(xs: List[float], med: float) -> float:
    if not xs:
        return 1.0
    dev = [abs(x - med) for x in xs]
    return median(dev) or 1e-6


def robust_z(x: float, med: float, madv: float) -> float:
    return 0.6745 * (x - med) / (madv or 1e-6)


def clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def parse_total(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace(",", "")
        try:
            return float(s)
        except Exception:
            return None
    return None


def parse_date_ymd(s: Any) -> Optional[Tuple[int, int, int]]:
    if not isinstance(s, str):
        return None
    parts = s.strip().split("-")
    if len(parts) != 3:
        return None
    try:
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
        if 1900 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31:
            return (y, m, d)
    except Exception:
        return None
    return None


def vendor_hash(vendor: Optional[str], dim: int) -> int:
    if not vendor:
        return 0
    h = hashlib.md5(vendor.encode("utf-8")).hexdigest()
    return (int(h, 16) % (dim - 1)) + 1


def render_pdf_first_page_to_png(pdf_path: str) -> Optional[str]:
    """
    Convert first page of PDF to PNG for Streamlit preview and CV-based overlays.
    """
    try:
        doc = fitz.open(pdf_path)
        if len(doc) == 0:
            return None

        page = doc.load_page(0)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        out_path = pdf_path + "_page1.png"
        pix.save(out_path)
        return out_path
    except Exception:
        return None


def copy_paste_similarity_score(img) -> float:
    try:
        if img is None or img.size == 0:
            return 0.0

        h, w = img.shape[:2]
        if h < 20 or w < 20:
            return 0.0

        region = img[int(h * 0.5):, :]
        rh, rw = region.shape[:2]
        if rh < 20 or rw < 40:
            return 0.0

        x1 = int(rw * 0.30)
        x2 = int(rw * 0.70)
        patch = region[:, x1:x2]

        ph, pw = patch.shape[:2]
        if ph < 10 or pw < 10:
            return 0.0
        if ph >= rh or pw >= rw:
            return 0.0

        res = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
        matches = int((res > 0.85).sum())

        return float(min(matches / 500.0, 1.0))
    except Exception:
        return 0.0


def img_feats_cv2(img_path: Optional[str]) -> List[float]:
    if not img_path:
        return [0.0] * 10

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return [0.0] * 10

    h, w = img.shape[:2]
    target_w = 520
    if w > target_w:
        scale = target_w / float(w)
        img = cv2.resize(
            img,
            (target_w, max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = img.shape[:2]

    ar = w / max(1.0, float(h))

    edges = cv2.Canny(img, 60, 160)
    edge_density = float(edges.mean()) / 255.0

    lap = cv2.Laplacian(img, cv2.CV_64F)
    lap_var = float(lap.var()) / 1000.0

    thr = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    ink = float(thr.mean()) / 255.0

    y0 = int(h * 0.70)
    bot = img[y0:, :]
    if bot.size == 0:
        return [
            clip(ar, 0.05, 5.0),
            clip(edge_density, 0.0, 1.0),
            clip(lap_var, 0.0, 50.0),
            clip(ink, 0.0, 1.0),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]

    bot_edges = cv2.Canny(bot, 60, 160)
    bot_edge_density = float(bot_edges.mean()) / 255.0
    bot_lap = cv2.Laplacian(bot, cv2.CV_64F)
    bot_lap_var = float(bot_lap.var()) / 1000.0
    bot_thr = cv2.adaptiveThreshold(
        bot, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    bot_ink = float(bot_thr.mean()) / 255.0

    edge_ratio = bot_edge_density / (edge_density + 1e-6)

    orb_score = 0.0
    try:
        bh, bw = bot.shape[:2]
        if bw > 420:
            s = 420 / float(bw)
            bot2 = cv2.resize(
                bot,
                (420, max(1, int(bh * s))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            bot2 = bot

        orb = cv2.ORB_create(nfeatures=350)
        _, des = orb.detectAndCompute(bot2, None)
        if des is not None and len(des) >= 30:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des, des)
            good = [m for m in matches if m.distance != 0 and m.distance < 15]
            orb_score = min(1.0, len(good) / 120.0)
    except Exception:
        orb_score = 0.0

    copy_score = copy_paste_similarity_score(img)
    return [
        clip(ar, 0.05, 5.0),
        clip(edge_density, 0.0, 1.0),
        clip(lap_var, 0.0, 50.0),
        clip(ink, 0.0, 1.0),
        clip(bot_edge_density, 0.0, 1.0),
        clip(bot_lap_var, 0.0, 50.0),
        clip(bot_ink, 0.0, 1.0),
        clip(edge_ratio, 0.0, 5.0),
        clip(orb_score, 0.0, 1.0),
        clip(copy_score, 0.0, 1.0),
    ]


def make_heatmap_overlay(img_path: str) -> Optional[str]:
    img = cv2.imread(img_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (25, 25), 0)
    diff = cv2.absdiff(gray, blur)

    h, w = diff.shape[:2]
    mask = diff.copy()
    y0 = int(h * 0.55)
    mask[:y0, :] = (mask[:y0, :] * 0.4).astype("uint8")

    heat = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.62, heat, 0.38, 0)

    out_path = img_path + "_heatmap.png"
    cv2.imwrite(out_path, overlay)
    return out_path


def detect_suspicious_regions(img_path: str) -> List[Tuple[int, int, int, int, str]]:
    img = cv2.imread(img_path)
    if img is None:
        return []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    blur = cv2.GaussianBlur(gray, (25, 25), 0)
    diff = cv2.absdiff(gray, blur)

    weighted = diff.copy().astype("float32")
    top_y = int(h * 0.10)
    mid_y = int(h * 0.55)

    weighted[:top_y, :] *= 1.2
    weighted[top_y:mid_y, :] *= 0.7
    weighted[mid_y:, :] *= 1.6
    weighted = weighted.astype("uint8")

    _, th = cv2.threshold(weighted, 28, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < 2500:
            continue

        if y < int(h * 0.28):
            label = "Field Manipulation"
        elif y > int(h * 0.58):
            label = "Amount / Copy-Paste"
        else:
            label = "Layout / Visual Edit"

        boxes.append((x, y, bw, bh, label))

    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    return boxes[:5]


def get_suspicious_color(label: str) -> Tuple[int, int, int]:
    color_map = {
        "Field Manipulation": (0, 140, 255),
        "Amount / Copy-Paste": (0, 0, 255),
        "Layout / Visual Edit": (180, 0, 180),
    }
    return color_map.get(label, (0, 0, 255))


def draw_suspicious_boxes(
    img_path: str,
    boxes: List[Tuple[int, int, int, int, str]]
) -> Optional[str]:
    img = cv2.imread(img_path)
    if img is None:
        return None

    for x, y, w, h, label in boxes:
        color = get_suspicious_color(label)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)

        label_w = max(180, min(320, len(label) * 11))
        y1 = max(0, y - 34)
        cv2.rectangle(img, (x, y1), (x + label_w, y), color, -1)

        cv2.putText(
            img,
            label,
            (x + 8, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    out_path = img_path + "_boxed.png"
    cv2.imwrite(out_path, img)
    return out_path


def draw_combined_boxes(
    img_path: str,
    field_boxes: Dict[str, Optional[Tuple[int, int, int, int]]],
    suspicious_boxes: List[Tuple[int, int, int, int, str]],
) -> Optional[str]:
    img = cv2.imread(img_path)
    if img is None:
        return None

    field_colors = {
        "vendor": (255, 120, 0),
        "date": (180, 0, 180),
        "total": (0, 180, 0),
    }

    for field_name, box in field_boxes.items():
        if not box:
            continue

        x, y, w, h = box
        color = field_colors.get(field_name, (120, 120, 120))

        cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)
        cv2.rectangle(img, (x, max(0, y - 30)), (x + 120, y), color, -1)
        cv2.putText(
            img,
            field_name.upper(),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    for x, y, w, h, label in suspicious_boxes:
        color = get_suspicious_color(label)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)

        label_w = max(180, min(320, len(label) * 11))
        y1 = max(0, y - 34)
        cv2.rectangle(img, (x, y1), (x + label_w, y), color, -1)

        cv2.putText(
            img,
            label,
            (x + 8, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    out_path = img_path + "_combined.png"
    cv2.imwrite(out_path, img)
    return out_path


def crop_suspicious_regions(
    img_path: str,
    boxes: List[Tuple[int, int, int, int, str]],
    pad: int = 24
) -> List[Tuple[np.ndarray, str]]:
    img = cv2.imread(img_path)
    if img is None:
        return []

    h, w = img.shape[:2]
    crops = []

    for i, (x, y, bw, bh, label) in enumerate(boxes, start=1):
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + bw + pad)
        y2 = min(h, y + bh + pad)

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crops.append((crop, f"{i}. {label}"))

    return crops


def render_region_legend() -> None:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("🔵 **Vendor**")
    with c2:
        st.markdown("🟣 **Date**")
    with c3:
        st.markdown("🟢 **Total**")
    with c4:
        st.markdown("🔴 **Suspicious**")


def detect_fraud_patterns(
    components: Dict[str, float],
    vendor: Optional[str],
    date_str: Optional[str],
    total_raw: Optional[str],
    suspicious_boxes: List[Tuple[int, int, int, int, str]],
) -> List[Tuple[str, str]]:
    patterns: List[Tuple[str, str]] = []

    if components.get("Amount anomaly", 0.0) > 0.15:
        patterns.append(("Amount Manipulation", "The extracted total appears statistically unusual."))

    if components.get("Visual anomaly", 0.0) > 0.12:
        patterns.append(("Copy-Paste / Visual Edit", "Visual inconsistency was detected in the document image."))

    if not vendor or not date_str:
        patterns.append(("Field Extraction Issue", "Some key metadata fields are missing or unclear."))

    for _, _, _, _, label in suspicious_boxes:
        if label == "Field Manipulation":
            patterns.append(("Field Manipulation", "A suspicious patch appears near vendor/date fields."))
            break

    for _, _, _, _, label in suspicious_boxes:
        if label == "Amount / Copy-Paste":
            patterns.append(("Amount / Copy-Paste", "A suspicious region appears near the total area."))
            break

    if not patterns:
        patterns.append(("No Strong Fraud Pattern", "The document appears structurally consistent."))

    seen = set()
    deduped = []
    for item in patterns:
        if item[0] not in seen:
            deduped.append(item)
            seen.add(item[0])

    return deduped


class SimpleHeuristicFraudScorer:
    def __init__(self) -> None:
        self.global_med = 250.0
        self.global_mad = 100.0
        self.threshold = 0.53

    def score(
        self,
        vendor: Optional[str],
        date_str: Optional[str],
        total_raw: Optional[str],
        img_path: str,
    ) -> Tuple[float, int, Dict[str, float]]:
        total = parse_total(total_raw)
        imgf = img_feats_cv2(img_path)

        score = 0.0
        components: Dict[str, float] = {}

        if total is not None:
            gz = abs(robust_z(total, self.global_med, self.global_mad))
            amount_score = min(gz / 8.0, 1.0) * 0.35
        else:
            amount_score = 0.20
        score += amount_score
        components["Amount anomaly"] = amount_score

        missing_score = 0.0
        if not vendor:
            missing_score += 0.10
        if not date_str:
            missing_score += 0.10
        if total_raw is None:
            missing_score += 0.10
        score += missing_score
        components["Missing fields"] = missing_score

        edge_ratio = imgf[7]
        orb_score = imgf[8]
        bot_lap_var = imgf[5]
        copy_score = imgf[9]

        visual_score = 0.0
        visual_score += min(edge_ratio / 5.0, 1.0) * 0.20
        visual_score += orb_score * 0.25
        visual_score += min(bot_lap_var / 20.0, 1.0) * 0.10
        visual_score += copy_score * 0.35
        components["Copy-paste anomaly"] = copy_score * 0.35

        strong_amount = amount_score >= 0.18
        strong_visual = visual_score >= 0.22
        has_missing = missing_score >= 0.10

        signal_count = int(strong_amount) + int(strong_visual) + int(has_missing)

        annotation_tolerance = 0.0

        if strong_visual and not strong_amount and not has_missing:
            annotation_tolerance = 0.12

        if visual_score < 0.14 and amount_score < 0.12 and missing_score == 0.0:
            annotation_tolerance = max(annotation_tolerance, 0.06)

        visual_score = max(0.0, visual_score - annotation_tolerance)

        score += visual_score
        components["Visual anomaly"] = visual_score
        components["Annotation tolerance"] = annotation_tolerance

        if signal_count >= 2:
            score += 0.08
            components["Signal agreement bonus"] = 0.08
        else:
            components["Signal agreement bonus"] = 0.0

        score = clip(score, 0.0, 1.0)
        is_forged = 1 if score >= self.threshold else 0
        return score, is_forged, components


def risk_label(score: float) -> str:
    if score >= 0.75:
        return "High"
    if score >= 0.45:
        return "Medium"
    return "Low"


def normalize_total_str(total: Optional[str]) -> str:
    val = parse_total(total)
    if val is None:
        return "Not found"
    return f"{val:.2f}"


def safe_read_text(img_path: str) -> str:
    try:
        return read_text_from_image(img_path)
    except Exception as exc:
        return f"OCR unavailable: {exc}"


def build_decision_banner_html(review_action: str) -> str:
    if "High-priority audit case" in review_action:
        css_class = "df-decision-audit"
    elif "Needs manual review" in review_action:
        css_class = "df-decision-manual"
    elif "Low-priority review suggested" in review_action:
        css_class = "df-decision-review"
    else:
        css_class = "df-decision-safe"

    return f'<div class="df-decision-banner {css_class}">{review_action}</div>'


# -----------------------------
# UI
# -----------------------------
st.set_page_config(
    page_title="DocFusion Dashboard",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #f6f8fc;
        --card: #ffffff;
        --border: #e6eaf2;
        --text: #1f2937;
        --muted: #6b7280;
        --brand: #2563eb;
        --brand-soft: #eff6ff;
        --success-soft: #ecfdf3;
        --warning-soft: #fff7ed;
        --danger-soft: #fef2f2;
        --shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
        --radius: 18px;
    }

    .stApp {
        background: linear-gradient(180deg, #f8fbff 0%, #f5f7fb 100%);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    section[data-testid="stSidebar"] * {
        color: #e5e7eb !important;
    }

    .df-hero {
        background: linear-gradient(135deg, #ffffff 0%, #f7fbff 60%, #eef4ff 100%);
        border: 1px solid var(--border);
        border-radius: 26px;
        padding: 2rem 2rem 1.6rem 2rem;
        box-shadow: var(--shadow);
        margin-bottom: 1.2rem;
    }

    .df-hero-title {
        font-size: 3rem;
        font-weight: 800;
        line-height: 1.05;
        color: #111827;
        margin-bottom: 0.45rem;
        letter-spacing: -0.03em;
    }

    .df-hero-sub {
        color: #4b5563;
        font-size: 1.06rem;
        max-width: 820px;
        line-height: 1.7;
        margin-bottom: 1rem;
    }

    .df-mini {
        background: rgba(255,255,255,0.72);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1rem;
    }

    .df-mini h4 {
        margin: 0 0 0.35rem 0;
        color: #111827;
        font-size: 0.98rem;
        font-weight: 700;
    }

    .df-mini p {
        margin: 0;
        color: #6b7280;
        font-size: 0.92rem;
        line-height: 1.55;
    }

    .df-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 1.1rem 1.15rem;
        box-shadow: var(--shadow);
        margin-bottom: 1rem;
    }

    .df-section-title {
        font-size: 1.55rem;
        font-weight: 800;
        color: #111827;
        margin-bottom: 0.8rem;
        letter-spacing: -0.02em;
    }

    .df-banner {
        background: linear-gradient(135deg, #eef5ff 0%, #eaf3ff 100%);
        border: 1px solid #d9e6ff;
        border-radius: 22px;
        padding: 1rem 1.2rem;
        box-shadow: var(--shadow);
        margin-bottom: 1rem;
    }

    .df-banner h3 {
        margin: 0 0 0.5rem 0;
        color: #0f3d91;
        font-size: 1.15rem;
        font-weight: 800;
    }

    .df-banner ul {
        margin: 0.3rem 0 0 1.2rem;
        padding: 0;
        color: #174ea6;
        line-height: 1.85;
        font-size: 0.98rem;
        font-weight: 600;
    }

    .df-status-good {
        background: var(--success-soft);
        border: 1px solid #b7ebc8;
        border-radius: 16px;
        padding: 0.85rem 1rem;
        color: #166534;
        font-weight: 700;
        margin-top: 0.8rem;
    }

    .df-status-warn {
        background: var(--warning-soft);
        border: 1px solid #fed7aa;
        border-radius: 16px;
        padding: 0.85rem 1rem;
        color: #9a3412;
        font-weight: 700;
        margin-top: 0.8rem;
    }

    .df-pattern {
        background: #fafcff;
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.85rem 0.95rem;
        margin-bottom: 0.65rem;
    }

    .df-pattern-title {
        font-weight: 800;
        color: #111827;
        margin-bottom: 0.2rem;
    }

    .df-pattern-desc {
        color: #6b7280;
        font-size: 0.92rem;
        line-height: 1.55;
    }

    .df-footer-note {
        color: #6b7280;
        font-size: 0.9rem;
        line-height: 1.7;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 14px;
        padding: 0.5rem 0.85rem;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: #fafcff;
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 0.8rem 1rem;
    }

    div[data-testid="stMetric"] label {
        color: #6b7280 !important;
        font-weight: 700 !important;
    }

    .df-locations {
        margin-top: 0.65rem;
        padding-left: 1rem;
        color: #4b5563;
        line-height: 1.8;
    }

    .df-subtle-box {
        background: #fafcff;
        border: 1px dashed #d7dfef;
        border-radius: 16px;
        padding: 0.9rem 1rem;
    }

    .df-decision-banner {
        border-radius: 16px;
        padding: 1rem 1.1rem;
        font-weight: 800;
        margin: 0.4rem 0 0.9rem 0;
        border: 1px solid transparent;
        box-shadow: var(--shadow);
    }

    .df-decision-safe {
        background: #ecfdf3;
        color: #166534;
        border-color: #b7ebc8;
    }

    .df-decision-review {
        background: #fefce8;
        color: #854d0e;
        border-color: #fde68a;
    }

    .df-decision-manual {
        background: #fff7ed;
        color: #9a3412;
        border-color: #fed7aa;
    }

    .df-decision-audit {
        background: #fef2f2;
        color: #991b1b;
        border-color: #fecaca;
    }

    @media (max-width: 960px) {
        .df-hero-title {
            font-size: 2.15rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 📄 DocFusion")
    st.markdown(
        "<div style='font-size:0.95rem; color:#cbd5e1; margin-top:-0.35rem;'>Intelligent document extraction and anomaly review</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Pipeline")
    st.write("• OCR fallback")
    st.write("• Field extraction")
    st.write("• Visual anomaly cues")
    st.write("• Human-readable explanation")
    st.markdown("---")
    st.markdown("### Demo Flow")
    st.write("1. Upload a clean receipt")
    st.write("2. Upload a tampered receipt")
    st.write("3. Compare score, boxes, and heatmap")
    st.markdown("---")
    st.caption("Built for CodeStacker 2026 — DocFusion")

st.markdown('<div class="df-hero">', unsafe_allow_html=True)
st.markdown('<div class="df-hero-title">📄 DocFusion Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="df-hero-sub">
        AI-assisted scanned document understanding, structured field extraction,
        anomaly detection, and human-review support for receipts and invoices.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div style="display:flex; flex-wrap:wrap; gap:0.55rem; margin-top:0.85rem; margin-bottom:1rem;">
        <span style="background:#ffffff; border:1px solid #dbe7ff; color:#1d4ed8; padding:0.48rem 0.78rem; border-radius:999px; font-size:0.9rem; font-weight:600;">Vendor Extraction</span>
        <span style="background:#ffffff; border:1px solid #dbe7ff; color:#1d4ed8; padding:0.48rem 0.78rem; border-radius:999px; font-size:0.9rem; font-weight:600;">Date Parsing</span>
        <span style="background:#ffffff; border:1px solid #dbe7ff; color:#1d4ed8; padding:0.48rem 0.78rem; border-radius:999px; font-size:0.9rem; font-weight:600;">Total Detection</span>
        <span style="background:#ffffff; border:1px solid #dbe7ff; color:#1d4ed8; padding:0.48rem 0.78rem; border-radius:999px; font-size:0.9rem; font-weight:600;">Forgery Heatmaps</span>
        <span style="background:#ffffff; border:1px solid #dbe7ff; color:#1d4ed8; padding:0.48rem 0.78rem; border-radius:999px; font-size:0.9rem; font-weight:600;">Visual Region Annotation</span>
        <span style="background:#ffffff; border:1px solid #dbe7ff; color:#1d4ed8; padding:0.48rem 0.78rem; border-radius:999px; font-size:0.9rem; font-weight:600;">Human-readable Summary</span>
    </div>
    """,
    unsafe_allow_html=True,
)

g1, g2, g3 = st.columns(3)
with g1:
    st.markdown(
        """
        <div class="df-mini">
            <h4>Structured Extraction</h4>
            <p>Extracts key fields from scanned receipts even under OCR noise and layout variation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with g2:
    st.markdown(
        """
        <div class="df-mini">
            <h4>Anomaly Review</h4>
            <p>Combines amount deviation, missing fields, and visual cues to estimate forgery risk.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with g3:
    st.markdown(
        """
        <div class="df-mini">
            <h4>Human Assistance</h4>
            <p>Highlights suspicious regions and explains results in language suitable for auditors.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="df-banner">
        <h3>What this demo does</h3>
        <ul>
            <li>Extracts key fields: <b>Vendor</b>, <b>Date</b>, <b>Total</b></li>
            <li>Runs OCR fallback if structured fields are unavailable</li>
            <li>Estimates document anomaly / forgery risk</li>
            <li>Highlights suspicious regions and visualizes them with annotations and a heatmap</li>
            <li>Generates a human-readable anomaly summary</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Upload document image",
    type=["png", "jpg", "jpeg", "webp", "pdf"],
    help="Supported formats: PNG, JPG, JPEG, WEBP, PDF",
)

st.caption("Recommended for demo: try one clean receipt and one tampered receipt, then compare the score, annotations, and heatmap.")

if uploaded is None:
    st.info("Upload an image to start analysis.")
    st.stop()

with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
    tmp.write(uploaded.read())
    tmp_path = tmp.name

preview_path = tmp_path
is_pdf_upload = str(tmp_path).lower().endswith(".pdf")

if is_pdf_upload:
    pdf_preview = render_pdf_first_page_to_png(tmp_path)
    if pdf_preview is not None:
        preview_path = pdf_preview

with st.spinner("Running OCR and document analysis..."):
    text = safe_read_text(tmp_path)

    if text.startswith("OCR unavailable:"):
        vendor, date_str, total_str = None, None, None
        ocr_words = []
        field_boxes = {"vendor": None, "date": None, "total": None}
    else:
        vendor, date_str, total_str = extract_fields_from_text(text)
        try:
            ocr_words = read_ocr_words(tmp_path)
        except Exception:
            ocr_words = []
        try:
            field_boxes = find_field_boxes(ocr_words, vendor, date_str, total_str)
        except Exception:
            field_boxes = {"vendor": None, "date": None, "total": None}

    visual_input_path = preview_path if preview_path and os.path.exists(preview_path) else tmp_path

    scorer = SimpleHeuristicFraudScorer()
    fraud_score, is_forged, components = scorer.score(
        vendor=vendor,
        date_str=date_str,
        total_raw=total_str,
        img_path=visual_input_path,
    )

    suspicious_boxes = detect_suspicious_regions(visual_input_path)
    fraud_patterns = detect_fraud_patterns(
        components=components,
        vendor=vendor,
        date_str=date_str,
        total_raw=total_str,
        suspicious_boxes=suspicious_boxes,
    )

    boxed_path = draw_suspicious_boxes(visual_input_path, suspicious_boxes)
    combined_path = draw_combined_boxes(visual_input_path, field_boxes, suspicious_boxes)
    heatmap_path = make_heatmap_overlay(visual_input_path)

    human_summary = build_anomaly_summary(
        vendor=vendor,
        date_str=date_str,
        total_str=total_str,
        fraud_score=fraud_score,
        is_forged=is_forged,
        components=components,
        suspicious_boxes=suspicious_boxes,
    )

    short_label = build_short_label(
        fraud_score=fraud_score,
        is_forged=is_forged,
    )
    review_action = build_review_recommendation(
        fraud_score=fraud_score,
        is_forged=is_forged,
    )
    risk_gauge = build_risk_gauge(fraud_score)

left, right = st.columns([1.25, 1], gap="large")

with left:
    st.markdown('<div class="df-card">', unsafe_allow_html=True)
    st.markdown('<div class="df-section-title">Document Preview</div>', unsafe_allow_html=True)

    tabs = st.tabs(["Original", "Fields + Suspicious", "Heatmap", "Suspicious Crops"])

    with tabs[0]:
        if preview_path and os.path.exists(preview_path):
            st.image(preview_path, caption=uploaded.name, use_container_width=True)
        else:
            st.info("Preview unavailable for this file.")

    with tabs[1]:
        render_region_legend()

        if combined_path:
            st.image(combined_path, caption="Field-level + Suspicious Overlay", use_container_width=True)
        elif boxed_path:
            st.image(boxed_path, caption="Suspicious Regions", use_container_width=True)
        else:
            st.info("Annotated overlay unavailable.")

    with tabs[2]:
        if heatmap_path:
            st.image(heatmap_path, caption="Forgery Heatmap", use_container_width=True)
        else:
            st.info("Heatmap unavailable.")

    with tabs[3]:
        crops = crop_suspicious_regions(visual_input_path, suspicious_boxes)

        if crops:
            crop_cols = st.columns(2)
            for idx, (crop_img, crop_label) in enumerate(crops):
                with crop_cols[idx % 2]:
                    st.image(crop_img, caption=crop_label, use_container_width=True)
        else:
            st.info("No suspicious cropped regions available.")

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    status = "Suspicious / Forged" if is_forged == 1 else "Likely Genuine"
    risk = risk_label(fraud_score)

    st.markdown('<div class="df-card">', unsafe_allow_html=True)
    st.markdown('<div class="df-section-title">Extracted Fields</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Vendor", vendor or "Not found")
    c2.metric("Date", date_str or "Not found")
    c3.metric("Total", normalize_total_str(total_str))

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="df-card">', unsafe_allow_html=True)
    st.markdown('<div class="df-section-title">Fraud Analysis</div>', unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Status", status)
    m2.metric("Risk Level", risk)
    m3.metric("Fraud Score", f"{fraud_score:.2f}")

    st.progress(float(fraud_score))

    st.markdown(
        f"""
        <div class="df-subtle-box" style="margin-top:0.9rem;">
            <div style="font-weight:800; color:#111827; margin-bottom:0.3rem;">
                Suspicious Region Summary
            </div>
            <div style="color:#6b7280; line-height:1.7;">
                Detected <b>{len(suspicious_boxes)}</b> suspicious visual region(s) based on heuristic analysis.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_forged == 1 and fraud_score >= 0.80:
        st.markdown(
            '<div class="df-status-warn">🚨 High fraud risk detected. Immediate manual review is recommended.</div>',
            unsafe_allow_html=True,
        )
    elif is_forged == 1 and fraud_score >= 0.60:
        st.markdown(
            '<div class="df-status-warn">⚠️ Suspicious document detected. Manual review is recommended.</div>',
            unsafe_allow_html=True,
        )
    elif fraud_score >= 0.35:
        st.markdown(
            '<div class="df-status-warn">🟡 Mild anomaly signals detected. The document is mostly genuine but should be reviewed.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="df-status-good">🟢 No strong anomaly signal detected.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="df-card">', unsafe_allow_html=True)
    st.markdown('<div class="df-section-title">Intelligent Assistance</div>', unsafe_allow_html=True)

    st.markdown(build_decision_banner_html(review_action), unsafe_allow_html=True)
    st.write(f"**Risk Gauge:** {risk_gauge}")
    st.write(f"**Summary:** {short_label}")
    st.write(f"**Recommended Action:** {review_action}")
    st.caption(human_summary)

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="df-card">', unsafe_allow_html=True)
    st.markdown('<div class="df-section-title">Signal Breakdown</div>', unsafe_allow_html=True)

    for name, value in components.items():
        st.write(f"**{name}:** {value:.2f}")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="df-card">', unsafe_allow_html=True)
    st.markdown('<div class="df-section-title">Detected Fraud Patterns</div>', unsafe_allow_html=True)

    for title, desc in fraud_patterns:
        st.markdown(
            f"""
            <div class="df-pattern">
                <div class="df-pattern-title">{title}</div>
                <div class="df-pattern-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if suspicious_boxes:
        st.caption("These regions are heuristic visual indicators and are intended to support manual review.")
        st.markdown(
            '<div class="df-section-title" style="font-size:1.1rem; margin-top:0.6rem;">Suspicious Locations</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="df-locations">', unsafe_allow_html=True)
        for i, (x, y, w, h, label) in enumerate(suspicious_boxes, start=1):
            st.write(f"{i}. **{label}** — x={x}, y={y}, w={w}, h={h}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

bottom_left, bottom_right = st.columns([1, 1], gap="large")

with bottom_left:
    st.markdown('<div class="df-card">', unsafe_allow_html=True)
    st.markdown('<div class="df-section-title">OCR Text</div>', unsafe_allow_html=True)
    st.text(text if text.strip() else "No OCR text extracted.")
    st.markdown("</div>", unsafe_allow_html=True)

with bottom_right:
    st.markdown('<div class="df-card">', unsafe_allow_html=True)
    st.markdown('<div class="df-section-title">Notes</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div class="df-footer-note">
• This UI is intended for <b>interactive demo and review</b><br>
• The official competition interface is still <b>solution.py</b><br>
• OCR quality may vary depending on scan clarity and image quality<br>
• The heatmap and colored boxes are <b>visual aids</b>, not ground-truth explanations
</div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

try:
    cleanup_paths = {
        tmp_path,
        tmp_path + "_page1.png",
        tmp_path + "_heatmap.png",
        tmp_path + "_boxed.png",
        tmp_path + "_combined.png",
    }

    if preview_path != tmp_path:
        cleanup_paths.update({
            preview_path,
            preview_path + "_heatmap.png",
            preview_path + "_boxed.png",
            preview_path + "_combined.png",
        })

    for p in cleanup_paths:
        if os.path.exists(p):
            os.unlink(p)
except Exception:
    pass