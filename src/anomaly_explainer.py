from __future__ import annotations

from typing import Dict, List, Optional, Tuple


def build_anomaly_summary(
    vendor: Optional[str],
    date_str: Optional[str],
    total_str: Optional[str],
    fraud_score: float,
    is_forged: int,
    components: Dict[str, float],
    suspicious_boxes: List[Tuple[int, int, int, int, str]],
) -> str:
    reasons: List[str] = []

    amount_score = float(components.get("Amount anomaly", 0.0))
    missing_score = float(components.get("Missing fields", 0.0))
    visual_score = float(components.get("Visual anomaly", 0.0))
    annotation_tolerance = float(components.get("Annotation tolerance", 0.0))

    if amount_score > 0.15:
        reasons.append("the total amount appears statistically unusual")

    if visual_score > 0.12:
        reasons.append("a visual inconsistency was detected in the document image")

    if missing_score > 0.0:
        reasons.append("some key fields are missing or unclear")

    region_labels = [label for _, _, _, _, label in suspicious_boxes]

    if "Amount / Copy-Paste" in region_labels:
        reasons.append("a suspicious region appears near the amount or total section")

    if "Field Manipulation" in region_labels:
        reasons.append("a suspicious patch appears near the vendor or date area")

    if "Layout / Visual Edit" in region_labels:
        reasons.append("there are signs of local layout irregularity")

    # remove duplicates while keeping order
    seen = set()
    unique_reasons = []
    for r in reasons:
        if r not in seen:
            unique_reasons.append(r)
            seen.add(r)

    if is_forged == 1:
        if unique_reasons:
            reason_text = "; ".join(unique_reasons)
            return (
                f"This document is likely suspicious because {reason_text}. "
                f"The current fraud score is {fraud_score:.2f}."
            )
        return (
            f"This document is flagged as suspicious with a fraud score of {fraud_score:.2f}, "
            f"although the anomaly pattern is only weakly localized."
        )

    if annotation_tolerance > 0.0 and amount_score < 0.15 and missing_score == 0.0:
        return (
            f"This document appears mostly consistent. "
            f"A light visual signal was detected, but it is more likely to reflect a benign annotation "
            f"or non-fraudulent mark rather than a true forgery. "
            f"The fraud score is {fraud_score:.2f}."
        )

    if unique_reasons and fraud_score >= 0.35:
        reason_text = "; ".join(unique_reasons)
        return (
            f"This document is currently classified as likely genuine, but a few mild signals were detected: "
            f"{reason_text}. The fraud score is {fraud_score:.2f}."
        )

    return (
        f"This document appears structurally consistent. "
        f"The extracted fields are vendor={vendor or 'unknown'}, "
        f"date={date_str or 'unknown'}, total={total_str or 'unknown'}, "
        f"and the fraud score is {fraud_score:.2f}."
    )


def build_short_label(
    fraud_score: float,
    is_forged: int,
) -> str:
    if is_forged == 1 and fraud_score >= 0.80:
        return "🚨 High fraud risk detected"
    if is_forged == 1 and fraud_score >= 0.60:
        return "⚠️ Suspicious document detected"
    if fraud_score >= 0.35:
        return "🟡 Mostly genuine with mild anomaly signals"
    return "🟢 Likely genuine document"


def build_review_recommendation(
    fraud_score: float,
    is_forged: int,
) -> str:
    if is_forged == 1 and fraud_score >= 0.80:
        return "🚨 High-priority audit case"
    if is_forged == 1 and fraud_score >= 0.60:
        return "🟠 Needs manual review"
    if fraud_score >= 0.35:
        return "🟡 Low-priority review suggested"
    return "🟢 Auto-approve candidate"


def build_risk_gauge(fraud_score: float) -> str:
    if fraud_score >= 0.80:
        return "🔴 CRITICAL"
    if fraud_score >= 0.60:
        return "🟠 HIGH"
    if fraud_score >= 0.35:
        return "🟡 WATCH"
    return "🟢 SAFE"