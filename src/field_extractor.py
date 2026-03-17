import re
from typing import Dict, List, Optional, Tuple


DATE_PATTERNS = [
    r"\b(20\d{2}[-/]\d{2}[-/]\d{2})\b",          # YYYY-MM-DD / YYYY/MM/DD
    r"\b(\d{2}[-/]\d{2}[-/](20\d{2}))\b",        # DD-MM-YYYY / DD/MM/YYYY
    r"\b(\d{2}[-/]\d{2}[-/]\d{2})\b",            # DD-MM-YY / DD/MM/YY
]

TOTAL_KEYWORDS = [
    "grand total",
    "amount due",
    "balance due",
    "net total",
    "total due",
    "total",
    "subtotal",
    "amount",
    "cash",
]

BAD_VENDOR_WORDS = [
    "invoice", "receipt", "date", "total", "tax", "vat", "cash",
    "tel", "phone", "fax", "www", "http", "qty", "amount", "price",
    "payment", "change", "subtotal", "balance", "table", "gst",
]


def normalize_text(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def _norm_token(s: str) -> str:
    return "".join(ch.lower() for ch in str(s) if ch.isalnum())


def extract_date(text: str) -> Optional[str]:
    text = normalize_text(text)

    for pat in DATE_PATTERNS:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if not m:
            continue

        val = m.group(1).replace("/", "-")
        parts = val.split("-")

        if len(parts) != 3:
            continue

        # YYYY-MM-DD
        if len(parts[0]) == 4:
            yyyy, mm, dd = parts
            return f"{int(yyyy):04d}-{int(mm):02d}-{int(dd):02d}"

        # DD-MM-YYYY
        if len(parts[2]) == 4:
            dd, mm, yyyy = parts
            return f"{int(yyyy):04d}-{int(mm):02d}-{int(dd):02d}"

        # DD-MM-YY -> assume 20YY
        dd, mm, yy = parts
        yy = int(yy)
        yyyy = 2000 + yy if yy <= 50 else 1900 + yy
        return f"{yyyy:04d}-{int(mm):02d}-{int(dd):02d}"

    return None


def _clean_amount_string(s: str) -> Optional[str]:
    s = s.strip()
    s = re.sub(r"[^\d,.\-]", "", s)

    if not s:
        return None

    # 1,234.56
    if "," in s and "." in s:
        if s.rfind(".") > s.rfind(","):
            s = s.replace(",", "")
        else:
            s = s.replace(".", "").replace(",", ".")

    # 1234,56
    elif "," in s and "." not in s:
        if s.count(",") == 1 and len(s.split(",")[-1]) in (1, 2):
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")

    try:
        val = float(s)
        if val < 0:
            return None
        return f"{val:.2f}"
    except Exception:
        return None


def _extract_amounts_from_line(line: str) -> List[float]:
    nums = re.findall(r"[-+]?\d[\d,\.]*", line)
    out = []
    for n in nums:
        cleaned = _clean_amount_string(n)
        if cleaned is None:
            continue
        val = float(cleaned)
        if 0 <= val < 100000:
            out.append(val)
    return out


def extract_total(text: str) -> Optional[str]:
    lines = [x.strip() for x in normalize_text(text).splitlines() if x.strip()]
    if not lines:
        return None

    candidate_amounts: List[Tuple[float, float]] = []

    # keyword-based scoring
    for i, line in enumerate(lines):
        low = line.lower()
        score = 0.0

        if "grand total" in low:
            score += 4.0
        if "amount due" in low or "balance due" in low:
            score += 3.5
        if "net total" in low or "total due" in low:
            score += 3.0
        if "total" in low:
            score += 2.0
        if "subtotal" in low:
            score += 1.0

        if score > 0:
            for val in _extract_amounts_from_line(line):
                candidate_amounts.append((val, score))

            if i + 1 < len(lines):
                for val in _extract_amounts_from_line(lines[i + 1]):
                    candidate_amounts.append((val, score - 0.4))

    if candidate_amounts:
        # prioritize higher score, then larger amount
        candidate_amounts.sort(key=lambda x: (x[1], x[0]), reverse=True)
        return f"{candidate_amounts[0][0]:.2f}"

    # fallback: search in bottom lines
    bottom_lines = lines[-8:] if len(lines) >= 8 else lines
    bottom_candidates = []
    for line in bottom_lines:
        bottom_candidates.extend(_extract_amounts_from_line(line))

    if bottom_candidates:
        return f"{max(bottom_candidates):.2f}"

    return None


def extract_vendor(text: str) -> Optional[str]:
    lines = [line for line in normalize_text(text).splitlines() if line.strip()]
    top_lines = lines[:10]

    best = None
    best_score = -10**9

    for idx, line in enumerate(top_lines):
        low = line.lower().strip()

        if any(w in low for w in BAD_VENDOR_WORDS):
            continue

        if re.search(r"\b\d{4,}\b", line):
            continue

        alpha_count = sum(ch.isalpha() for ch in line)
        digit_count = sum(ch.isdigit() for ch in line)
        upper_ratio = sum(ch.isupper() for ch in line if ch.isalpha()) / max(alpha_count, 1)
        word_count = len(line.split())

        score = 0
        score += alpha_count * 2
        score -= digit_count * 3
        score += 8 if 2 <= word_count <= 6 else -3
        score += 4 if 4 <= len(line) <= 45 else -4
        score += 3 if upper_ratio > 0.45 else 0
        score += 4 if idx <= 2 else 0
        score -= 6 if "," in line else 0
        score -= 6 if ":" in line else 0
        score -= 5 if line.count("/") >= 2 else 0

        if score > best_score:
            best_score = score
            best = line

    if best:
        best = re.sub(r"\s{2,}", " ", best).strip(" -_:;,")
    return best

def extract_fields_from_text(text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    text = normalize_text(text)
    vendor = extract_vendor(text)
    date = extract_date(text)
    total = extract_total(text)
    return vendor, date, total


def _merge_boxes(matches: List[Dict]) -> Optional[Tuple[int, int, int, int]]:
    if not matches:
        return None

    x1 = min(m["x"] for m in matches)
    y1 = min(m["y"] for m in matches)
    x2 = max(m["x"] + m["w"] for m in matches)
    y2 = max(m["y"] + m["h"] for m in matches)
    return (x1, y1, x2 - x1, y2 - y1)


def _best_sequential_match(words: List[Dict], target_tokens: List[str]) -> List[Dict]:
    """
    Prefer words that appear in order.
    """
    if not target_tokens:
        return []

    normalized_targets = [_norm_token(t) for t in target_tokens if _norm_token(t)]
    if not normalized_targets:
        return []

    matches = []
    start_idx = 0

    for tok in normalized_targets:
        found_idx = None
        for i in range(start_idx, len(words)):
            wtok = words[i].get("norm") or _norm_token(words[i].get("text", ""))
            if tok == wtok or tok in wtok or wtok in tok:
                found_idx = i
                matches.append(words[i])
                start_idx = i + 1
                break

        if found_idx is None:
            # fallback: global search
            for i in range(len(words)):
                wtok = words[i].get("norm") or _norm_token(words[i].get("text", ""))
                if tok == wtok or tok in wtok or wtok in tok:
                    matches.append(words[i])
                    break

    return matches


def find_field_boxes(
    words: List[Dict],
    vendor: Optional[str],
    date: Optional[str],
    total: Optional[str],
) -> Dict[str, Optional[Tuple[int, int, int, int]]]:
    result: Dict[str, Optional[Tuple[int, int, int, int]]] = {
        "vendor": None,
        "date": None,
        "total": None,
    }

    if not words:
        return result

    # sort words top-to-bottom then left-to-right
    words = sorted(words, key=lambda w: (w.get("y", 0), w.get("x", 0)))

    if vendor:
        vendor_tokens = [t for t in vendor.split() if len(t) >= 2]
        vm = _best_sequential_match(words, vendor_tokens)

        if len(vm) < max(1, len(vendor_tokens) // 2):
            # fallback: search by first lines visually
            top_words = sorted(words, key=lambda w: (w.get("y", 0), w.get("x", 0)))[:25]
            vendor_norm_tokens = {_norm_token(t) for t in vendor_tokens}
            vm = [
                w for w in top_words
                if (w.get("norm") or _norm_token(w.get("text", ""))) in vendor_norm_tokens
            ]

        result["vendor"] = _merge_boxes(vm)

    if date:
        date_norm = _norm_token(date)
        dm = []
        for w in words:
            wnorm = w.get("norm") or _norm_token(w.get("text", ""))
            if date_norm == wnorm or date_norm in wnorm or wnorm in date_norm:
                dm.append(w)
        result["date"] = _merge_boxes(dm)

    if total:
        total_variants = {
            total,
            total.replace(".00", ""),
            total.replace(".", ""),
            total.replace(",", ""),
        }

        tm = []
        for w in words:
            wtxt = str(w.get("text", ""))
            wnorm = _norm_token(wtxt)
            raw = wtxt.replace(",", "").replace(" ", "")
            for tv in total_variants:
                tv_norm = _norm_token(tv)
                tv_raw = tv.replace(",", "").replace(" ", "")
                if tv_norm and (tv_norm == wnorm or tv_norm in wnorm or wnorm in tv_norm):
                    tm.append(w)
                    break
                if tv_raw and (tv_raw == raw or tv_raw in raw or raw in tv_raw):
                    tm.append(w)
                    break

        result["total"] = _merge_boxes(tm)

    return result