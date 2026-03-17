"""
DocFusion Solution Implementation
Rihal CodeStacker Challenge 2026

Implements the required DocFusionSolution interface for:
- structured field extraction
- anomaly / forgery detection
- PDF and image document processing
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import fitz

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ocr_utils import read_text_from_image
from field_extractor import extract_fields_from_text


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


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


def normalize_date_str(s: Any) -> Optional[str]:
    date = parse_date_ymd(s)
    if not date:
        return None
    y, m, d = date
    return f"{y:04d}-{m:02d}-{d:02d}"


def vendor_hash(vendor: Optional[str], dim: int) -> int:
    if not vendor or dim <= 1:
        return 0
    h = hashlib.md5(vendor.encode("utf-8")).hexdigest()
    return (int(h, 16) % (dim - 1)) + 1


def render_pdf_first_page_to_temp_image(pdf_path: str) -> Optional[str]:
    """
    Convert first page of PDF to a temporary PNG file for CV features.
    """
    try:
        doc = fitz.open(pdf_path)
        if len(doc) == 0:
            return None

        page = doc.load_page(0)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))

        fd, out_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        pix.save(out_path)
        return out_path
    except Exception:
        return None


def resolve_visual_image_path(img_path: Optional[str]) -> Optional[str]:
    """
    Return a raster image path usable by cv2.
    If input is PDF, render first page to temp PNG.
    """
    if not img_path:
        return None

    lower = str(img_path).lower()
    if lower.endswith(".pdf"):
        return render_pdf_first_page_to_temp_image(img_path)

    return img_path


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

    visual_path = resolve_visual_image_path(img_path)
    if not visual_path:
        return [0.0] * 10

    try:
        img = cv2.imread(visual_path, cv2.IMREAD_GRAYSCALE)
        if img is None or img.size == 0:
            return [0.0] * 10

        h, w = img.shape[:2]
        if h < 5 or w < 5:
            return [0.0] * 10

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

        if bot.size == 0 or bot.shape[0] < 5 or bot.shape[1] < 5:
            copy_score = copy_paste_similarity_score(img)
            return [
                clip(ar, 0.05, 5.0),
                clip(edge_density, 0.0, 1.0),
                clip(lap_var, 0.0, 50.0),
                clip(ink, 0.0, 1.0),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                clip(copy_score, 0.0, 1.0),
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
            if bh >= 5 and bw >= 5:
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
    finally:
        if visual_path != img_path and visual_path and os.path.exists(visual_path):
            try:
                os.unlink(visual_path)
            except Exception:
                pass


@dataclass
class SGDLogReg:
    dim: int
    w: List[float]
    b: float

    @staticmethod
    def create(dim: int) -> "SGDLogReg":
        return SGDLogReg(dim=dim, w=[0.0] * dim, b=0.0)

    def predict_proba(self, x: List[Tuple[int, float]]) -> float:
        z = self.b
        for idx, val in x:
            if 0 <= idx < self.dim:
                z += self.w[idx] * val
        if z >= 0:
            ez = math.exp(-z)
            return 1.0 / (1.0 + ez)
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def fit(
        self,
        X: List[List[Tuple[int, float]]],
        y: List[int],
        lr: float = 0.03,
        epochs: int = 35,
        l2: float = 1e-3,
        seed: int = 42,
    ) -> None:
        n = len(y)
        if n == 0:
            return

        rng = random.Random(seed)
        order = list(range(n))

        for _ in range(epochs):
            rng.shuffle(order)
            for i in order:
                p = self.predict_proba(X[i])
                grad = p - y[i]
                for idx, val in X[i]:
                    if 0 <= idx < self.dim:
                        self.w[idx] -= lr * (grad * val + l2 * self.w[idx])
                self.b -= lr * grad


def best_threshold_for_accuracy(probs: List[float], y: List[int]) -> float:
    if not probs or not y:
        return 0.55

    best_t = 0.55
    best_score = -1.0
    eps = 1e-12

    for k in range(35, 86):
        t = k / 100.0
        tp = fp = tn = fn = 0
        for p, yy in zip(probs, y):
            pred = 1 if p >= t else 0
            if pred == 1 and yy == 1:
                tp += 1
            elif pred == 1 and yy == 0:
                fp += 1
            elif pred == 0 and yy == 0:
                tn += 1
            else:
                fn += 1

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(eps, precision + recall)
        acc = (tp + tn) / max(1, tp + tn + fp + fn)

        score = 0.6 * f1 + 0.4 * acc

        if (score > best_score + eps) or (
            abs(score - best_score) <= eps and t > best_t
        ):
            best_score = score
            best_t = t

    return max(best_t, 0.50)


def make_features(
    r: Dict[str, Any],
    base_dir: str,
    global_med: float,
    global_mad: float,
    vendor_stats: Dict[str, Tuple[float, float]],
    dim_vendor: int,
    img_base: int,
) -> Tuple[List[Tuple[int, float]], Optional[str], Optional[str], Optional[float]]:
    fields = r.get("fields", {}) if isinstance(r.get("fields"), dict) else {}

    vendor = fields.get("vendor") if isinstance(fields.get("vendor"), str) else None
    date_str = fields.get("date") if isinstance(fields.get("date"), str) else None
    total_raw = fields.get("total")

    img_rel = r.get("image_path")
    img_path = str(Path(base_dir) / img_rel) if isinstance(img_rel, str) else None

    if (vendor is None or date_str is None or total_raw is None) and img_path:
        text = read_text_from_image(img_path)
        ocr_vendor, ocr_date, ocr_total = extract_fields_from_text(text)

        if vendor is None:
            vendor = ocr_vendor
        if date_str is None:
            date_str = ocr_date
        if total_raw is None:
            total_raw = ocr_total

    total = parse_total(total_raw)
    norm_date = normalize_date_str(date_str)
    date = parse_date_ymd(norm_date)

    feats: List[Tuple[int, float]] = []
    feats.append((1, 1.0 if total is None else 0.0))
    feats.append((2, math.log(total) if (total is not None and total > 0) else 0.0))

    gz = robust_z(total, global_med, global_mad) if total is not None else 0.0
    feats.append((3, clip(gz, -10.0, 10.0)))

    if total is not None and vendor in vendor_stats:
        vm, vma = vendor_stats[vendor]
        vz = robust_z(total, vm, vma)
        feats.append((4, clip(vz, -10.0, 10.0)))
    else:
        feats.append((4, 0.0))

    feats.append((5, 1.0 if not vendor else 0.0))
    feats.append((6, 1.0 if date is None else 0.0))
    feats.append((7, (date[1] / 12.0) if date else 0.0))

    vendor_idx = 1000 + vendor_hash(vendor, dim_vendor)
    feats.append((vendor_idx, 1.0))

    imgf = img_feats_cv2(img_path)
    for j, val in enumerate(imgf):
        feats.append((img_base + j, float(val)))

    return feats, vendor, norm_date, total


def cv_threshold(
    X: List[List[Tuple[int, float]]],
    y: List[int],
    dim: int,
    folds: int = 5,
) -> float:
    n = len(y)
    if n < 6:
        tmp = SGDLogReg.create(dim)
        tmp.fit(X, y)
        probs = [tmp.predict_proba(xx) for xx in X]
        return best_threshold_for_accuracy(probs, y)

    k = min(folds, n)
    idxs = list(range(n))
    splits = [idxs[i::k] for i in range(k)]

    oof_probs = [0.0] * n
    for fold in range(k):
        val_idx = set(splits[fold])
        trX = [X[i] for i in range(n) if i not in val_idx]
        trY = [y[i] for i in range(n) if i not in val_idx]
        vX = [X[i] for i in range(n) if i in val_idx]
        vI = [i for i in range(n) if i in val_idx]

        m = SGDLogReg.create(dim)
        m.fit(trX, trY, lr=0.03, epochs=40, l2=1e-3, seed=42 + fold)
        for i, xx in zip(vI, vX):
            oof_probs[i] = m.predict_proba(xx)

    return best_threshold_for_accuracy(oof_probs, y)


def postprocess_forgery_probability(
    prob: float,
    vendor: Optional[str],
    date_str: Optional[str],
    total: Optional[float],
    img_path: Optional[str],
    global_med: float,
    global_mad: float,
) -> float:
    amount_score = 0.0
    if total is not None:
        gz = abs(robust_z(total, global_med, global_mad))
        amount_score = min(gz / 8.0, 1.0) * 0.35
    else:
        amount_score = 0.20

    missing_score = 0.0
    if not vendor:
        missing_score += 0.10
    if not date_str:
        missing_score += 0.10
    if total is None:
        missing_score += 0.10

    visual_score = 0.0
    if img_path:
        imgf = img_feats_cv2(img_path)
        edge_ratio = imgf[7]
        orb_score = imgf[8]
        bot_lap_var = imgf[5]
        copy_score = imgf[9]

        visual_score += min(edge_ratio / 5.0, 1.0) * 0.20
        visual_score += orb_score * 0.25
        visual_score += min(bot_lap_var / 20.0, 1.0) * 0.10
        visual_score += copy_score * 0.35

    strong_amount = amount_score >= 0.18
    strong_visual = visual_score >= 0.22
    has_missing = missing_score >= 0.10

    signal_count = int(strong_amount) + int(strong_visual) + int(has_missing)

    if signal_count <= 1 and strong_visual and not strong_amount and not has_missing:
        prob -= 0.12

    if visual_score < 0.14 and amount_score < 0.12 and missing_score == 0.0:
        prob -= 0.06

    if signal_count >= 2:
        prob += 0.08

    return clip(prob, 0.0, 1.0)


class DocFusionSolution:
    def train(self, train_dir: str, work_dir: str) -> str:
        records = load_jsonl(str(Path(train_dir) / "train.jsonl"))

        totals_all: List[float] = []
        totals_by_vendor: Dict[str, List[float]] = {}

        for r in records:
            fields = r.get("fields", {}) if isinstance(r.get("fields"), dict) else {}
            vendor = fields.get("vendor")
            total = parse_total(fields.get("total"))
            if total is not None:
                totals_all.append(total)
                if isinstance(vendor, str) and vendor:
                    totals_by_vendor.setdefault(vendor, []).append(total)

        global_med = median(totals_all)
        global_mad = mad(totals_all, global_med)

        vendor_stats: Dict[str, Tuple[float, float]] = {}
        for v, xs in totals_by_vendor.items():
            vm = median(xs)
            vma = mad(xs, vm)
            vendor_stats[v] = (vm, vma)

        DIM = 4096
        DIM_VENDOR = 2048
        IMG_BASE = 200

        X: List[List[Tuple[int, float]]] = []
        y: List[int] = []

        for r in records:
            lbl = r.get("label", {}) if isinstance(r.get("label"), dict) else {}
            yy = lbl.get("is_forged")
            if type(yy) is bool:
                yy = int(yy)
            if type(yy) is not int or yy not in (0, 1):
                continue

            feats, _, _, _ = make_features(
                r=r,
                base_dir=train_dir,
                global_med=global_med,
                global_mad=global_mad,
                vendor_stats=vendor_stats,
                dim_vendor=DIM_VENDOR,
                img_base=IMG_BASE,
            )
            X.append(feats)
            y.append(int(yy))

        model = SGDLogReg.create(DIM)
        if X:
            model.fit(X, y, lr=0.03, epochs=45, l2=1e-3, seed=42)

        thr = cv_threshold(X, y, dim=DIM, folds=5) if X else 0.55
        thr = max(thr, 0.50)

        model_dir = Path(work_dir) / "docfusion_model"
        ensure_dir(str(model_dir))

        artifacts = {
            "dim": DIM,
            "dim_vendor": DIM_VENDOR,
            "img_base": IMG_BASE,
            "w": model.w,
            "b": model.b,
            "threshold": thr,
            "global_med": global_med,
            "global_mad": global_mad,
            "vendor_stats": {k: [v[0], v[1]] for k, v in vendor_stats.items()},
        }
        with open(model_dir / "artifacts.json", "w", encoding="utf-8") as f:
            json.dump(artifacts, f, ensure_ascii=False)

        return str(model_dir)

    def predict(self, model_dir: str, data_dir: str, out_path: str) -> None:
        art = json.loads((Path(model_dir) / "artifacts.json").read_text(encoding="utf-8"))
        DIM = int(art["dim"])
        DIM_VENDOR = int(art["dim_vendor"])
        IMG_BASE = int(art["img_base"])

        model = SGDLogReg(dim=DIM, w=list(art["w"]), b=float(art["b"]))
        thr = float(art.get("threshold", 0.55))
        if thr < 0.45:
            thr = 0.55

        global_med = float(art["global_med"])
        global_mad = float(art["global_mad"])
        vendor_stats = {
            k: (float(v[0]), float(v[1])) for k, v in art["vendor_stats"].items()
        }

        records = load_jsonl(str(Path(data_dir) / "test.jsonl"))
        ensure_dir(str(Path(out_path).parent))

        with open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                rid = r.get("id")
                if rid is None:
                    raise ValueError("Missing required field: id")
                if not isinstance(rid, str):
                    rid = str(rid)
                rid = rid.strip()
                if not rid:
                    raise ValueError("Empty id is not allowed")

                feats, vendor, date_str, total = make_features(
                    r=r,
                    base_dir=data_dir,
                    global_med=global_med,
                    global_mad=global_mad,
                    vendor_stats=vendor_stats,
                    dim_vendor=DIM_VENDOR,
                    img_base=IMG_BASE,
                )

                img_rel = r.get("image_path")
                img_path = str(Path(data_dir) / img_rel) if isinstance(img_rel, str) else None

                p_raw = model.predict_proba(feats)
                p = postprocess_forgery_probability(
                    prob=p_raw,
                    vendor=vendor,
                    date_str=date_str,
                    total=total,
                    img_path=img_path,
                    global_med=global_med,
                    global_mad=global_mad,
                )
                is_forged = 1 if p >= thr else 0

                pred = {
                    "id": rid,
                    "vendor": vendor,
                    "date": date_str,
                    "total": (f"{total:.2f}" if total is not None else None),
                    "is_forged": int(is_forged),
                }
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")