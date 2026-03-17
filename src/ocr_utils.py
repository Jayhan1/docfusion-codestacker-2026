import cv2
import fitz
import numpy as np
import pytesseract
from typing import Dict, List, Optional


def _load_image_any(path: str) -> Optional[np.ndarray]:
    """
    Load image from regular image file or first page of PDF.
    Returns BGR image for OpenCV.
    """
    path_lower = str(path).lower()

    if path_lower.endswith(".pdf"):
        try:
            doc = fitz.open(path)
            if len(doc) == 0:
                return None
            page = doc.load_page(0)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            if pix.n == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            return img
        except Exception:
            return None

    return cv2.imread(path)


def _resize_for_ocr(img: np.ndarray, min_width: int = 1400) -> np.ndarray:
    """
    Upscale small receipts to improve OCR quality.
    """
    h, w = img.shape[:2]
    if w >= min_width:
        return img

    scale = min_width / float(max(w, 1))
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def _deskew_if_needed(gray: np.ndarray) -> np.ndarray:
    """
    Light deskew based on min area rect angle.
    Keeps behavior conservative to avoid over-rotation.
    """
    try:
        inv = cv2.bitwise_not(gray)
        coords = cv2.findNonZero(inv)
        if coords is None:
            return gray

        rect = cv2.minAreaRect(coords)
        angle = rect[-1]

        if angle < -45:
            angle = 90 + angle

        if abs(angle) < 1.0:
            return gray

        h, w = gray.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            gray,
            M,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated
    except Exception:
        return gray


def _preprocess_variants(img: np.ndarray) -> List[np.ndarray]:
    """
    Produce multiple OCR-friendly variants.
    """
    img = _resize_for_ocr(img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = _deskew_if_needed(gray)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    th_gauss = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    th_mean = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        31,
        9,
    )

    otsu = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    return [gray, th_gauss, th_mean, otsu]


def _score_ocr_text(text: str) -> int:
    """
    Heuristic text quality score.
    Prefer text with more alnum chars and more lines.
    """
    if not text:
        return -10**9

    alnum = sum(ch.isalnum() for ch in text)
    lines = len([x for x in text.splitlines() if x.strip()])
    return alnum + lines * 8


def read_text_from_image(img_path: str) -> str:
    img = _load_image_any(img_path)
    if img is None:
        return ""

    variants = _preprocess_variants(img)
    configs = [
        "--oem 3 --psm 6",
        "--oem 3 --psm 4",
    ]

    best_text = ""
    best_score = -10**9

    for proc in variants:
        for config in configs:
            try:
                txt = pytesseract.image_to_string(proc, config=config).strip()
                score = _score_ocr_text(txt)
                if score > best_score:
                    best_text = txt
                    best_score = score
            except Exception:
                pass

    return best_text


def _normalize_token(s: str) -> str:
    return "".join(ch.lower() for ch in str(s) if ch.isalnum())


def read_ocr_words(img_path: str) -> List[Dict]:
    """
    Return OCR words with coordinates from the best-performing preprocessing variant.
    Coordinates are in the resized OCR image coordinate space.
    """
    img = _load_image_any(img_path)
    if img is None:
        return []

    variants = _preprocess_variants(img)
    configs = [
        "--oem 3 --psm 6",
        "--oem 3 --psm 4",
    ]

    best_words: List[Dict] = []
    best_score = -10**9

    for proc in variants:
        for config in configs:
            try:
                data = pytesseract.image_to_data(
                    proc,
                    config=config,
                    output_type=pytesseract.Output.DICT,
                )

                words: List[Dict] = []
                n = len(data["text"])
                total_conf = 0.0
                kept = 0

                for i in range(n):
                    text = str(data["text"][i]).strip()

                    try:
                        conf = float(data["conf"][i])
                    except Exception:
                        conf = -1.0

                    if not text or conf < 20:
                        continue

                    words.append(
                        {
                            "text": text,
                            "norm": _normalize_token(text),
                            "conf": conf,
                            "x": int(data["left"][i]),
                            "y": int(data["top"][i]),
                            "w": int(data["width"][i]),
                            "h": int(data["height"][i]),
                            "line_num": int(data.get("line_num", [0] * n)[i]),
                            "block_num": int(data.get("block_num", [0] * n)[i]),
                        }
                    )
                    total_conf += conf
                    kept += 1

                avg_conf = total_conf / max(kept, 1)
                score = kept * 10 + avg_conf

                if score > best_score:
                    best_words = words
                    best_score = score

            except Exception:
                pass

    return best_words