#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, math, subprocess
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import pytesseract

# Optional transformer fallback
USE_TROCR = False
try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    import torch
    USE_TROCR = True
except Exception:
    USE_TROCR = False

# ---- Map your images -> games ----
MAPPING = {
    "Game1": ["Game1.jpeg"],
    "Game2": ["Game2.jpeg"],
    "Game3": [
        "Game3a.jpeg",
        "Game3b.jpeg"
    ],
    "Game4": ["Game4.jpeg"],
    "Game5": ["Game5.jpeg"],
    "Game6": ["Game6.jpeg"],
}

# ---------------- OpenCV helpers (via opencv-python-headless) ----------------
import cv2

def to_cv(im: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

def to_pil(mat: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(mat, cv2.COLOR_BGR2RGB))

def deskew_cv(gray: np.ndarray, max_angle=10.0) -> np.ndarray:
    # binary for angle detection
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    bw = cv2.bitwise_not(bw)
    coords = np.column_stack(np.where(bw > 0))
    if coords.size == 0:
        return gray
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45: angle = -(90 + angle)
    else: angle = -angle
    if abs(angle) > max_angle:
        return gray
    (h, w) = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def remove_grid_lines(gray: np.ndarray) -> np.ndarray:
    # Adaptive threshold to binary
    bin_img = cv2.adaptiveThreshold(gray,255,
                                    cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 31, 15)
    inv = 255 - bin_img

    # Extract horizontal lines
    horiz_size = max(20, gray.shape[1]//40)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_size, 1))
    horiz = cv2.erode(inv, horiz_kernel, iterations=1)
    horiz = cv2.dilate(horiz, horiz_kernel, iterations=1)

    # Extract vertical lines
    vert_size = max(20, gray.shape[0]//40)
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_size))
    vert = cv2.erode(inv, vert_kernel, iterations=1)
    vert = cv2.dilate(vert, vert_kernel, iterations=1)

    # Combine lines
    grid = cv2.bitwise_or(horiz, vert)

    # Remove lines from the inverted image
    no_grid_inv = cv2.subtract(inv, grid)
    # Invert back
    no_grid = 255 - no_grid_inv

    # Light denoise
    clean = cv2.medianBlur(no_grid, 3)
    return clean

def upscale_for_handwriting(gray: np.ndarray, target_min=1800) -> np.ndarray:
    h, w = gray.shape[:2]
    if max(h, w) >= target_min:
        return gray
    scale = target_min / max(h, w)
    new_w, new_h = int(w*scale), int(h*scale)
    return cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

def preprocess_strong(path: Path) -> Image.Image:
    # Load grayscale
    im = Image.open(path).convert("L")
    # Slight contrast boost in PIL
    im = ImageOps.autocontrast(im)
    im = ImageEnhance.Contrast(im).enhance(1.6)
    mat = np.array(im)

    # Deskew
    mat = deskew_cv(mat)

    # Upscale for handwriting
    mat = upscale_for_handwriting(mat, target_min=2200)

    # Remove grid lines
    mat = remove_grid_lines(mat)

    # Final sharpen
    mat = cv2.GaussianBlur(mat, (0,0), 0.7)
    mat = cv2.addWeighted(mat, 1.5, mat, -0.5, 0)

    return to_pil(cv2.cvtColor(mat, cv2.COLOR_GRAY2BGR))

# ---------------- OCR runners ----------------

TESS_FAST = r'--oem 1 --psm 6 -l eng'
TESS_SPARSE = r'--oem 1 --psm 11 -l eng'
TESS_STRICT = r'--oem 1 --psm 6 -l eng -c preserve_interword_spaces=1'

def tesseract_lines_with_conf(im: Image.Image, config: str, timeout=45) -> List[Tuple[str, float]]:
    """
    Return list of (line_text, mean_conf) using tesseract image_to_data.
    """
    try:
        data = pytesseract.image_to_data(im, config=config, output_type=pytesseract.Output.DATAFRAME, timeout=timeout)
    except RuntimeError:
        return []
    lines = []
    if data is None or len(data)==0:
        return lines
    # group by line number
    for (block, par, line), df in data.groupby(["block_num","par_num","line_num"]):
        words = df[df.text.notna()]
        if len(words)==0:
            continue
        text = " ".join(str(t) for t in words.text if isinstance(t, str)).strip()
        confs = words.conf.replace(-1, np.nan).dropna().values
        mean_conf = float(np.mean(confs)) if len(confs) else 0.0
        if text:
            lines.append((text, mean_conf))
    return lines

# Optional TrOCR fallback for low-confidence lines
_trocr = None
def trocr_text(im: Image.Image) -> str:
    global _trocr
    if not USE_TROCR:
        return ""
    if _trocr is None:
        print("Loading TrOCR base (handwritten)…")
        _trocr = {
            "processor": TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten"),
            "model": VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten"),
            "device": "cpu",
        }
    proc = _trocr["processor"]; model = _trocr["model"]
    pixel_values = proc(images=im, return_tensors="pt").pixel_values
    with torch.no_grad():
        generated_ids = model.generate(pixel_values.to(_trocr["device"]), max_length=128)
    return proc.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

def ocr_page_full(path: Path,
                  use_strong_pre=True,
                  conf_threshold=70.0,
                  allow_trocr_fallback=True) -> List[str]:
    im = preprocess_strong(path) if use_strong_pre else Image.open(path).convert("L")
    # Pass 1: fast structured
    lines = tesseract_lines_with_conf(im, TESS_FAST, timeout=60)
    # For any low-confidence lines, retry with STRICT; then with SPARSE; optional TrOCR
    out = []
    for text, conf in lines:
        if conf >= conf_threshold:
            out.append(text); continue
        # second pass stricter
        l2 = tesseract_lines_with_conf(im, TESS_STRICT, timeout=45)
        cand = text; best = conf
        if l2:
            # naive pick: choose highest-conf by simple heuristic (avg conf across page)
            # here we just pick the same-order line if lengths similar; otherwise keep orig
            # Simpler: if STRICT page avg > first conf, keep original unless empty
            cand2 = max(l2, key=lambda x: x[1])[0]
            if len(cand2) >= max(3, len(text)-2):
                cand, best = cand2, 75.0
        if best < conf_threshold:
            # try sparse
            l3 = tesseract_lines_with_conf(im, TESS_SPARSE, timeout=45)
            if l3:
                cand3 = max(l3, key=lambda x: x[1])[0]
                if len(cand3) >= max(3, len(cand)-2):
                    cand, best = cand3, 75.0
        if best < conf_threshold and allow_trocr_fallback and USE_TROCR:
            try:
                cand4 = trocr_text(im)
                if len(cand4) > len(cand):
                    cand = cand4
            except Exception:
                pass
        out.append(cand)
    # If Tesseract found nothing, try sparse once
    if not out:
        l = tesseract_lines_with_conf(im, TESS_SPARSE, timeout=60)
        out = [t for t,_ in l] if l else []
    return [s for s in out if s.strip()]

def main():
    root = Path(".").resolve()
    # validate files
    missing = []
    for g, imgs in MAPPING.items():
        for img in imgs:
            if not (root / img).exists():
                missing.append(img)
    if missing:
        print("Missing image files:\n  " + "\n  ".join(missing))
        sys.exit(1)

    out_dir = root / "ws2025_ocr_full_pro"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = []

    for game, imgs in MAPPING.items():
        rows = []
        for img in imgs:
            p = root / img
            print(f"OCR: {game} – {p.name} …")
            lines = ocr_page_full(p, use_strong_pre=True, conf_threshold=70.0, allow_trocr_fallback=True)
            if not lines:
                rows.append({"Image": p.name, "Line": 0, "Text": "(No OCR text extracted)"})
            else:
                for i, line in enumerate(lines, 1):
                    rows.append({"Image": p.name, "Line": i, "Text": line})
        df = pd.DataFrame(rows, columns=["Image","Line","Text"])
        csv_path = out_dir / f"{game}.csv"
        df.to_csv(csv_path, index=False)
        csv_paths.append(csv_path)
        print(f"✓ Wrote {csv_path.name} with {len(df)} lines")

    # zip
    zip_path = root / "WS2025_full_sheets_OCR_PRO.zip"
    import zipfile
    with zipfile.ZipFile(zip_path, "w") as zf:
        for p in csv_paths:
            zf.write(p, arcname=p.name)
    print(f"\nAll done. ZIP: {zip_path}")

if __name__ == "__main__":
    main()

