#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from zipfile import ZipFile
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import pytesseract

# ---- Map your images to games (based on your uploads) ----
# Game 3 has two sheets. The 7th image is Game 6.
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

# ---- Fast-ish preprocessing for handwriting ----
def preprocess_fast(path: Path, max_w=1800) -> Image.Image:
    im = Image.open(path).convert("L")
    if im.width > max_w:
        r = max_w / im.width
        im = im.resize((max_w, int(im.height * r)))
    im = ImageOps.autocontrast(im)
    im = ImageEnhance.Contrast(im).enhance(1.6)
    im = im.filter(ImageFilter.SHARPEN)
    return im

def ocr_image_to_lines(im: Image.Image, timeout=25) -> list[str]:
    # psm 6 = assume a block of text; for sparse pages try 11 for speed, 6 for more structure
    try:
        txt = pytesseract.image_to_string(im, config="--psm 6", timeout=timeout)
    except RuntimeError:
        # fallback to sparse mode if Tesseract times out
        txt = pytesseract.image_to_string(im, config="--psm 11", timeout=timeout)
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return lines

def main():
    root = Path(".").resolve()
    # Verify images exist; let user know if not
    missing = []
    for game, imgs in MAPPING.items():
        for img in imgs:
            if not (root / img).exists():
                missing.append(img)
    if missing:
        print("Some expected image files were not found in this folder:")
        for m in missing:
            print("  -", m)
        print("\nPut the images in the same folder as this script and run again.")
        sys.exit(1)

    out_dir = root / "ws2025_ocr_full"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = []
    for game, imgs in MAPPING.items():
        rows = []
        for img in imgs:
            path = root / img
            im = preprocess_fast(path)
            lines = ocr_image_to_lines(im, timeout=25)
            for i, line in enumerate(lines, 1):
                rows.append({"Image": path.name, "Line": i, "Text": line})
        if not rows:
            rows = [{"Image": "(missing)", "Line": 0, "Text": "(No OCR text extracted)"}]
        df = pd.DataFrame(rows, columns=["Image", "Line", "Text"])
        csv_path = out_dir / f"{game}.csv"
        df.to_csv(csv_path, index=False)
        csv_paths.append(csv_path)
        print(f"✓ Wrote {csv_path.name} with {len(df)} lines")

    zip_path = root / "WS2025_full_sheets_OCR.zip"
    with ZipFile(zip_path, "w") as zf:
        for p in csv_paths:
            zf.write(p, arcname=p.name)
    print(f"\nAll done. ZIP created: {zip_path}")

if __name__ == "__main__":
    main()

