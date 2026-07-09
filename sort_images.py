# ==============================================================
# dataset/sort_images.py
#
# Automatically sorts images from a Kaggle dataset CSV into
# the low/ medium/ high/ folders.
#
# Usage:
#   python dataset/sort_images.py \
#       --csv   dataset/kaggle_labels.csv \
#       --imgdir dataset/raw_images \
#       --out    dataset/images
#
# Expects CSV with at least two columns:
#   - An image filename column  (e.g. "filename", "image", "file")
#   - A severity label column   (e.g. "severity", "label", "class")
#
# Common Kaggle column names are auto-detected.
# ==============================================================

import os
import shutil
import argparse
import pandas as pd
from pathlib import Path

# ── Maps various Kaggle label spellings → our 3 classes ──────
LABEL_MAP = {
    # Low
    '0': 'low', 'low': 'low', 'minor': 'low', 'slight': 'low',
    'property damage only': 'low', 'no injury': 'low', '1': 'low',
    # Medium
    '1': 'medium', 'medium': 'medium', 'moderate': 'medium',
    'serious': 'medium', 'injury': 'medium', '2': 'medium',
    # High
    '2': 'high', 'high': 'high', 'severe': 'high', 'fatal': 'high',
    'fatality': 'high', 'major': 'high', 'critical': 'high', '3': 'high',
}

# Possible CSV column names for filename and label
FILENAME_COLS = ['filename', 'file', 'image', 'image_name', 'img', 'name', 'path']
LABEL_COLS    = ['severity', 'label', 'class', 'accident_severity',
                 'Accident_Severity', 'severity_class', 'target', 'Category']


def detect_col(df, candidates):
    """Return the first column name from candidates that exists in df."""
    for c in candidates:
        if c in df.columns:
            return c
        # case-insensitive fallback
        matches = [col for col in df.columns if col.lower() == c.lower()]
        if matches:
            return matches[0]
    return None


def sort_images(csv_path, img_dir, out_dir):
    df = pd.read_csv(csv_path)
    print(f"\nLoaded CSV: {len(df)} rows, columns: {list(df.columns)}")

    # Auto-detect columns
    file_col  = detect_col(df, FILENAME_COLS)
    label_col = detect_col(df, LABEL_COLS)

    if not file_col:
        print(f"\nCould not detect filename column. Available: {list(df.columns)}")
        file_col = input("Enter filename column name: ").strip()
    if not label_col:
        print(f"\nCould not detect label column. Available: {list(df.columns)}")
        label_col = input("Enter label column name: ").strip()

    print(f"\nUsing columns: filename='{file_col}'  label='{label_col}'")
    print(f"Label distribution:\n{df[label_col].value_counts()}")

    # Create output folders
    for cls in ['low', 'medium', 'high']:
        os.makedirs(os.path.join(out_dir, cls), exist_ok=True)

    # Sort images
    counts   = {'low': 0, 'medium': 0, 'high': 0}
    skipped  = []
    unmapped = []

    for _, row in df.iterrows():
        filename = str(row[file_col]).strip()
        raw_label = str(row[label_col]).strip().lower()

        severity = LABEL_MAP.get(raw_label)
        if severity is None:
            unmapped.append(raw_label)
            continue

        # Search for the file
        src = None
        for ext in ['', '.jpg', '.jpeg', '.png']:
            candidate = os.path.join(img_dir, filename + ext)
            if os.path.isfile(candidate):
                src = candidate
                break

        if src is None:
            skipped.append(filename)
            continue

        # Build unique destination filename
        dst_name = f"{severity}_{counts[severity]:04d}{Path(src).suffix}"
        dst = os.path.join(out_dir, severity, dst_name)
        shutil.copy2(src, dst)
        counts[severity] += 1

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "="*50)
    print("  SORTING COMPLETE")
    print("="*50)
    total = sum(counts.values())
    for cls, n in counts.items():
        bar = '█' * (n // 10)
        print(f"  {cls:<10} {n:>4} images  {bar}")
    print(f"\n  Total sorted : {total}")
    print(f"  Skipped      : {len(skipped)} (files not found)")
    if unmapped:
        unique_unmapped = list(set(unmapped))
        print(f"  Unmapped labels: {unique_unmapped[:10]}")
        print("  → Add these to LABEL_MAP in sort_images.py and re-run.")

    # Balance check
    if counts['low'] > 0 and counts['medium'] > 0 and counts['high'] > 0:
        mn, mx = min(counts.values()), max(counts.values())
        ratio  = mn / mx
        if ratio < 0.6:
            print(f"\n  ⚠️  Imbalance detected (ratio {ratio:.2f}). Consider:")
            print("     - Collecting more images for the smaller class, OR")
            print("     - Setting class_weight='balanced' in train_models.py (already done).")
        else:
            print(f"\n  ✅ Classes are balanced (ratio {ratio:.2f}). Good to train!")

    print(f"\nNext step: python train_models.py\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sort accident images by severity label')
    parser.add_argument('--csv',    required=True,  help='Path to CSV with labels')
    parser.add_argument('--imgdir', required=True,  help='Directory containing raw images')
    parser.add_argument('--out',    default='dataset/images', help='Output directory')
    args = parser.parse_args()

    sort_images(
        csv_path = args.csv,
        img_dir  = args.imgdir,
        out_dir  = args.out
    )
