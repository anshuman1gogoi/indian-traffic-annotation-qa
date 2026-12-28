"""
qa_check.py - quality checks for a YOLO-format annotation export (e.g. from CVAT).

Usage (run from your project folder):
    python qa_check.py "My Labels"
    python qa_check.py "My Labels" --img-w 3000 --img-h 4000

It expects the CVAT YOLO 1.1 layout:
    My Labels/obj.names
    My Labels/obj_train_data/image_0001.txt ...

It prints a summary and writes:
    qa_report.csv      every flagged item (one row per problem)
    class_counts.png   boxes per class

Each YOLO line is:  class_id  x_center  y_center  width  height   (all 0-1)
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def to_xyxy(x, y, w, h):
    """Centre/width/height -> corner coordinates (still normalised 0-1)."""
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def iou(a, b):
    """Intersection over union of two (x, y, w, h) boxes."""
    ax1, ay1, ax2, ay2 = to_xyxy(*a)
    bx1, by1, bx2, by2 = to_xyxy(*b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def read_labels(path):
    """Return (boxes, problems). boxes = list of (line_no, cls, x, y, w, h)."""
    boxes, problems = [], []
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            problems.append((i, "bad_format", f"expected 5 values, got {len(parts)}"))
            continue
        try:
            cls = int(parts[0])
            x, y, w, h = (float(p) for p in parts[1:])
        except ValueError:
            problems.append((i, "bad_format", "non-numeric value"))
            continue
        boxes.append((i, cls, x, y, w, h))
    return boxes, problems


# ---------------------------------------------------------------
# Main checks
# ---------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="CVAT YOLO export folder (contains obj.names)")
    ap.add_argument("--img-w", type=int, default=None, help="image width in px (optional)")
    ap.add_argument("--img-h", type=int, default=None, help="image height in px (optional)")
    ap.add_argument("--min-px", type=int, default=20, help="smallest allowed box side in px")
    ap.add_argument("--dup-iou", type=float, default=0.85, help="IoU above this = duplicate box")
    ap.add_argument("--overlap-iou", type=float, default=0.5, help="IoU above this = review overlap")
    ap.add_argument("--max-area", type=float, default=0.80, help="box area fraction above this = suspiciously big")
    args = ap.parse_args()

    root = Path(args.folder)
    names = [n.strip() for n in (root / "obj.names").read_text().splitlines() if n.strip()]
    label_files = sorted((root / "obj_train_data").glob("*.txt"))
    if not label_files:
        raise SystemExit(f"No .txt label files found in {root / 'obj_train_data'}")

    flags = []   # (image, line, check, severity, detail)

    def flag(image, line, check, severity, detail):
        flags.append((image, line, check, severity, detail))

    # --- class list checks -------------------------------------
    for i, n in enumerate(names):
        if not re.fullmatch(r"[a-z][a-z0-9_]*", n):
            flag("obj.names", i + 1, "class_name_style", "low",
                 f"'{n}' is not lowercase_snake_case like the other labels")

    class_counts = Counter()
    boxes_per_image = {}

    for lf in label_files:
        img = lf.stem
        boxes, problems = read_labels(lf)
        for line_no, check, detail in problems:
            flag(img, line_no, check, "high", detail)

        boxes_per_image[img] = len(boxes)
        if not boxes:
            flag(img, "", "no_labels", "medium", "image has no boxes")

        for (ln, cls, x, y, w, h) in boxes:
            # class id valid?
            if cls < 0 or cls >= len(names):
                flag(img, ln, "bad_class_id", "high", f"class id {cls} not in obj.names")
                continue
            class_counts[names[cls]] += 1

            # values inside 0-1 and box inside the image?
            if not all(0 <= v <= 1 for v in (x, y, w, h)):
                flag(img, ln, "out_of_range", "high", f"values outside 0-1: {x:.3f} {y:.3f} {w:.3f} {h:.3f}")
            x1, y1, x2, y2 = to_xyxy(x, y, w, h)
            if x1 < -0.002 or y1 < -0.002 or x2 > 1.002 or y2 > 1.002:
                flag(img, ln, "box_outside_image", "high", f"{names[cls]} box extends past the image edge")

            # zero / negative size
            if w <= 0 or h <= 0:
                flag(img, ln, "zero_size", "high", f"{names[cls]} has width or height <= 0")
                continue

            # tiny box
            if args.img_w and args.img_h:
                pw, ph = w * args.img_w, h * args.img_h
                if pw < args.min_px or ph < args.min_px:
                    flag(img, ln, "tiny_box", "medium",
                         f"{names[cls]} is {pw:.0f}x{ph:.0f}px (rule: skip under {args.min_px}px)")
            elif w < 0.01 or h < 0.01:
                flag(img, ln, "tiny_box", "medium",
                     f"{names[cls]} side is under 1% of the image (give --img-w/--img-h for pixel check)")

            # suspiciously big box
            if w * h > args.max_area:
                flag(img, ln, "huge_box", "medium", f"{names[cls]} covers {w*h:.0%} of the image")

        # duplicates and overlaps between boxes in the same image
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                A, B = boxes[a], boxes[b]
                if A[1] >= len(names) or B[1] >= len(names):
                    continue
                v = iou(A[2:], B[2:])
                if v >= args.dup_iou:
                    kind = "duplicate_box" if A[1] == B[1] else "duplicate_box_diff_class"
                    flag(img, f"{A[0]},{B[0]}", kind, "high",
                         f"{names[A[1]]} vs {names[B[1]]}, IoU {v:.2f}")
                elif v >= args.overlap_iou:
                    flag(img, f"{A[0]},{B[0]}", "heavy_overlap", "review",
                         f"{names[A[1]]} vs {names[B[1]]}, IoU {v:.2f} (parked/crowded or double label?)")

    # classes defined but never used
    for n in names:
        if class_counts[n] == 0:
            flag("obj.names", "", "unused_class", "low", f"'{n}' is defined but has no boxes")

    # --- report -------------------------------------------------
    total_boxes = sum(class_counts.values())
    print(f"Images with label files : {len(label_files)}")
    print(f"Total boxes             : {total_boxes}")
    print(f"Average boxes per image : {total_boxes / len(label_files):.1f}")
    print("\nBoxes per class:")
    for n in names:
        print(f"  {n:<16}{class_counts[n]:>4}")
    if total_boxes:
        top, top_n = class_counts.most_common(1)[0]
        print(f"\nMost common class: {top} ({top_n / total_boxes:.0%} of boxes)")

    by_check = Counter(f[2] for f in flags)
    print(f"\nFlagged items: {len(flags)}")
    for check, n in by_check.most_common():
        print(f"  {check:<26}{n:>4}")

    with open("qa_report.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "line(s)", "check", "severity", "detail"])
        wr.writerows(flags)
    print("\nWrote qa_report.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(names, [class_counts[n] for n in names], color="steelblue")
        ax.set_title("Boxes per class")
        ax.set_ylabel("count")
        plt.xticks(rotation=40, ha="right")
        plt.tight_layout()
        plt.savefig("class_counts.png", dpi=120)
        print("Wrote class_counts.png")
    except ImportError:
        print("(matplotlib not installed, skipping chart: pip install matplotlib)")


if __name__ == "__main__":
    main()