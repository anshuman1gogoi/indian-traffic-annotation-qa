"""
compare_with_reference.py - compare YOUR YOLO boxes with the reference Pascal VOC XML
boxes (DataCluster sample) and report where you agree and disagree.

Usage (from your project folder):
    py compare_with_reference.py "My Labels" "indian-vehicle-dataset\\annotations"

Files are paired by name: My Labels/obj_train_data/image_0001.txt <-> annotations/image_0001.xml

Writes:
    comparison_summary.md   aggregate numbers only (safe to put in your README)
    comparison_report.csv   one row per disagreement (KEEP LOCAL: it contains the
                            reference boxes, which the dataset licence does not let you republish)
    iou_hist.png            histogram of IoU for matched boxes
"""
import argparse
import csv
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------
# Class mapping: YOUR class -> set of reference classes counted as "same".
# Names are normalised (lowercase, letters/digits only) before comparing.
# EDIT THIS if the class names printed by the script differ.
# ---------------------------------------------------------------
MAPPING = {
    "car": {"car"},
    "tempo_traveller": {"tempo", "tempotraveller"},
    "two_wheeler": {"twowheelers", "twowheeler"},
    "auto_rickshaw": {"auto", "indianauto"},
    "bus": {"bus"},
    "truck": {"vehicletruck", "truck", "indiantruck"},
    "small_truck": {"vehicletruck", "truck", "pickup", "indiantruck"},
    "tractor": {"tractor"},
    "pedestrian": None,          # no equivalent in the reference: excluded
}

# Reference classes you have no label for: left out of the comparison.
IGNORE_REFERENCE = {"bicycle"}


def canon(c):
    """Map a label name to its MAPPING key; treats any 'pedes...' spelling as pedestrian."""
    c = c.lower()
    return "pedestrian" if c.startswith("pedes") else c


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def to_xyxy_norm(x, y, w, h):
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def iou_xyxy(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_mine(path, names):
    """YOLO file -> list of (class_name, (x1,y1,x2,y2) normalised)."""
    out = []
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        cls = int(p[0])
        x, y, w, h = map(float, p[1:])
        out.append((canon(names[cls]), to_xyxy_norm(x, y, w, h)))
    return out


def read_reference(path):
    """VOC XML -> ((img_w, img_h), list of (class_name, (x1,y1,x2,y2) normalised))."""
    root = ET.parse(path).getroot()
    size = root.find("size")
    W = float(size.findtext("width"))
    H = float(size.findtext("height"))
    out = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append((name, (x1 / W, y1 / H, x2 / W, y2 / H)))
    return (W, H), out


def same_class(mine, theirs):
    allowed = MAPPING.get(mine)
    return allowed is not None and norm(theirs) in allowed


def match(mine, theirs, thresh):
    """Greedy one-to-one matching on IoU (class-agnostic). Returns pairs, unmatched_mine, unmatched_theirs."""
    cands = []
    for i, (_, bm) in enumerate(mine):
        for j, (_, bt) in enumerate(theirs):
            v = iou_xyxy(bm, bt)
            if v >= thresh:
                cands.append((v, i, j))
    cands.sort(reverse=True)
    used_m, used_t, pairs = set(), set(), []
    for v, i, j in cands:
        if i in used_m or j in used_t:
            continue
        used_m.add(i)
        used_t.add(j)
        pairs.append((i, j, v))
    um = [i for i in range(len(mine)) if i not in used_m]
    ut = [j for j in range(len(theirs)) if j not in used_t]
    return pairs, um, ut


def xml_for(lf, ann, shift):
    """image_0007.txt with shift +1 -> annotations/image_0008.xml"""
    m = re.fullmatch(r"(.*?)(\d+)", lf.stem)
    prefix, num = m.group(1), m.group(2)
    return ann / f"{prefix}{int(num) + shift:0{len(num)}d}.xml"


def count_matches(root, ann, names, shift, thresh):
    """Quick class-agnostic count of matched boxes for one shift (used to pick the best shift)."""
    total = 0
    for lf in sorted((root / "obj_train_data").glob("*.txt")):
        xf = xml_for(lf, ann, shift)
        if not xf.exists():
            continue
        mine = [t for t in read_mine(lf, names) if MAPPING.get(t[0]) is not None]
        _, theirs = read_reference(xf)
        theirs = [t for t in theirs if norm(t[0]) not in IGNORE_REFERENCE]
        total += len(match(mine, theirs, thresh)[0])
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", help="CVAT YOLO export folder (has obj.names)")
    ap.add_argument("annotations", help="folder of reference Pascal VOC .xml files")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU needed to call two boxes the same object")
    ap.add_argument("--shift", default="auto",
                    help="pair image_N with reference XML number N+shift. 'auto' tries -3..+3 and uses the best")
    args = ap.parse_args()

    root = Path(args.labels)
    ann = Path(args.annotations)
    names = [n.strip() for n in (root / "obj.names").read_text().splitlines() if n.strip()]
    names = [n.lower() for n in names]            # so 'Tractor' == 'tractor'

    if args.shift == "auto":
        print("Trying each offset between my image numbers and the reference XML numbers:")
        scores = {sh: count_matches(root, ann, names, sh, args.iou) for sh in range(-3, 4)}
        for sh, sc in scores.items():
            print(f"  shift {sh:+d}: {sc} matched boxes")
        shift = max(scores, key=scores.get)
        print(f"-> using shift {shift:+d}\n")
    else:
        shift = int(args.shift)

    rows = []                 # disagreement rows for the CSV
    ious = []                 # IoU of all matched pairs
    confusion = Counter()     # (my class, their class) for matched, different-class pairs
    only_mine_cls = Counter()
    only_ref_cls = Counter()
    n_pairs = n_same = 0
    mine_total = mine_excluded = mine_only = 0
    theirs_total = theirs_only = 0
    ref_classes = Counter()
    unmapped_mine = Counter()
    images_used = 0
    missing = []

    for lf in sorted((root / "obj_train_data").glob("*.txt")):
        xf = xml_for(lf, ann, shift)
        if not xf.exists():
            missing.append(lf.stem)
            continue
        images_used += 1
        mine_all = read_mine(lf, names)
        (W, H), theirs = read_reference(xf)
        for c, _ in theirs:
            ref_classes[c] += 1
        theirs = [t for t in theirs if norm(t[0]) not in IGNORE_REFERENCE]

        # pedestrians (and any unmapped class) have no equivalent: leave them out
        mine = []
        for c, b in mine_all:
            if c not in MAPPING:
                unmapped_mine[c] += 1
            if MAPPING.get(c) is None:
                mine_excluded += 1
            else:
                mine.append((c, b))
        mine_total += len(mine)
        theirs_total += len(theirs)

        pairs, um, ut = match(mine, theirs, args.iou)
        for i, j, v in pairs:
            n_pairs += 1
            ious.append(v)
            if same_class(mine[i][0], theirs[j][0]):
                n_same += 1
            else:
                confusion[(mine[i][0], theirs[j][0])] += 1
                rows.append([lf.stem, "class_disagreement", mine[i][0], theirs[j][0], f"{v:.2f}"])
        for i in um:
            mine_only += 1
            only_mine_cls[mine[i][0]] += 1
            rows.append([lf.stem, "only_in_mine", mine[i][0], "", ""])
        for j in ut:
            theirs_only += 1
            only_ref_cls[theirs[j][0]] += 1
            rows.append([lf.stem, "only_in_reference", "", theirs[j][0], ""])

    if images_used == 0:
        raise SystemExit("No matching image_XXXX.xml files found. Check the annotations folder path.")

    mean_iou = sum(ious) / len(ious) if ious else 0.0
    agree = n_same / n_pairs if n_pairs else 0.0
    found_by_me = n_pairs / theirs_total if theirs_total else 0.0
    mine_in_ref = n_pairs / mine_total if mine_total else 0.0

    print(f"Pairing used                   : image_N <-> reference XML N{shift:+d}")
    print(f"Images compared                : {images_used}" + (f"  (no XML for: {', '.join(missing)})" if missing else ""))
    print(f"Reference classes found        : {dict(ref_classes)}")
    if unmapped_mine:
        print(f"WARNING classes missing from MAPPING: {dict(unmapped_mine)}")
    print(f"\nMy boxes compared              : {mine_total}  (+{mine_excluded} pedestrian boxes excluded)")
    print(f"Reference boxes                : {theirs_total}")
    print(f"Matched (IoU >= {args.iou})          : {n_pairs}")
    print(f"  mean IoU of matched boxes    : {mean_iou:.2f}")
    print(f"  same class                   : {n_same} of {n_pairs} ({agree:.0%})")
    print(f"Reference boxes I also labelled: {found_by_me:.0%}")
    print(f"My boxes the reference has too : {mine_in_ref:.0%}")
    print(f"Only in my labels              : {mine_only}")
    print(f"Only in the reference          : {theirs_only}")
    if only_ref_cls:
        print("\nReference boxes I did NOT label, by reference class:")
        for c, n in only_ref_cls.most_common():
            print(f"  {c:<16}{n:>4}")
    if only_mine_cls:
        print("\nMy boxes with no reference match, by my class:")
        for c, n in only_mine_cls.most_common():
            print(f"  {c:<16}{n:>4}")
    if confusion:
        print("\nClass disagreements (mine -> reference):")
        for (a, b), n in confusion.most_common():
            print(f"  {a:<16} -> {b:<18} {n}")

    # ---- outputs --------------------------------------------------
    with open("comparison_report.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "type", "my_class", "reference_class", "iou"])
        wr.writerows(rows)

    with open("comparison_summary.md", "w") as f:
        f.write("# Comparison with the reference annotations\n\n")
        f.write(f"- Pairing: my image N compared with reference XML N{shift:+d} (chosen by best box overlap)\n")
        f.write(f"- Images compared: {images_used}\n")
        f.write(f"- My boxes compared: {mine_total} (pedestrian boxes excluded: {mine_excluded})\n")
        f.write(f"- Reference boxes: {theirs_total}\n")
        f.write(f"- Matched at IoU >= {args.iou}: {n_pairs}\n")
        f.write(f"- Mean IoU of matched boxes: {mean_iou:.2f}\n")
        f.write(f"- Same class among matched: {n_same}/{n_pairs} ({agree:.0%})\n")
        f.write(f"- Reference boxes I also labelled: {found_by_me:.0%}\n")
        f.write(f"- My boxes also present in the reference: {mine_in_ref:.0%}\n")
        f.write(f"- Only in my labels: {mine_only}; only in the reference: {theirs_only}\n\n")
        if only_ref_cls:
            f.write("Reference boxes not labelled by me: " + ", ".join(f"{c} {n}" for c, n in only_ref_cls.most_common()) + "\n\n")
        if only_mine_cls:
            f.write("My boxes with no reference match: " + ", ".join(f"{c} {n}" for c, n in only_mine_cls.most_common()) + "\n\n")
        if confusion:
            f.write("| My class | Reference class | Count |\n|---|---|---|\n")
            for (a, b), n in confusion.most_common():
                f.write(f"| {a} | {b} | {n} |\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 3.5))
        plt.hist(ious, bins=10, range=(args.iou, 1.0), color="steelblue", edgecolor="white")
        plt.xlabel("IoU of matched boxes")
        plt.ylabel("count")
        plt.title("How closely my boxes match the reference")
        plt.tight_layout()
        plt.savefig("iou_hist.png", dpi=120)
    except ImportError:
        pass
    print("\nWrote comparison_summary.md (publishable), comparison_report.csv (keep local), iou_hist.png")


if __name__ == "__main__":
    main()
