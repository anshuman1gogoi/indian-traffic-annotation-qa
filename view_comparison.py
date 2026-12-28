"""
view_comparison.py - draw YOUR boxes and the reference boxes on each image so you can
see exactly where you and the reference annotators disagree.

Colours:
    green  = my box that matches a reference box
    orange = my box with NO reference match
    red    = reference box I did NOT label
    (matched reference boxes are not drawn again)

Usage (from your project folder):
    py view_comparison.py "My Labels" "indian-vehicle-dataset\\images" "indian-vehicle-dataset\\annotations"

Output: folder review_images/  -- KEEP LOCAL, do not commit it: it shows the
reference boxes on the dataset's photos, which the dataset licence does not let you republish.
Needs: compare_with_reference.py in the same folder, and pillow.
"""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

import compare_with_reference as cmp


def draw(img, box, color, label):
    W, H = img.size
    x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    d = ImageDraw.Draw(img)
    t = max(3, W // 300)
    d.rectangle([x1, y1, x2, y2], outline=color, width=t)
    d.text((x1 + t, max(0, y1 - 12)), label, fill=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("images")
    ap.add_argument("annotations")
    ap.add_argument("--shift", type=int, default=1, help="reference XML number = image number + shift")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--max-side", type=int, default=1400)
    args = ap.parse_args()

    root, imgdir, ann = Path(args.labels), Path(args.images), Path(args.annotations)
    names = [n.strip().lower() for n in (root / "obj.names").read_text().splitlines() if n.strip()]
    out = Path("review_images")
    out.mkdir(exist_ok=True)

    for lf in sorted((root / "obj_train_data").glob("*.txt")):
        xf = cmp.xml_for(lf, ann, args.shift)
        jpg = imgdir / (lf.stem + ".jpg")
        if not xf.exists() or not jpg.exists():
            print(f"skip {lf.stem} (missing image or XML)")
            continue
        img = ImageOps.exif_transpose(Image.open(jpg)).convert("RGB")
        scale = args.max_side / max(img.size)
        if scale < 1:
            img = img.resize((int(img.width * scale), int(img.height * scale)))

        mine_all = cmp.read_mine(lf, names)
        mine = [t for t in mine_all if cmp.MAPPING.get(t[0]) is not None]
        _, theirs = cmp.read_reference(xf)
        theirs = [t for t in theirs if cmp.norm(t[0]) not in cmp.IGNORE_REFERENCE]
        pairs, um, ut = cmp.match(mine, theirs, args.iou)

        matched_mine = {i for i, _, _ in pairs}
        for i, (c, b) in enumerate(mine):
            draw(img, b, "lime" if i in matched_mine else "orange", f"mine: {c}")
        for j in ut:
            draw(img, theirs[j][1], "red", f"ref: {theirs[j][0]}")

        img.save(out / f"{lf.stem}_review.jpg", quality=85)
        print(f"{lf.stem}: {len(pairs)} matched, {len(um)} mine-only (orange), {len(ut)} ref-only (red)")
    print(f"\nSaved to {out}/  (keep local; do not commit)")


if __name__ == "__main__":
    main()