"""
check_sizes.py - diagnose why my boxes don't line up with the reference boxes.

Compares, for each image: the raw JPEG size, the size after applying the phone's
rotation flag (EXIF), and the size written in the reference XML.

Usage:  py check_sizes.py "indian-vehicle-dataset\\images" "indian-vehicle-dataset\\annotations"
Needs:  py -m pip install pillow
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageOps

images, ann = Path(sys.argv[1]), Path(sys.argv[2])
print(f"{'image':<14}{'raw WxH':<14}{'exif':<6}{'displayed WxH':<16}{'xml WxH':<14}verdict")
for i in range(1, 16):
    name = f"image_{i:04d}"
    jpg = images / f"{name}.jpg"
    xml = ann / f"{name}.xml"
    if not jpg.exists() or not xml.exists():
        print(f"{name:<14}missing file")
        continue
    im = Image.open(jpg)
    raw = im.size
    orient = im.getexif().get(274, 1)
    shown = ImageOps.exif_transpose(im).size
    sz = ET.parse(xml).getroot().find("size")
    ref = (int(float(sz.findtext("width"))), int(float(sz.findtext("height"))))
    if ref == shown:
        verdict = "ok"
    elif ref == (shown[1], shown[0]):
        verdict = "ROTATED: XML uses the other orientation"
    else:
        verdict = "SIZE DIFFERS"
    print(f"{name:<14}{str(raw):<14}{orient!s:<6}{str(shown):<16}{str(ref):<14}{verdict}")