# Indian Traffic Annotation & Quality Check

I hand-annotated 15 photos of Indian roads, wrote scripts to check my own labels for mistakes, and compared them with an independent set of labels for the same photos to see where and why two annotators disagree.

**Tools:** CVAT, Python (standard library, Pillow, matplotlib).
**Annotation format:** YOLO 1.1 (bounding boxes).

## Why I did this

Computer vision models for Indian roads depend on carefully labelled data: auto-rickshaws, two-wheelers carrying several riders, vans of many sizes, animals, vehicles parked bumper to bumper. I wanted hands-on experience of what makes annotation hard, and a repeatable way to measure label quality instead of guessing.

## Data and licence

- **Images:** the first 15 photos of the sample of the [DataCluster Indian Vehicle Dataset](https://huggingface.co/datasets/Dataclusterlabspvtltd/Indian-Vehicle-Dataset) on Hugging Face.
- **Licence:** CC BY-NC-ND 4.0, used here for non-commercial study. **This repository contains none of the dataset's images, none of its annotation files, and none of my labels on its images**, because the licence forbids redistributing derivatives. All results below are aggregate numbers.
- **Reproduce:** `hf download Dataclusterlabspvtltd/Indian-Vehicle-Dataset --repo-type dataset --local-dir ./indian-vehicle-dataset`

## What I did

1. **Wrote annotation rules first** ([annotation_rules.md](annotation_rules.md)): class definitions, how to treat riders, parked vehicles, partly hidden objects, small objects and animals.
2. **Annotated 15 images in CVAT** with 9 classes: car, two_wheeler, auto_rickshaw, bus, truck, small_truck, tempo_traveller, tractor, pedestrian.
3. **Quality-checked my own labels** with `qa_check.py`: invalid classes and values, boxes outside the image, tiny or oversized boxes, empty images, duplicate and heavily overlapping boxes, unused classes.
4. **Compared my labels with the dataset's own annotations** using `compare_with_reference.py`: boxes matched by overlap (IoU), then class agreement, boxes only I drew and boxes only the reference has.
5. **Reviewed every disagreement visually** with `view_comparison.py` (images with both sets of boxes drawn; kept local because of the licence).

## Results

### My annotations
- 15 images, 55 boxes (40 vehicles, 15 pedestrians), average 3.7 boxes per image.
- Boxes per class: car 13, two_wheeler 11, bus 6, tempo_traveller 6, small_truck 2, truck 1, tractor 1, auto_rickshaw 0, pedestrian 15.
- Classes with 0 to 2 boxes are too rare to measure, so I report no per-class accuracy for them.

### Self-check (`qa_check.py`)
- No mechanical errors: no invalid class IDs, out-of-range values, boxes outside the image, empty files or duplicate boxes.
- Two minor findings: one class name was capitalised differently from the rest (`Tractor`), and `auto_rickshaw` was defined but never used (none appeared in my 15 images).
- A clean report does not mean accurate labels; it only rules out mechanical errors.

### Comparison with the reference annotations
Pedestrians are excluded because the reference has no pedestrian class, and the reference's 3 `bicycle` boxes are excluded because I had no matching class. That leaves 40 of my boxes and 60 reference boxes.

| | IoU ≥ 0.5 | IoU ≥ 0.3 |
|---|---|---|
| Matched boxes | 36 | 38 |
| Mean IoU of matched boxes | 0.85 | 0.83 |
| Same class among matched | 36 / 36 | 38 / 38 |
| Reference boxes I also labelled | 60% | 63% |
| My boxes the reference also has | 90% | 95% |
| Only in my labels | 4 | 2 |
| Only in the reference | 24 | 22 |

Reference boxes I did not label (IoU 0.5), by class: two_wheelers 7, car 5, vehicle_truck 4, tempo 3, bus 3, auto 2. All 4 of my unmatched boxes were two-wheelers.

**What this says:** when we both drew the same object, we agreed closely on its position and always on its class. Almost all the disagreement is about *which objects get labelled*, not what they are called. Loosening the overlap threshold from 0.5 to 0.3 recovered only two more matches, so differences in box extent (for example, whether a rider is inside a two-wheeler box) explain only a small part of the gap.

### A data problem I found: reference files numbered one off
Pairing `image_N` with `image_N.xml` gave only 3 matched boxes, which was implausibly low. Two checks pointed to an offset:
- The image size recorded in each reference XML matched the size of the *previous* photo in most pairs I could check (`check_sizes.py`).
- Trying every offset from −3 to +3, box matches jumped to 36 at +1 (at most 4 at any other offset with IoU 0.5; at most 7 with IoU 0.3).

I therefore compared my `image_N` with reference `image_(N+1).xml`. I verified this on my 15 images only; I have not checked the rest of the sample.

### Visual review of the disagreements
I reviewed the side-by-side images (my boxes in green or orange, reference-only boxes in red) at IoU 0.3, where 22 reference boxes had no match from me. I sorted each one into the category that best explains it:

| Category | Boxes (of 22) | Examples |
|---|---|---|
| Partly hidden behind another object | 8 | parked buses in a row (image_0011), vehicles behind a van (image_0004, image_0015) |
| Small, far away or dark | 6 | distant vehicles on a road (image_0013), tiny objects near the horizon (image_0001, image_0012) |
| Cut off by the image edge | 5 | vehicle at the frame edge (image_0013), buses at both edges (image_0011), night image (image_0003) |
| Genuine misses (clear and fully visible) | 3 | a parked bike (image_0009), a small rider (image_0005), a cart-like vehicle (image_0008) |

The 2 boxes only I drew at IoU 0.3 were both in image_0012: small, distant objects at the right side of the frame that the reference does not label.

**Main pattern:** the biggest groups, 13 of 22 boxes, were vehicles that are partly hidden or cut off by the frame, which the reference labels and my "label only if more than half is visible" rule skipped. Another 6 were small or distant, which my "skip if unclear" rule explains. Only 3 looked like real misses. My guide had no rule for vehicles cut off by the image edge, so I would add one, and I would also label occluded vehicles whenever their type is identifiable.

## What I learned

- Most disagreement is about conventions (how much occlusion to accept, whether to box a distant object), so an explicit written guide matters as much as drawing careful boxes.
- A quality score needs an independent second set of labels; my own checks could only catch mechanical errors.
- Matching assumptions can silently break an evaluation. A tiny first match count was the signal that the pairing, not my labels, was wrong.

## Limitations

- 15 images and 40 vehicle boxes: small and uneven across classes.
- One annotator (me). The reference is a second annotator, not ground truth, so a disagreement is not automatically my mistake.
- The class mapping between my labels and the reference is my own interpretation (e.g. `tempo_traveller` ↔ `tempo`).
- The offset between my image numbers and the reference files was verified only on these 15 images.

## Repository contents

| File | Purpose |
|---|---|
| `annotation_rules.md` | Annotation guide |
| `qa_check.py` | Checks a YOLO export for labelling errors |
| `compare_with_reference.py` | Matches my boxes to Pascal VOC reference boxes and reports agreement; finds the file offset automatically |
| `check_sizes.py` | Compares photo sizes with the reference XML sizes (how I found the offset) |
| `view_comparison.py` | Draws both sets of boxes on each image for review (output stays local) |
| `results/` | Aggregate outputs: summaries and charts |

## Run it

```bash
pip install pillow matplotlib huggingface_hub
python qa_check.py "My Labels"
python compare_with_reference.py "My Labels" "indian-vehicle-dataset/annotations"
```

`My Labels` is a CVAT "YOLO 1.1" export of your own annotations (not included here).

## Credits

- Images and reference annotations: DataCluster Labs, Indian Vehicle Dataset (CC BY-NC-ND 4.0).
- Annotation tool: CVAT.
- The scripts were written with help from an AI assistant (Claude); I ran them on my own data and reviewed the results.
