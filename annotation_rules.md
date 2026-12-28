# Annotation rules

Dataset: DataCluster Indian Vehicle Dataset (sample)
Tool: CVAT, rectangle shapes, exported as YOLO 1.1

## Class decisions
- Passenger vans (e.g. Maruti Eco) are labelled `car`.
- Bigger passenger vans (e.g. Force Traveller-style) are labelled `tempo_traveller`.
- Medium-sized goods carriers are labelled `small_truck`.
- Large trucks, including a partly hidden orange vehicle behind the hedge in image_0001, are labelled `truck`.
- Two-wheelers: the box includes the rider.
- Pedestrians: label people who are clearly visible and not riding a two-wheeler (riders are covered by the two-wheeler box).
- Animals are not labelled.

## Box rules
- Boxes are drawn tightly around the visible part of the object.
- Overlap between boxes of different vehicles is allowed (e.g. a rider in front of a car).
- Two boxes on the same object are not allowed.
- Two vehicles parked together may have overlapping boxes, but each vehicle gets exactly one box.

## Size and visibility rules
- Partly hidden objects are labelled if more than half is visible.
- Objects smaller than about 20 x 20 pixels, or too unclear to classify, are skipped.
- Dark or night images: label only vehicles I can recognise; skip the rest.

## Mapping to DataCluster classes (for the comparison step)
- `car` -> Car
- `tempo_traveller` -> Tempo Traveller
- `two_wheeler` -> Two Wheelers
- `auto_rickshaw` -> Indian Auto
- `bus` -> Bus
- `truck` -> Truck
- `small_truck` -> to be decided (Truck or Pick up)
- `pedestrian` -> no equivalent, excluded from the comparison

## Open questions
- `auto_rickshaw` gets flagged as there are no auto rickshaws labelled.