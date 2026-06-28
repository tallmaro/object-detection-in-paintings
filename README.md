# Detecting People in Paintings with YOLOv8

> Can an object detector trained on photographs find people in a Cubist painting?
> This project fine-tunes **YOLOv8** on artwork and measures how detection holds up
> as depiction drifts from realistic to abstract.

<p align="center">
  <img src="assets/detections/detection-1-titian-realistic.jpg" alt="YOLOv8 detecting a person in Titian's portrait with 0.89 confidence" width="380">
</p>
<p align="center"><em>Titian, <strong>Portrait of Jacopo Dolfin</strong> — detected as <code>person</code> at 0.89 confidence.</em></p>

---

## Overview

Object detectors are trained almost entirely on natural photographs, so they tend to
struggle when the input is a *painting*. This project investigates **YOLO's detection
capabilities across painting styles** by fine-tuning the model on
[**PeopleArt**](https://github.com/BathVisArtData/PeopleArt) — a dataset of artworks
annotated with "person" bounding boxes spanning ~43 styles, from High Renaissance realism
to Cubo-Futurism.

**Key findings:**

- Fine-tuning on PeopleArt helps YOLO **generalize from photographs to art**, reaching a
  final **mAP50 of 67%**.
- The detector does well on **realistic** person depictions and **struggles with abstract**
  ones — confidence falls off sharply as figures become more stylized.
- **Transfer learning** measurably improves detection of the harder, abstract cases.
- Visualizing YOLO's convolutional feature maps gives some intuition for *how* the network
  reads a painting it was never designed to see.

> [!NOTE]
> **On the numbers in this repo.** The headline **mAP50 = 67%** is the final result from the
> full training reported in the accompanying thesis. The notebook included here
> (`notebooks/02_yolo_transfer.ipynb`) is the **experimentation pipeline** and was last run as
> a reduced **10-epoch** pass on a validation subset (329 images / 781 person instances),
> topping out at **mAP50 ≈ 0.55**. The notebook is preserved as the methodology/record of the
> work, not as a one-click reproduction of the final 67% model.

| Model run | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| **Final model** (thesis, full training) | **0.67** | — | — | — |
| Experimentation run (this repo's notebook, 10 epochs) | 0.55 | 0.30 | 0.63 | 0.45 |

---

## Realistic → Abstract: detection degrades with style

The clearest result is qualitative. As depiction moves away from naturalism, the detector's
confidence drops and figures start getting missed entirely.

| | Painting | Style | What YOLO does |
|---|---|---|---|
| <img src="assets/detections/detection-1-titian-realistic.jpg" width="170"> | Titian, *Portrait of Jacopo Dolfin* | High Renaissance (realistic) | Single confident detection — `person 0.89` |
| <img src="assets/detections/detection-2-longhi-patrician-family.jpg" width="170"> | Pietro Longhi, *A Patrician Family* | Rococo (realistic, crowded) | Finds 7 people (0.29–0.72) — but tags the swaddled infant `teddy bear 0.41` |
| <img src="assets/detections/detection-3-filonov-east-west-abstract.jpg" width="170"> | Pavel Filonov, *East and West* | Analytical Realism (abstract) | Catches only the most naturalistic figure (`person 0.53`); misses the two stylized central figures |
| <img src="assets/detections/detection-4-malevich-knifegrinder-abstract.jpg" width="170"> | Kazimir Malevich, *The Knifegrinder* | Cubo-Futurism (abstract) | Two low-confidence boxes (0.32, 0.35) over a fragmented figure |

Realistic portraits get crisp, high-confidence boxes; abstract works get hesitant, partial,
or missed detections — and occasionally an amusing misclassification.

---

## How YOLO "sees" a painting

To understand *why* abstract styles are hard, the project visualizes intermediate
convolutional activations. Below: Filonov's *Mother* (1916) and the 256 feature-map channels
of a deep YOLO layer responding to it — the network decomposes the canvas into edge, texture,
and region detectors that were tuned on photographs, not paint.

<p align="center">
  <img src="assets/feature-maps/filonov-mother-source.jpg" alt="Pavel Filonov, Mother (1916)" height="240">
  &nbsp;&nbsp;
  <img src="assets/feature-maps/filonov-layer21-256channels.png" alt="256 feature-map channels from a deep YOLO layer" height="240">
</p>
<p align="center"><em>Source painting (left) and 256 channels of a deep convolutional layer's activations (right).</em></p>

---

## The dataset (EDA)

[PeopleArt](https://github.com/BathVisArtData/PeopleArt) is imbalanced and sparsely annotated,
so the project starts with exploratory analysis and clean-up. Of the original **4,778 images,
only 1,644 carry person annotations**; the working set is balanced to roughly **40 annotations
per style** across the **43 styles**.

<p align="center">
  <img src="assets/eda/annotations-per-style.png" alt="Number of person annotations per art style" width="640">
</p>
<p align="center"><em>Person annotations per style after balancing — ~40 each across 43 styles.</em></p>

<p align="center">
  <img src="assets/eda/bbox-distribution.png" alt="Joint distribution of bounding-box center and size" width="460">
</p>
<p align="center"><em>Bounding-box geometry: centers <code>(x, y)</code> cluster mid-frame, and boxes skew tall and narrow — i.e. standing figures.</em></p>

---

## Repository structure

```
object-detection-in-paintings/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_eda.ipynb            # data clean-up + exploratory analysis
│   └── 02_yolo_transfer.ipynb  # XML→YOLO labels, training, evaluation, feature maps
└── assets/
    ├── detections/             # annotated detection examples (realistic → abstract)
    ├── eda/                    # dataset analysis plots
    └── feature-maps/           # convolutional activation visualizations
```

## Method, in brief

1. **Parse & convert labels** — PeopleArt ships PASCAL-VOC XML; the pipeline converts these to
   YOLO `.txt` format and writes a `data.yaml`.
2. **Balance & split** — filter to annotated images, cap per-style counts, `train_test_split`.
3. **Fine-tune YOLOv8** — start from COCO-pretrained weights and train on the art domain, with
   and without augmentation.
4. **Evaluate** — precision / recall / mAP50 / mAP50-95, plus per-style qualitative inspection.
5. **Interpret** — visualize convolutional feature maps to probe how the network reads art.

## Running it

```bash
pip install -r requirements.txt
# Download PeopleArt into ./PeopleArt (see dataset link below), then open:
jupyter notebook notebooks/02_yolo_transfer.ipynb
```

> The dataset and trained weights are intentionally **not** committed (see `.gitignore`).
> Grab PeopleArt from the link below to re-run the pipeline.

## References

- **Dataset:** [PeopleArt](https://github.com/BathVisArtData/PeopleArt) — Westlake, Cai & Hall,
  *Detecting People in Artwork with CNNs* (ECCV Workshops, 2016).
- **Model:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).

*This repository accompanies a thesis on person detection in paintings across depiction styles.
The full write-up reports the final mAP50 of 67%.*
