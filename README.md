# CSc 8830 Computer Vision: Module 4

**Exact human boundaries in color and thermal images**

Given a bounding box around a person, I find the exact pixel boundary of that person without
any deep learning or machine learning. Everything is fixed OpenCV and NumPy image processing
computed from the one image. For ordinary color photos (Part 1) I use a GrabCut graph cut that
starts from a body-shaped trimap. For false-color thermal images (Part 2) I turn the colors
back into a temperature index by inverting the camera's palette, then use Otsu's threshold and
a marker-controlled watershed. I compare both methods with Meta's SAM2 given exactly the same
box. The test set is 563 people: 423 in 170 Penn-Fudan street photos, which come with
hand-drawn masks, and 140 in 103 images from the Roboflow "Thermal Dogs and People" data set.

| Step | Script | What it does |
|---|---|---|
| 0 | [`fetch_data.py`](fetch_data.py) | Downloads the photos, thermal images and annotations and writes one box prompt per person to `data/prompts.json` (the data is already in the repo) |
| 1 | [`segment_rgb.py`](segment_rgb.py) | **Part 1.** Boundary of a person in a color photo: trimap from the box, GrabCut in Lab color, clean-up, every pixel of the outer contour |
| 2 | [`segment_thermal.py`](segment_thermal.py) | **Part 2.** Boundary of a person in a thermal image: palette inversion to a temperature index, Otsu inside the box, marker-controlled watershed, every pixel of the outer contour |
| 3 | [`sam2_reference.py`](sam2_reference.py) | SAM2 masks for the same boxes, for comparison only (the only deep-learning code; optional, needs PyTorch; its masks are already in `data/sam2/`) |
| 4 | [`validate.py`](validate.py) | Runs steps 1 and 2 on all 563 people and compares them with SAM2 and the hand-drawn masks. Also runs an ablation and numerical checks of the frequency-domain filters, and draws every figure |
| helper | [`seg_common.py`](seg_common.py) | Shared code: boxes, mask clean-up, exact boundary, metrics (IoU, Dice, boundary F-score, ASSD, HD95), drawing |
| helper | [`fourier_edges.py`](fourier_edges.py) | Edge and region filters applied in the frequency domain, used by `validate.py`. It can also be run on one image |

Each script starts with a README docstring that explains its method, inputs, options and outputs.
The theory and the parts solved by hand are in the PDF report.

## Repository layout

```
fetch_data.py  segment_rgb.py  segment_thermal.py  sam2_reference.py  validate.py
seg_common.py  fourier_edges.py
requirements.txt               numpy, opencv-python, matplotlib, scipy (everything except step 3)
requirements-sam2.txt          torch, ultralytics (step 3 only)
data/
  prompts.json                 one box per person (563), with split (dev/test), size and ground-truth reference
  SOURCES.md                   where the data came from
  rgb/images/                  170 Penn-Fudan photos (PNG)
  rgb/gt/                      hand-drawn instance masks (pixel value k = person k)
  thermal/images/              103 thermal images, 416 x 416, false color (JPG)
  sam2/rgb/, sam2/thermal/     SAM2 mask for every person (0 / 255 PNG)
  sam2/manifest.json           SAM2 model, versions and time per image
output/
  validation/                  results_rgb.csv, results_thermal.csv, summary.json, figures and charts
  validation/masks/            the classical mask for every person (rgb/, thermal/)
```

`output/` holds the results of my run, so you can review them without running anything. Every file in
`output/validation/` is written by `validate.py`.

## Setup

Python 3 (tested with Python 3.13).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run every command below from the repository root.

## Step 0: Data (already included)

```bash
python fetch_data.py               # about 55 MB from raw.githubusercontent.com; skips images already present
```

The script downloads the Penn-Fudan photos and masks and the thermal images that contain at least one
person. It writes `data/prompts.json`, with one box per person taken from each data set's own annotation.
The classical methods and SAM2 get exactly the same box. I tuned parameters on the dev images only
(FudanPed photos and the Roboflow train split). The test images (PennPed photos and the valid and test splits) were
run once. Sources are in [`data/SOURCES.md`](data/SOURCES.md).

## Step 1: Person boundary in a color photo (Part 1)

```bash
python segment_rgb.py --prompt FudanPed00001_p1
python segment_rgb.py --image data/rgb/images/FudanPed00001.png --box 159 181 301 430
python segment_rgb.py --image data/rgb/images/PennPed00011.png --box 91 61 235 343 \
    --fg 168 100 --fg 165 230 --fg 140 290 --bg 100 70
```

`--prompt` takes a person id from `data/prompts.json`. `--box x1 y1 x2 y2` works on any image.
`--fg x y` and `--bg x y` are optional clicks that force a pixel to person or background. The third
command shows a hard case: from the box alone the method finds only the shirt (IoU 0.33 against the
hand-drawn mask), and the three clicks add the shorts and the leg (IoU 0.61).

Each run writes `<name>_mask.png`, `<name>_overlay.jpg` and `<name>_contour.json` (every boundary pixel
as (x, y), plus area and perimeter) to `output/cli/` (change it with `--out`). For example, the first command prints:

```
FudanPed00001_p1: 344 ms, area 20065 px, perimeter 827 px, 722 boundary points in 1 contour(s) -> .../output/cli
```

![The four steps of the color method on a typical test person](output/validation/fig_rgb_steps.png)

## Step 2: Person boundary in a thermal image (Part 2)

```bash
python segment_thermal.py --prompt test_IMG_0043_2_p1
python segment_thermal.py --image data/thermal/images/test_IMG_0043_2.jpg --box 289 115 339 237
python segment_thermal.py --image YOUR_GREY_THERMAL.png --box X1 Y1 X2 Y2 --palette grey
```

The thermal images are false color: the camera paints each temperature with a color from a rainbow
("iron") palette. The script maps each pixel to the nearest point on that palette curve to get a
temperature index from 0 (cold) to 1 (hot). With `--palette grey` (or `auto` on a gray image) the gray
level is used directly, white = hot. The repo's thermal images are all false color, so the third command
is for a gray thermal image of your own. `--polarity seed` and `--fg` / `--bg` are also available (see the docstring).

Outputs are the same as step 1, plus `<name>_temperature.png`. The first command prints:

```
test_IMG_0043_2_p1: 67 ms, Otsu threshold 0.482 (person warmer than it), area 3117 px, perimeter 309 px -> .../output/cli
```

![The steps of the thermal method on a typical test person](output/validation/fig_thermal_steps.png)

![Colors found in the thermal images, the palette curve read from them, and one image converted to the temperature index](output/validation/fig_palette.png)

## Step 3: SAM2 reference masks (optional)

```bash
pip install -r requirements-sam2.txt
python sam2_reference.py --download        # SAM 2.1 Hiera-Large weights (449 MB) into models/ (not committed)
python sam2_reference.py                   # rewrites data/sam2/{rgb,thermal}/<person id>.png and manifest.json
```

SAM2 gets the same box as the classical methods and sees the image exactly as stored, so the thermal
images stay in false color. The masks used in the results below are already in `data/sam2/`, so
steps 1, 2 and 4 do not need PyTorch.

The committed masks took about 80 minutes on an x86-64 CPU (18 s per image). A rerun on an Apple M4 Pro CPU took
5 minutes. Different hardware and library versions give slightly different SAM2 masks. In that rerun, 556 of
the 563 masks matched the committed ones to IoU ≥ 0.99. With the rerun masks, `validate.py` gives the same Part 1
numbers to three decimals, and the thermal test IoU becomes 0.723 instead of 0.734. Most of that change comes
from one 20-pixel-tall person whose SAM2 mask shrank from 698 to 215 pixels.

## Step 4: Experimental evidence

```bash
python validate.py                  # full run, about 2.5 minutes on an Apple M4 Pro laptop
python validate.py --figures-only   # redraw the figures from the saved CSVs and summary.json
```

`python validate.py --quick` uses every 5th person (about 30 s) as a fast check. It writes to the same
`output/validation/` folder, so it replaces the full results there.

`results_rgb.csv` and `results_thermal.csv` have one row per person. In the column names, `c_sam2_*` is
classical vs SAM2, `c_gt_*` is classical vs the hand-drawn mask, `s_gt_*` is SAM2 vs the hand-drawn
mask, and `b_*` is the ablation baseline. `summary.json` holds the headline numbers below.

Metrics: **IoU** = intersection / union of the two masks. **BF** = boundary F-score: a boundary pixel
counts as matched if the other boundary is within 2 px. **ASSD** = mean distance between the two
boundaries. **HD95** = 95th percentile of those distances.

### Part 1: color photos (Penn-Fudan)

Held-out test images: 263 people in 96 PennPed photos.

| Comparison | IoU mean | IoU median | Dice | BF (2 px) | ASSD median | HD95 median | IoU > 0.8 |
|---|---|---|---|---|---|---|---|
| Classical vs hand-drawn truth | **0.619** | 0.635 | 0.747 | 0.452 | 9.8 px | 36.0 px | 19.0 % |
| SAM2 vs hand-drawn truth | **0.918** | 0.938 | 0.955 | 0.881 | 1.1 px | 3.0 px | 96.2 % |
| Classical vs SAM2 | 0.616 | 0.647 | 0.744 | 0.455 | 9.7 px | 34.7 px | 18.3 % |

On the 160 dev people the classical method scores IoU 0.674 against the truth (SAM2 0.916). Over all 423 people
the figures are 0.640 and 0.917. Against the truth the classical masks have precision 0.845 and recall
0.717 on the test people. Most of the error is missed body parts (a head, arm or leg whose colors match the
background), not background taken as person.

By person height (all 423, IoU vs truth, classical / SAM2): small (< 60 px, 7 people) 0.547 / 0.797,
medium (60-149 px, 22) 0.479 / 0.865, large (≥ 150 px, 394) 0.651 / 0.923.

![Penn-Fudan test people at the 95th, 75th, 50th, 25th and 8th percentile of agreement with SAM2](output/validation/fig_rgb_examples.png)

![IoU and boundary F-score per test person](output/validation/chart_rgb_agreement.png)

**Ablation** (263 test people): plain GrabCut from the box (no torso seed or corner hints, BGR color,
whole image instead of a crop) against the final method.

| Against | IoU, plain GrabCut | IoU, final | BF, plain | BF, final | Failures (IoU < 0.1), plain / final |
|---|---|---|---|---|---|
| Hand-drawn truth | 0.458 | 0.619 | 0.336 | 0.452 | 59 / 2 |
| SAM2 | 0.456 | 0.616 | 0.338 | 0.455 | 59 / 2 |

### Part 2: thermal images (Thermal Dogs and People)

There are no hand-drawn masks for these images, so the comparison is with SAM2 only.

| People | IoU mean | IoU median | Dice | BF (2 px) | ASSD median | HD95 median | IoU > 0.8 |
|---|---|---|---|---|---|---|---|
| Test (43 people, 30 images) | **0.734** | 0.717 | 0.843 | 0.644 | 2.6 px | 9.2 px | 20.9 % |
| Dev (97 people, 73 images) | 0.755 | 0.741 | 0.857 | 0.659 | 2.7 px | 10.8 px | 33.0 % |
| All 140 | 0.749 | 0.736 | 0.852 | 0.654 | 2.7 px | 10.6 px | 29.3 % |

By person height (all 140, IoU vs SAM2): small (< 60 px, 25 people) 0.696, medium (60-149 px, 67) 0.715,
large (≥ 150 px, 48) 0.824 (median 0.875).

**Ablation** (43 test people, vs SAM2): a plain hot-pixel threshold (Otsu over the whole crop, no watershed)
gives IoU 0.695 and BF 0.535. The final method gives IoU 0.734 and BF 0.644. Neither fails on any person.

![Thermal test people at five percentiles of agreement with SAM2](output/validation/fig_thermal_examples.png)

![IoU against SAM2 by person height in the thermal images](output/validation/chart_thermal_size.png)

### Run time

From the committed run (`summary.json`, `data/sam2/manifest.json`; SAM2 on an x86-64 CPU):

| | Color photos | Thermal images |
|---|---|---|
| Classical, median per person | 286 ms | 5.3 ms |
| SAM2 2.1 Hiera-Large, median per image (CPU) | 18.2 s | 18.1 s |

On an Apple M4 Pro the classical medians were 146 ms and 2.2 ms. Timings vary from machine to machine and run to run.

### Frequency-domain filter checks

`validate.py` (experiment 4) also runs the filters in [`fourier_edges.py`](fourier_edges.py) on four of the
images and the classical boundaries. Every number is in `summary.json` under `theory`.

| Check | Result |
|---|---|
| Sobel, applied in frequency vs `cv2.Sobel` | largest difference 1.1 × 10⁻¹² gray levels |
| 5-point Laplacian, applied in frequency vs `cv2.Laplacian` | largest difference 8.0 × 10⁻¹³ |
| Laplacian of Gaussian (closed form in frequency) vs SciPy `gaussian_laplace` | relative RMS difference 2.4 % (σ = 1), 1.6 % (σ = 2), 1.7 % (σ = 4) |
| LoG pass-band peak, formula vs numerical maximum | 0.2251 / 0.1125 / 0.0563 cycles per pixel, the same to 4 digits |
| Two textures with the same mean brightness | Gabor energy 99.5 % of pixels correct; brightness + Otsu 50.0 % |
| Fourier descriptors of the classical boundaries | median harmonics for an RMS error under 1 px: 19 (color, 422 boundaries), 8 (thermal, 140) |

![Spectrum, gradient, LoG, zero crossings and edges of a photo, all filtered in frequency](output/validation/fig_fourier_edges.png)

![Frequency response of derivative filters and of the LoG](output/validation/chart_transfer.png)

![The spectrum of an edge lies along the edge normal](output/validation/fig_edge_orientation.png)

![Texture regions found by Gabor energy](output/validation/fig_texture.png)

![A person's boundary rebuilt from 2, 8, 32 and 128 harmonics, and error against harmonics kept](output/validation/fig_descriptors.png)

## Data

* **Color:** Penn-Fudan Pedestrian Database (L. Wang, J. Shi, G. Song, I. Shen, ACCV 2007), 170 photos,
  423 annotated people with hand-drawn masks. Dev: 74 FudanPed photos (160 people). Test: 96 PennPed photos (263 people).
* **Thermal:** Roboflow "Thermal Dogs and People" (public domain), the data set linked in the assignment.
  Only images with people: 103 images, 140 people. Dev: train split (97 people). Test: valid and test splits (43 people).
