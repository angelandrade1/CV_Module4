"""
README
------
Purpose
    Finds the exact boundary of a person in a thermal (long-wave infrared) image, given a bounding
    box around that person (the same prompt SAM2 receives). No deep learning and no machine
    learning: every threshold is computed from the one image.

Method (OpenCV + NumPy)
    1. Temperature index  Thermal cameras export a false-color picture: each temperature is
                          painted with a color from a palette (here a rainbow / "iron" palette:
                          black, blue, teal, green, yellow, red, white). The palette is a curve
                          through color space, so each pixel is mapped to the nearest point on
                          that curve; its position along the curve, 0 (coldest) to 1 (hottest), is
                          the temperature index. The curve's 13 anchor colors were read off the
                          hue/value histogram of the data set (figure fig_palette.png). A gray
                          image is used as it is (white = hot).
    2. Smooth             Gaussian, sigma 2 px (sensor noise).
    3. Threshold          Otsu's threshold of the temperature index inside the box (not over a wider
                          area: a sun-heated path next to the person would pull it down). The warm
                          side is the person. Option --polarity seed instead takes the side that
                          holds the torso (an ellipse in the box's center column, 35% down), for
                          scenes where people can be cooler than hot ground; on the dev images it
                          was worse, because the torso ellipse misses people cut off by the frame.
    4. Person region      the connected component(s) on the person's side of the threshold that
                          make up the person (largest inside the box, plus large pieces).
    5. Watershed          marker-controlled watershed (cv2.watershed) on the temperature image:
                          person marker = the region eroded by 1 px, background marker = outside
                          the box and more than 3 px from the region. The boundary settles on the
                          strongest temperature edge in the 4 px band between them.
    6. Clean-up           open/close with a 3x3 disc, keep the person component(s), fill small holes.
    7. Boundary           every pixel of the outer contour (cv2.findContours, CHAIN_APPROX_NONE).
    Parameters were chosen on the "dev" images only and then frozen; see validate.py.

Usage (from the repository root)
    python segment_thermal.py --prompt test_IMG_0043_2_p1
    python segment_thermal.py --image data/thermal/images/test_IMG_0043_2.jpg --box 289 115 339 237 --out output/cli
    python segment_thermal.py --image YOUR_GREY_THERMAL.png --box X1 Y1 X2 Y2 --palette grey
        (for a gray-scale thermal image of your own, white = hot; the repo's thermal images are all false-color)

Inputs   a thermal image (pseudo-color or gray) and a box x1 y1 x2 y2 (pixels, 0-based, inclusive);
         optional --fg / --bg clicks (x y); --polarity warm|seed.
Outputs  (in --out, default output/cli)
         <name>_mask.png, <name>_overlay.jpg (on the temperature index), <name>_temperature.png,
         <name>_contour.json; prints run time, area and perimeter

Requirements: numpy, opencv-python
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

import seg_common as sc

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = dict(
    margin=0.5,               # working crop = box grown by this fraction on every side
    sigma=2.0,                # Gaussian smoothing of the temperature index (pixels)
    seed=(0.35, 0.10, 0.06),  # torso ellipse, as in segment_rgb.py
    fg_erode=1,               # watershed person marker = region eroded by this radius
    bg_dilate=3,              # watershed background marker = farther than this from the region
    smooth=1,
    hole_frac=0.002,
    click_radius=3,
    threshold_region="box",   # ablation switches: "crop" = Otsu over the whole working crop
    polarity="warm",          # "warm": the warmer side is the person; "seed": the side holding the torso
    watershed=True,           # False = stop after the threshold (no boundary refinement)
)

# Palette anchors, cold -> hot, in OpenCV HSV units (H 0-179, S, V 0-255), read off the ridge of the
# hue/value histogram of all thermal images (validate.py draws it: fig_palette.png).
PALETTE_HSV = [(120, 255, 0), (120, 255, 65), (115, 255, 135), (110, 255, 230), (100, 255, 162),
               (90, 255, 118), (75, 255, 130), (60, 255, 146), (45, 255, 187), (30, 255, 246),
               (15, 255, 255), (0, 255, 255), (0, 0, 255)]
PALETTE_BGR = cv2.cvtColor(np.array(PALETTE_HSV, np.uint8).reshape(-1, 1, 3),
                           cv2.COLOR_HSV2BGR).reshape(-1, 3).astype(np.float64)
LEVELS = 64          # look-up table resolution per color channel (64^3 entries)
_LUT = {}


def _project(colors, anchors=PALETTE_BGR):
    """Nearest point on the palette polyline for each color (N x 3, BGR).
    Returns the position along the curve (0..1, by arc length) and the distance to it."""
    seg = np.diff(anchors, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    best = np.full(len(colors), np.inf)
    pos = np.zeros(len(colors))
    for i, d in enumerate(seg):
        u = np.clip(((colors - anchors[i]) @ d) / (d @ d), 0.0, 1.0)
        dist = np.linalg.norm(colors - (anchors[i] + u[:, None] * d), axis=1)
        better = dist < best
        best[better] = dist[better]
        pos[better] = (cum[i] + u[better] * seg_len[i]) / cum[-1]
    return pos, best


def _lut():
    if "t" not in _LUT:
        g = (np.arange(LEVELS) + 0.5) * 256 / LEVELS
        grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        pos, dist = _project(grid)
        _LUT["t"] = pos.reshape((LEVELS,) * 3).astype(np.float32)
        _LUT["d"] = dist.reshape((LEVELS,) * 3).astype(np.float32)
    return _LUT["t"], _LUT["d"]


def palette_color(t):
    """Forward palette: temperature index (array, 0..1) -> BGR uint8, by arc length along the anchors.
    The inverse of temperature_index; used for the color bar and the synthetic tests."""
    seg_len = np.linalg.norm(np.diff(PALETTE_BGR, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)]) / seg_len.sum()
    t = np.clip(np.asarray(t, np.float64), 0, 1)
    out = np.stack([np.interp(t, cum, PALETTE_BGR[:, c]) for c in range(3)], -1)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def is_grey(img):
    return img.ndim == 2 or float(np.abs(img[..., 0].astype(int) - img[..., 2]).mean()) < 4.0


def temperature_index(img, palette="auto", return_distance=False):
    """Temperature index in [0, 1] (1 = hottest) from a pseudo-color or gray thermal image."""
    if palette == "grey" or (palette == "auto" and is_grey(img)):
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t = g.astype(np.float32) / 255.0
        return (t, np.zeros_like(t)) if return_distance else t
    lt, ld = _lut()
    q = (img.astype(np.int32) * LEVELS) // 256
    t = lt[q[..., 0], q[..., 1], q[..., 2]]
    return (t, ld[q[..., 0], q[..., 1], q[..., 2]]) if return_distance else t


def otsu_threshold(values):
    """Otsu's threshold of values in [0, 1] (256-bin histogram, OpenCV)."""
    v8 = np.clip(np.round(values * 255), 0, 255).astype(np.uint8).reshape(-1, 1)
    th, _ = cv2.threshold(v8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th / 255.0


def segment_person(img, box, fg_points=(), bg_points=(), params=None, steps=None, palette="auto"):
    """Person mask (bool, image size) for one box prompt in a thermal image.
    Arguments as in segment_rgb.segment_person; steps receives the intermediate images."""
    from segment_rgb import torso_seed
    p = {**PARAMS, **(params or {})}
    H, W = img.shape[:2]
    box = sc.clip_box(box, img.shape)
    t_full = temperature_index(img, palette)
    cx1, cy1, cx2, cy2 = crop = sc.expand_box(box, img.shape, p["margin"])
    tc = t_full[cy1:cy2 + 1, cx1:cx2 + 1].astype(np.float32)
    if p["sigma"] > 0:
        tc = cv2.GaussianBlur(tc, (0, 0), p["sigma"])
    lbox = [box[0] - cx1, box[1] - cy1, box[2] - cx1, box[3] - cy1]
    bx1, by1, bx2, by2 = lbox
    inside = np.zeros(tc.shape, bool)
    inside[by1:by2 + 1, bx1:bx2 + 1] = True
    core = torso_seed(tc.shape, lbox, p["seed"])
    fgc = np.zeros(tc.shape, np.uint8)
    bgc = np.zeros(tc.shape, np.uint8)
    for pts, canvas in ((fg_points, fgc), (bg_points, bgc)):
        for x, y in pts:
            cv2.circle(canvas, (int(x) - cx1, int(y) - cy1), p["click_radius"], 1, -1)
    fgc, bgc = fgc > 0, bgc > 0
    seed = core | fgc

    # 3. Otsu inside the box; the torso decides which side is the person
    thr = otsu_threshold(tc[inside] if p["threshold_region"] == "box" else tc)
    warm = bool(np.median(tc[seed]) > thr) if p["polarity"] == "seed" else True
    side = (tc > thr) if warm else (tc <= thr)
    region = side & inside & ~bgc
    # 4. person component(s)
    region = sc.keep_person_component(region, lbox) | (fgc & inside)
    # 5. marker-controlled watershed on the temperature index
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    sure_fg = (cv2.erode(region.astype(np.uint8), k(p["fg_erode"])) > 0) | fgc
    sure_bg = (cv2.dilate(region.astype(np.uint8), k(p["bg_dilate"])) == 0) | ~inside | bgc
    sure_bg &= ~sure_fg
    markers = np.zeros(tc.shape, np.int32)
    markers[sure_bg] = 1
    markers[sure_fg] = 2
    if region.any() and p["watershed"]:
        t8 = np.clip(tc * 255, 0, 255).astype(np.uint8)
        cv2.watershed(cv2.cvtColor(t8, cv2.COLOR_GRAY2BGR), markers)
        ws = markers == 2
    else:
        ws = region
    # 6. clean-up
    mask = np.zeros((H, W), bool)
    mask[cy1:cy2 + 1, cx1:cx2 + 1] = ws
    mask = sc.smooth_mask(mask, p["smooth"])
    mask = sc.keep_person_component(mask, box)
    mask = sc.fill_small_holes(mask, p["hole_frac"])
    if steps is not None:
        full = lambda a: _paste(a, (H, W), crop)
        steps.update(crop=crop, box=box, temperature=t_full, threshold=float(thr), person_warmer=bool(warm),
                     region=full(region), sure_fg=full(sure_fg), sure_bg=full(sure_bg & ~sure_fg), mask=mask)
    return mask


def _paste(a, shape, crop):
    out = np.zeros(shape, a.dtype)
    x1, y1, x2, y2 = crop
    out[y1:y2 + 1, x1:x2 + 1] = a
    return out


def temperature_bgr(t):
    g = np.clip(t * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser(description="Classical (no ML) human boundary in a thermal image")
    ap.add_argument("--image")
    ap.add_argument("--box", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--prompt", help="person id from data/prompts.json (sets --image and --box)")
    ap.add_argument("--fg", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    ap.add_argument("--bg", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    ap.add_argument("--polarity", choices=["warm", "seed"], default="warm",
                    help="warm: the warmer side of the threshold is the person; seed: the side holding the torso")
    ap.add_argument("--palette", choices=["auto", "iron", "grey"], default="auto",
                    help="auto: gray images are used directly, color images are mapped through the palette")
    ap.add_argument("--out", default=os.path.join(HERE, "output", "cli"))
    a = ap.parse_args()
    if a.prompt:
        pr = next(p for p in json.load(open(os.path.join(HERE, "data", "prompts.json")))["thermal"] if p["id"] == a.prompt)
        a.image, a.box = os.path.join(HERE, "data", pr["image"]), pr["box"]
    if not a.image or a.box is None:
        ap.error("give --image and --box, or --prompt")
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if img is None:
        ap.error(f"cannot read {a.image}")
    t0 = time.perf_counter()
    steps = {}
    mask = segment_person(img, a.box, a.fg, a.bg, params=dict(polarity=a.polarity), steps=steps, palette=a.palette)
    dt = time.perf_counter() - t0
    name = a.prompt or os.path.splitext(os.path.basename(a.image))[0]
    os.makedirs(a.out, exist_ok=True)
    tb = temperature_bgr(steps["temperature"])
    cv2.imwrite(os.path.join(a.out, f"{name}_temperature.png"), tb)
    cv2.imwrite(os.path.join(a.out, f"{name}_mask.png"), mask.astype(np.uint8) * 255)
    ov = sc.draw_outline(tb.copy(), mask, sc.BGR["classical"], 2)
    sc.draw_box(ov, steps["box"])
    cv2.imwrite(os.path.join(a.out, f"{name}_overlay.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cs = sc.boundary(mask)
    info = dict(box=steps["box"], area_px=int(mask.sum()), threshold=steps["threshold"],
                person_warmer=steps["person_warmer"],
                perimeter_px=float(sum(cv2.arcLength(c.reshape(-1, 1, 2), True) for c in cs)),
                contours=[c.tolist() for c in cs])
    json.dump(info, open(os.path.join(a.out, f"{name}_contour.json"), "w"))
    print(f"{name}: {dt * 1000:.0f} ms, Otsu threshold {steps['threshold']:.3f} "
          f"(person {'warmer' if steps['person_warmer'] else 'cooler'} than it), area {info['area_px']} px, "
          f"perimeter {info['perimeter_px']:.0f} px -> {a.out}")


if __name__ == "__main__":
    main()
