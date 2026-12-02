"""
README
------
Purpose
    Finds the exact boundary of a person in an ordinary color (RGB) photo, given a bounding box
    around that person (the same prompt SAM2 receives). No deep learning and no machine learning:
    nothing is trained and no model is loaded; every quantity is computed from the one image.

Method (all OpenCV)
    1. Crop       the box grown by 50% on each side, so the background colors are local.
    2. Trimap     outside the box = background (certain); inside = "probably person";
                  a small ellipse on the torso (center column, 35% down the box) = person (certain);
                  the two top corners of the box (30% of the width, 18% of the height) = "probably
                  background" (a head is narrower than the shoulders).
    3. Graph cut  cv2.grabCut (Rother, Kolmogorov, Blake 2004): per-image color mixtures for
                  person and background (CIE Lab color), and a min-cut that trades color fit
                  against a boundary cost that is low across strong color edges; 5 iterations.
                  The color mixtures are re-estimated from this image only, so nothing is learned
                  across images.
    4. Clean-up   open/close with a 3x3 disc, keep the person's connected component(s), fill
                  background holes smaller than 0.2% of the image.
    5. Boundary   every pixel of the outer contour (cv2.findContours, CHAIN_APPROX_NONE).
    Parameters were chosen on the "dev" images only (FudanPed) and then frozen; see validate.py.

Usage (from the repository root)
    python segment_rgb.py --image data/rgb/images/FudanPed00001.png --box 159 181 301 430
    python segment_rgb.py --prompt FudanPed00001_p1           # same person; box from data/prompts.json
    python segment_rgb.py --image data/rgb/images/PennPed00011.png --box 91 61 235 343 \
        --fg 168 100 --fg 165 230 --fg 140 290 --bg 100 70 --out output/cli
        (a hard case: the box alone finds only the shirt; clicks on the face, shorts and leg add the shorts and leg)

Inputs   a color image (JPG / PNG) and a box x1 y1 x2 y2 (pixels, 0-based, inclusive);
         optional --fg / --bg clicks (x y) that force a pixel to person / background.
Outputs  (in --out, default output/cli)
         <name>_mask.png       person mask (255 = person)
         <name>_overlay.jpg    the photo with the boundary drawn
         <name>_contour.json   the boundary as a list of (x, y) pixels, plus area and perimeter
         prints the run time, area, perimeter and number of contour points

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
    margin=0.5,               # crop = box grown by this fraction on every side (None = whole image)
    color_space="lab",        # GrabCut color space ("lab" or "bgr")
    iterations=5,             # GrabCut iterations
    seed=(0.35, 0.10, 0.06),  # torso ellipse: center at 35% of box height; semi-axes 10% of height, 6% of width
    corners=(0.30, 0.18),     # "probably background" top corners: 30% of width x 18% of height
    smooth=1,                 # open/close radius (pixels)
    hole_frac=0.002,          # fill background holes smaller than this share of the image
    click_radius=4,           # radius of a --fg / --bg click (pixels)
)


def torso_seed(shape, box, seed):
    """Boolean ellipse on the torso: center column of the box, seed[0] of the way down."""
    cy, ry, rx = seed
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1 + 1, y2 - y1 + 1
    e = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(e, (int(x1 + bw / 2), int(y1 + cy * bh)), (max(1, int(rx * bw)), max(1, int(ry * bh))),
                0, 0, 360, 1, -1)
    return e > 0


def segment_person(img, box, fg_points=(), bg_points=(), params=None, steps=None):
    """Person mask (bool, image size) for one box prompt.

    img        H x W x 3 BGR uint8
    box        [x1, y1, x2, y2] pixel coordinates (0-based, inclusive)
    fg_points  optional (x, y) clicks that are certainly person; bg_points certainly background
    steps      optional dict; filled with the intermediate images (for figures and the web demo)
    """
    p = {**PARAMS, **(params or {})}
    H, W = img.shape[:2]
    box = sc.clip_box(box, img.shape)
    crop = sc.expand_box(box, img.shape, p["margin"]) if p["margin"] is not None else [0, 0, W - 1, H - 1]
    cx1, cy1, cx2, cy2 = crop
    patch = img[cy1:cy2 + 1, cx1:cx2 + 1]
    lbox = [box[0] - cx1, box[1] - cy1, box[2] - cx1, box[3] - cy1]     # box in crop coordinates
    bx1, by1, bx2, by2 = lbox
    bw, bh = bx2 - bx1 + 1, by2 - by1 + 1

    # trimap
    tri = np.full(patch.shape[:2], cv2.GC_BGD, np.uint8)
    tri[by1:by2 + 1, bx1:bx2 + 1] = cv2.GC_PR_FGD
    if p["corners"]:
        cw, ch = int(p["corners"][0] * bw), int(p["corners"][1] * bh)
        if cw > 0 and ch > 0:
            tri[by1:by1 + ch, bx1:bx1 + cw] = cv2.GC_PR_BGD
            tri[by1:by1 + ch, bx2 - cw + 1:bx2 + 1] = cv2.GC_PR_BGD
    if p["seed"]:
        tri[torso_seed(patch.shape, lbox, p["seed"])] = cv2.GC_FGD
    for pts, lab in ((fg_points, cv2.GC_FGD), (bg_points, cv2.GC_BGD)):
        for x, y in pts:
            cv2.circle(tri, (int(x) - cx1, int(y) - cy1), p["click_radius"], int(lab), -1)
    trimap = tri.copy()

    # graph cut (GrabCut). A fixed RNG seed makes the k-means start of the color mixtures repeatable.
    work = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB) if p["color_space"] == "lab" else patch
    cv2.setRNGSeed(0)
    cv2.grabCut(work, tri, None, np.zeros((1, 65)), np.zeros((1, 65)), p["iterations"], cv2.GC_INIT_WITH_MASK)
    raw = np.isin(tri, (cv2.GC_FGD, cv2.GC_PR_FGD))

    # clean-up (in full-image coordinates)
    mask = np.zeros((H, W), bool)
    mask[cy1:cy2 + 1, cx1:cx2 + 1] = raw
    raw_full = mask.copy()
    mask = sc.smooth_mask(mask, p["smooth"])
    mask = sc.keep_person_component(mask, box)
    mask = sc.fill_small_holes(mask, p["hole_frac"])
    if steps is not None:
        steps.update(crop=crop, box=box, trimap=trimap, grabcut=raw_full, mask=mask)
    return mask


def trimap_image(trimap):
    """Trimap as a picture: certain background black, probable background dark gray,
    probably person light gray, certain person white."""
    lut = {cv2.GC_BGD: 0, cv2.GC_PR_BGD: 70, cv2.GC_PR_FGD: 170, cv2.GC_FGD: 255}
    out = np.zeros(trimap.shape, np.uint8)
    for k, v in lut.items():
        out[trimap == k] = v
    return out


def save_outputs(img, mask, box, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, f"{name}_mask.png"), mask.astype(np.uint8) * 255)
    ov = sc.tint(img, mask, sc.BGR["classical"], 0.25)
    sc.draw_outline(ov, mask, sc.BGR["classical"], 2)
    sc.draw_box(ov, box)
    cv2.imwrite(os.path.join(out_dir, f"{name}_overlay.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cs = sc.boundary(mask)
    info = dict(box=box, area_px=int(mask.sum()),
                perimeter_px=float(sum(cv2.arcLength(c.reshape(-1, 1, 2), True) for c in cs)),
                n_contours=len(cs), contours=[c.tolist() for c in cs])
    json.dump(info, open(os.path.join(out_dir, f"{name}_contour.json"), "w"))
    return info


def main():
    ap = argparse.ArgumentParser(description="Classical (no ML) human boundary in a color image")
    ap.add_argument("--image")
    ap.add_argument("--box", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--prompt", help="person id from data/prompts.json (sets --image and --box)")
    ap.add_argument("--fg", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    ap.add_argument("--bg", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    ap.add_argument("--out", default=os.path.join(HERE, "output", "cli"))
    a = ap.parse_args()
    if a.prompt:
        pr = next(p for p in json.load(open(os.path.join(HERE, "data", "prompts.json")))["rgb"] if p["id"] == a.prompt)
        a.image, a.box = os.path.join(HERE, "data", pr["image"]), pr["box"]
    if not a.image or a.box is None:
        ap.error("give --image and --box, or --prompt")
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if img is None:
        ap.error(f"cannot read {a.image}")
    t0 = time.perf_counter()
    mask = segment_person(img, a.box, a.fg, a.bg)
    dt = time.perf_counter() - t0
    name = a.prompt or os.path.splitext(os.path.basename(a.image))[0]
    info = save_outputs(img, mask, sc.clip_box(a.box, img.shape), a.out, name)
    print(f"{name}: {dt * 1000:.0f} ms, area {info['area_px']} px, perimeter {info['perimeter_px']:.0f} px, "
          f"{sum(len(c) for c in info['contours'])} boundary points in {info['n_contours']} contour(s) -> {a.out}")


if __name__ == "__main__":
    main()
