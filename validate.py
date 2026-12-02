"""
README
------
Purpose
    Runs the classical methods on every person in data/prompts.json, compares them with SAM2 (and,
    for the color photos, with hand-drawn ground truth), checks the frequency-domain filters numerically,
    and writes every number and figure that the web page and the report use.

    Experiment 1  RGB (Part 1). 423 people in 170 Penn-Fudan photos. segment_rgb.py vs SAM2, and both
                  vs the data set's hand-drawn masks. Metrics: IoU, Dice, boundary F-score at 2 px,
                  mean boundary distance (ASSD), 95th-percentile boundary distance (HD95).
    Experiment 2  Thermal (Part 2). 140 people in 103 thermal images. segment_thermal.py vs SAM2
                  (no hand-drawn masks exist), by person size.
    Experiment 3  Ablation: what each design step adds (plain GrabCut / plain hot-pixel threshold
                  vs the final methods), on the held-out test images.
    Experiment 4  Frequency-domain filters (Part 3). Sobel / Laplacian applied in frequency vs spatial
                  filtering, LoG formula vs a sampled LoG kernel, the LoG pass-band peak, Gabor texture
                  segmentation of a synthetic image, and Fourier descriptors of every human boundary
                  found in 1 and 2.
    Dev/test: parameters were tuned on the dev images only; the test images were run once.

Usage (from the repository root)
    python validate.py                  # about 2.5 minutes on an Apple M4 Pro laptop; uses the SAM2 masks in data/sam2
                                        # (included in the repo; sam2_reference.py makes them)
    python validate.py --quick          # every 5th person, for a fast check (replaces the full results in output/validation)
    python validate.py --figures-only   # redraw figures from saved results

Inputs   data/prompts.json, data/rgb, data/thermal, data/sam2 (SAM2 masks)
Outputs  output/validation/
    results_rgb.csv, results_thermal.csv   one row per person, all metrics and timings
    summary.json                           headline numbers used by the web app and the report
    masks/rgb/*.png, masks/thermal/*.png   the classical masks (used by the web app's browser)
    fig_*.png, chart_*.png                 figures (shown in README.md)

Requirements: numpy, opencv-python, matplotlib, scipy
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

import fourier_edges as FE
import seg_common as sc
import segment_rgb as R
import segment_thermal as T

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "output", "validation")
METRICS = ("iou", "dice", "precision", "recall", "bf", "assd", "hd95")
RGB_BASELINE = dict(margin=None, color_space="bgr", seed=None, corners=None)            # plain GrabCut from the box
TH_BASELINE = dict(threshold_region="crop", watershed=False)                              # "hot pixels in the box"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def load_img(rel):
    return cv2.imread(os.path.join(DATA, rel), cv2.IMREAD_COLOR)


def load_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 127


def sam2_mask(mod, pid):
    return load_mask(os.path.join(DATA, "sam2", mod, pid + ".png"))


def gt_mask(p):
    return cv2.imread(os.path.join(DATA, p["gt"]), cv2.IMREAD_GRAYSCALE) == p["gt_label"]


def classical_path(mod, pid):
    return os.path.join(OUT, "masks", mod, pid + ".png")


# ------------------------------------------------------------------ 
# experiments 1-3
# ------------------------------------------------------------------
def run_modality(mod, prompts, sam2_times):
    seg = R.segment_person if mod == "rgb" else T.segment_person
    base = RGB_BASELINE if mod == "rgb" else TH_BASELINE
    os.makedirs(os.path.join(OUT, "masks", mod), exist_ok=True)
    rows, cache = [], {}
    for i, p in enumerate(prompts, 1):
        img = cache.get(p["image"])
        if img is None:
            cache.clear(); img = cache[p["image"]] = load_img(p["image"])
        t0 = time.perf_counter()
        m = seg(img, p["box"])
        dt = 1000 * (time.perf_counter() - t0)
        cv2.imwrite(classical_path(mod, p["id"]), m.astype(np.uint8) * 255)
        s = sam2_mask(mod, p["id"])
        row = dict(id=p["id"], image=p["image"], split=p["split"], size=p["size"], height_px=p["height_px"],
                   box=" ".join(map(str, p["box"])), area_classical=int(m.sum()),
                   time_classical_ms=dt, time_sam2_s_image=sam2_times.get(p["image"], ""))
        refs = {}
        if s is not None:
            refs["sam2"] = s
            row["area_sam2"] = int(s.sum())
        if mod == "rgb":
            refs["gt"] = gt_mask(p)
        for name, ref in refs.items():
            for k, v in sc.metrics(m, ref).items():
                row[f"c_{name}_{k}"] = v
        if s is not None and mod == "rgb":
            for k, v in sc.metrics(s, refs["gt"]).items():
                row[f"s_gt_{k}"] = v
        if p["split"] == "test":                     # ablation on held-out images only
            mb = seg(img, p["box"], params=base)
            for name, ref in refs.items():
                row[f"b_{name}_iou"] = sc.metrics(mb, ref)["iou"]
                row[f"b_{name}_bf"] = sc.metrics(mb, ref)["bf"]
        if mod == "thermal":
            steps = {}
            T.segment_person(img, p["box"], steps=steps)
            row["person_warmer"] = int(steps["person_warmer"])
        rows.append(row)
        if i % 25 == 0 or i == len(prompts):
            print(f"[{mod}] {i}/{len(prompts)}  last: {p['id']}  IoU vs SAM2 "
                  f"{row.get('c_sam2_iou', float('nan')):.3f}" + (f"  vs GT {row['c_gt_iou']:.3f}" if mod == "rgb" else ""), flush=True)
    return rows


def stats(rows, prefix):
    vals = {k: np.array([float(r[f"{prefix}_{k}"]) for r in rows if r.get(f"{prefix}_{k}", "") != ""]) for k in METRICS}
    if not len(vals["iou"]):
        return None
    v = vals
    return dict(n=int(len(v["iou"])), iou_mean=float(v["iou"].mean()), iou_median=float(np.median(v["iou"])),
                iou_q25=float(np.percentile(v["iou"], 25)), iou_q75=float(np.percentile(v["iou"], 75)),
                dice_mean=float(v["dice"].mean()), precision_mean=float(v["precision"].mean()),
                recall_mean=float(v["recall"].mean()), bf_mean=float(v["bf"].mean()),
                bf_median=float(np.median(v["bf"])), assd_median=float(np.nanmedian(v["assd"])),
                hd95_median=float(np.nanmedian(v["hd95"])), pct_iou_over_80=float(100 * np.mean(v["iou"] > 0.8)))


def summarize(mod, rows):
    out = dict(n_people=len(rows), n_images=len({r["image"] for r in rows}))
    comps = [("classical_vs_sam2", "c_sam2")] + ([("classical_vs_gt", "c_gt"), ("sam2_vs_gt", "s_gt")] if mod == "rgb" else [])
    for split in ("dev", "test", "all"):
        rs = [r for r in rows if split == "all" or r["split"] == split]
        out[split] = {name: stats(rs, pre) for name, pre in comps}
        out[split]["n"] = len(rs)
    out["by_size"] = {}
    for size in ("small", "medium", "large"):
        rs = [r for r in rows if r["size"] == size]
        if rs:
            out["by_size"][size] = {name: stats(rs, pre) for name, pre in comps}
            out["by_size"][size]["n"] = len(rs)
    tc = [r["time_classical_ms"] for r in rows]
    ts = {r["image"]: float(r["time_sam2_s_image"]) for r in rows if r["time_sam2_s_image"] != ""}
    out["time_classical_ms_median"] = float(np.median(tc))
    out["time_classical_ms_mean"] = float(np.mean(tc))
    out["time_sam2_s_per_image_median"] = float(np.median(list(ts.values()))) if ts else None
    test = [r for r in rows if r["split"] == "test"]
    abl = []
    for name in ("sam2", "gt") if mod == "rgb" else ("sam2",):
        b = [r[f"b_{name}_iou"] for r in test if f"b_{name}_iou" in r]
        c = [r[f"c_{name}_iou"] for r in test if f"b_{name}_iou" in r]
        bb = [r[f"b_{name}_bf"] for r in test if f"b_{name}_iou" in r]
        cb = [r[f"c_{name}_bf"] for r in test if f"b_{name}_iou" in r]
        if b:
            abl.append(dict(reference=name, n=len(b), baseline_iou_mean=float(np.mean(b)), final_iou_mean=float(np.mean(c)),
                            baseline_bf_mean=float(np.mean(bb)), final_bf_mean=float(np.mean(cb)),
                            baseline_n_failed=int(np.sum(np.array(b) < 0.1)), final_n_failed=int(np.sum(np.array(c) < 0.1))))
    out["ablation"] = abl
    if mod == "thermal":
        out["n_person_cooler"] = int(sum(1 for r in rows if int(r["person_warmer"]) == 0))
    return out


# ------------------------------------------------------------------ 
# experiment 4: frequency-domain filter checks
# ------------------------------------------------------------------
def texture_image(n=192):
    """Synthetic test for region segmentation by frequency: a disc of vertical stripes inside a field
    of horizontal stripes, both with the same mean and contrast (brightness cannot separate them)."""
    x, y = np.mgrid[:n, :n].astype(float)
    inside = (x - n / 2) ** 2 + (y - n / 2) ** 2 < (n / 3.2) ** 2
    f = np.where(inside, 128 + 70 * np.sin(2 * np.pi * 0.14 * y), 128 + 70 * np.sin(2 * np.pi * 0.14 * x))
    f += np.random.default_rng(1).normal(0, 12, f.shape)
    return np.clip(f, 0, 255), inside


def theory_checks(rgb_rows, th_rows, prompts):
    out = {}
    # 1. exact frequency-domain versions of spatial filters, on real images
    imgs = [("rgb", "rgb/images/FudanPed00001.png"), ("rgb", "rgb/images/PennPed00011.png"),
            ("thermal", "thermal/images/test_IMG_0043_2.jpg"), ("thermal", "thermal/images/train_IMG_0094.jpg")]
    checks = []
    for mod, rel in imgs:
        img = load_img(rel)
        f = FE.to_gray(img) if mod == "rgb" else 255 * T.temperature_index(img).astype(np.float64)
        c = FE.spatial_checks(f)
        checks.append(dict(image=rel, shape=list(f.shape), **{k: v for k, v in c.items()}))
    out["filter_checks"] = checks
    out["max_diff_sobel"] = max(max(c["sobel_axis0"]["max_abs_diff"], c["sobel_axis1"]["max_abs_diff"]) for c in checks)
    out["max_diff_laplacian"] = max(c["laplacian5"]["max_abs_diff"] for c in checks)
    out["log_rel_rms"] = {s: max(c[f"log_sigma{s}"]["rel_rms"] for c in checks) for s in ("1", "2", "4")}
    # 2. LoG pass-band peak: numerical argmax vs 1/(sqrt 2 pi sigma)
    rho = np.linspace(0, 0.5, 100001)
    out["log_peaks"] = [dict(sigma=s, formula=FE.log_peak_frequency(s),
                             numeric=float(rho[np.argmax(rho ** 2 * np.exp(-2 * np.pi ** 2 * s ** 2 * rho ** 2))]),
                             period_px=1 / FE.log_peak_frequency(s)) for s in (1.0, 2.0, 4.0)]
    # 3. texture regions: Gabor energy vs Otsu on brightness
    f, truth = texture_image()
    e_v = FE.gabor_energy(f, 0.0, 0.14, 4.0, smooth=6.0)
    e_h = FE.gabor_energy(f, 0.14, 0.0, 4.0, smooth=6.0)
    seg_g = e_v > e_h
    seg_i, _, _ = FE.lowpass_regions(f, 1.0)
    acc = lambda s: float(max(np.mean(s == truth), np.mean(s != truth)))
    out["texture"] = dict(gabor_accuracy=acc(seg_g), intensity_accuracy=acc(seg_i),
                          gabor_iou=sc.metrics(seg_g, truth)["iou"], frequency=0.14)
    # 4. Fourier descriptors of the classical human boundaries
    desc = {}
    for mod, rows in (("rgb", rgb_rows), ("thermal", th_rows)):
        ns = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        errs, need1, need05, lens = [], [], [], []
        for r in rows:
            m = load_mask(classical_path(mod, r["id"]))
            cs = sc.boundary(m) if m is not None and m.any() else []
            if not cs or len(cs[0]) < 16:
                continue
            c = cs[0]
            lens.append(len(c))
            e = [FE.descriptor_error(c, min(n, len(c) // 2 - 1))[0] for n in ns]
            errs.append(e)
            Z = FE.fourier_descriptors(c)
            K = len(Z)
            # smallest n with RMS error (Parseval, eq. 20) below 1 px and 0.5 px
            pw = np.abs(Z) ** 2
            order = np.concatenate([[0], np.ravel(np.column_stack([np.arange(1, K // 2 + 1), K - np.arange(1, K // 2 + 1)]))])[:K]
            kept = np.cumsum(pw[order])
            tot = pw.sum()
            rms = lambda n: np.sqrt(max(tot - kept[min(2 * n, K - 1)], 0))
            need1.append(next(n for n in range(K // 2 + 1) if rms(n) < 1.0))
            need05.append(next(n for n in range(K // 2 + 1) if rms(n) < 0.5))
        errs = np.array(errs)
        desc[mod] = dict(n=len(lens), harmonics=ns, mean_err_median=np.median(errs, 0).tolist(),
                         mean_err_q25=np.percentile(errs, 25, 0).tolist(), mean_err_q75=np.percentile(errs, 75, 0).tolist(),
                         harmonics_for_1px_median=float(np.median(need1)), harmonics_for_05px_median=float(np.median(need05)),
                         boundary_points_median=float(np.median(lens)),
                         share_of_points_for_1px=float(np.median(np.array(need1) * 2 / np.array(lens))))
    out["descriptors"] = desc
    return out


# ------------------------------------------------------------------ 
# figures
# ------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlecolor": INK, "axes.titlesize": 11, "axes.facecolor": SURFACE,
                         "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def crop_of(img, box, frac=0.12):
    x1, y1, x2, y2 = sc.expand_box(box, img.shape, frac)
    return img[y1:y2 + 1, x1:x2 + 1]


def pick_by_quantile(rows, key, qs=(0.95, 0.75, 0.5, 0.25, 0.08)):
    rs = sorted([r for r in rows if r.get(key, "") != ""], key=lambda r: float(r[key]))
    out, used = [], set()
    for q in qs:
        i = min(len(rs) - 1, int(q * (len(rs) - 1)))
        while rs[i]["id"] in used and i > 0:
            i -= 1
        used.add(rs[i]["id"]); out.append(rs[i])
    return out, qs


def median_person(rows, key, size="large"):
    """The test person (of the given size) whose score is closest to the median: a typical case."""
    rs = [r for r in rows if r["split"] == "test" and r["size"] == size and r.get(key, "") != ""] or \
         [r for r in rows if r.get(key, "") != ""]
    med = np.median([float(r[key]) for r in rs])
    return min(rs, key=lambda r: abs(float(r[key]) - med))["id"]


def fig_examples(mod, rows, prompts):
    plt = _plt()
    by_id = {p["id"]: p for p in prompts}
    test = [r for r in rows if r["split"] == "test" and (mod == "rgb" or r["size"] != "small") and r.get("c_sam2_iou", "") != ""]
    if len(test) < 5:                         # only while SAM2 masks are still being produced
        test = [r for r in rows if r.get("c_sam2_iou", "") != ""]
    picks, qs = pick_by_quantile(test, "c_sam2_iou")
    cols = ["Classical (this work)", "SAM2", "Ground truth (hand-drawn)", "Classical vs SAM2"] if mod == "rgb" else \
           ["Thermal image (as recorded)", "Classical (this work)", "SAM2", "Classical vs SAM2"]
    fig, ax = plt.subplots(len(picks), 4, figsize=(11, 3.1 * len(picks)))
    for i, (r, q) in enumerate(zip(picks, qs)):
        p = by_id[r["id"]]
        img = load_img(p["image"])
        base = img if mod == "rgb" else T.temperature_bgr(T.temperature_index(img))
        m = load_mask(classical_path(mod, r["id"]))
        s = sam2_mask(mod, r["id"])
        panels = []
        a = sc.draw_outline(base.copy(), m, sc.BGR["classical"], 2)
        b = sc.draw_outline(base.copy(), s, sc.BGR["sam2"], 2)
        if mod == "rgb":
            g = sc.draw_outline(base.copy(), gt_mask(p), sc.BGR["gt"], 2)
            panels = [a, b, g]
        else:
            panels = [img.copy(), a, b]
        panels.append(sc.disagreement(base, m, s))
        for j, pn in enumerate(panels):
            ax[i, j].imshow(rgb(crop_of(pn, p["box"])), interpolation="nearest" if mod == "thermal" else "antialiased")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            for sp in ax[i, j].spines.values():
                sp.set_visible(False)
            if i == 0:
                ax[i, j].set_title(cols[j], fontsize=10)
        lab = f"{int(q * 100)}th percentile\nIoU vs SAM2 {float(r['c_sam2_iou']):.2f}"
        if mod == "rgb":
            lab += f"\nvs truth: classical {float(r['c_gt_iou']):.2f}, SAM2 {float(r['s_gt_iou']):.2f}"
        ax[i, 0].set_ylabel(lab, fontsize=9, color=INK2, rotation=0, ha="right", va="center", labelpad=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig_{mod}_examples.png"), dpi=110)
    plt.close(fig)


def fig_rgb_steps(prompts, pid):
    plt = _plt()
    p = next(q for q in prompts["rgb"] if q["id"] == pid)
    img = load_img(p["image"])
    steps = {}
    R.segment_person(img, p["box"], steps=steps)
    x1, y1, x2, y2 = steps["crop"]
    tri = R.trimap_image(steps["trimap"])
    gc = steps["grabcut"][y1:y2 + 1, x1:x2 + 1]
    fin = sc.draw_outline(img.copy(), steps["mask"], sc.BGR["classical"], 2)[y1:y2 + 1, x1:x2 + 1]
    boxed = sc.draw_box(img.copy(), p["box"], (255, 255, 255), 2)[y1:y2 + 1, x1:x2 + 1]
    fig, ax = plt.subplots(1, 4, figsize=(11, 4.4), layout="constrained")
    for a, im, t in zip(ax, [rgb(boxed), tri, gc, rgb(fin)],
                        ["1. Box prompt and working crop", "2. Trimap: background / probable\nbackground / probable person / person",
                         "3. GrabCut graph cut (Lab color)", "4. Clean-up and exact boundary"]):
        a.imshow(im, cmap="gray", vmin=0, vmax=255 if im.dtype == np.uint8 else 1)
        a.set_title(t, fontsize=9.5); a.axis("off")
    fig.savefig(os.path.join(OUT, "fig_rgb_steps.png"), dpi=120, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def fig_thermal_steps(prompts, pid):
    plt = _plt()
    p = next(q for q in prompts["thermal"] if q["id"] == pid)
    img = load_img(p["image"])
    steps = {}
    T.segment_person(img, p["box"], steps=steps)
    x1, y1, x2, y2 = sc.expand_box(p["box"], img.shape, 0.5)
    tb = T.temperature_bgr(steps["temperature"])
    mk = (0.5 * tb).astype(np.uint8)
    mk[steps["sure_bg"]] = (60, 60, 60)
    mk[steps["sure_fg"]] = (235, 235, 235)
    region = tb.copy(); region[~steps["region"]] = (0.35 * region[~steps["region"]]).astype(np.uint8)
    fin = sc.draw_outline(tb.copy(), steps["mask"], sc.BGR["classical"], 2)
    panels = [sc.draw_box(img.copy(), p["box"], (255, 255, 255), 1), tb, region, mk, fin]
    titles = ["1. False-color thermal\nimage and box", "2. Temperature index\n(palette inverted)",
              f"3. Otsu threshold {steps['threshold']:.2f}\ninside the box",
              "4. Watershed markers\n(person / background)", "5. Watershed boundary"]
    fig, ax = plt.subplots(1, 5, figsize=(12, 5.4), layout="constrained")
    for a, im, t in zip(ax, panels, titles):
        a.imshow(rgb(im[y1:y2 + 1, x1:x2 + 1]), interpolation="nearest")
        a.set_title(t, fontsize=9.5); a.axis("off")
    fig.savefig(os.path.join(OUT, "fig_thermal_steps.png"), dpi=120, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def fig_palette(prompts):
    """Hue/value histogram of all thermal pixels with the palette curve, the palette bar, one inversion."""
    plt = _plt()
    from scipy.ndimage import gaussian_filter
    imgs = sorted({p["image"] for p in prompts["thermal"]})
    px = np.concatenate([load_img(r).reshape(-1, 3)[::5] for r in imgs])
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    Hh = np.zeros((180, 256))
    sat = hsv[:, 1] > 120
    np.add.at(Hh, (hsv[sat, 0], hsv[sat, 2]), 1)
    fig = plt.figure(figsize=(12, 4.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[6, 1], width_ratios=[1.25, 1, 1])
    a = fig.add_subplot(gs[:, 0])
    a.imshow(np.log1p(gaussian_filter(Hh, 0.7)), aspect="auto", origin="upper", cmap="Greys", extent=[0, 255, 179, 0])
    hs = np.array(T.PALETTE_HSV)
    a.plot(hs[:-1, 2], hs[:-1, 0], "-o", color=ORANGE, lw=2, ms=5, mec=SURFACE)
    a.set_xlabel("value (brightness), saturated pixels"); a.set_ylabel("hue (OpenCV units, 0-179)")
    a.set_title("Colors in the thermal images (log count)\nand the palette curve read off the ridge", fontsize=10)
    img = load_img("thermal/images/train_IMG_0094.jpg")
    b = fig.add_subplot(gs[0, 1]); b.imshow(rgb(img)); b.set_title("False color, as recorded", fontsize=10); b.axis("off")
    c = fig.add_subplot(gs[0, 2]); c.imshow(T.temperature_index(img), cmap="gray", vmin=0, vmax=1)
    c.set_title("Temperature index (white = hot)", fontsize=10); c.axis("off")
    bar = fig.add_subplot(gs[1, 1:])
    bar.imshow(rgb(T.palette_color(np.linspace(0, 1, 512))[None].repeat(18, 0)), aspect="auto", extent=[0, 1, 0, 1])
    bar.set_yticks([]); bar.set_xlabel("palette position = temperature index (0 cold, 1 hot)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_palette.png"), dpi=120, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def chart_rgb_agreement(rows):
    plt = _plt()
    test = [r for r in rows if r["split"] == "test"]
    groups = [("Classical vs SAM2", "c_sam2", BLUE), ("Classical vs ground truth", "c_gt", BLUE), ("SAM2 vs ground truth", "s_gt", ORANGE)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, met, lab in ((axs[0], "iou", "IoU (region overlap)"), (axs[1], "bf", "boundary F-score at 2 px")):
        for k, (name, pre, col) in enumerate(groups):
            v = np.array([float(r[f"{pre}_{met}"]) for r in test if r.get(f"{pre}_{met}", "") != ""])
            y = len(groups) - 1 - k + rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(v, y, s=9, color=col, alpha=0.35, linewidths=0)
            med = np.median(v)
            ax.plot([med, med], [len(groups) - 1 - k - 0.3, len(groups) - 1 - k + 0.3], color=INK, lw=2.2)
            ax.text(med, len(groups) - 1 - k + 0.36, f"median {med:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.set_xlim(0, 1.02); ax.set_xlabel(lab)
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(len(groups))); axs[0].set_yticklabels([g[0] for g in groups][::-1]); axs[0].set_ylim(-0.6, len(groups) - 0.2)
    fig.suptitle(f"Penn-Fudan test images: {len(test)} people, one dot each", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "chart_rgb_agreement.png"), dpi=150)
    plt.close(fig)


def chart_thermal_size(rows):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for split, mk in (("dev", "o"), ("test", "s")):
        rs = [r for r in rows if r["split"] == split and r.get("c_sam2_iou", "") != ""]
        ax.scatter([float(r["height_px"]) for r in rs], [float(r["c_sam2_iou"]) for r in rs], s=22, marker=mk,
                   color=BLUE if split == "dev" else SURFACE, edgecolors=BLUE, linewidths=1.2, alpha=0.8,
                   label=f"{split} ({len(rs)})")
    for lo, hi, name in ((0, 60, "small"), (60, 150, "medium"), (150, 1000, "large")):
        v = [float(r["c_sam2_iou"]) for r in rows if lo <= float(r["height_px"]) < hi and r.get("c_sam2_iou", "") != ""]
        if v:
            x0, x1 = max(lo, 14), min(hi, 420)
            ax.plot([x0, x1], [np.median(v)] * 2, color=ORANGE, lw=2.5)
            ax.text(np.sqrt(x0 * x1), 0.06, f"{name} (n = {len(v)})\nmedian {np.median(v):.2f}", ha="center", color=INK2, fontsize=8.5)
    for x in (60, 150):
        ax.axvline(x, color=AXIS, lw=1, ls="--")
    ax.set_xscale("log"); ax.set_xlim(14, 420); ax.set_ylim(0, 1.05)
    import matplotlib.ticker as mt
    ax.xaxis.set_major_locator(mt.FixedLocator([20, 40, 60, 100, 150, 250, 400]))
    ax.xaxis.set_major_formatter(mt.FixedFormatter(["20", "40", "60", "100", "150", "250", "400"]))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel("person height in the image (pixels, log scale; images are 416 px)")
    ax.set_ylabel("IoU, classical vs SAM2")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.plot([], [], color=ORANGE, lw=2.5, label="median per size")
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "chart_thermal_size.png"), dpi=150)
    plt.close(fig)


def chart_transfer():
    plt = _plt()
    u = np.linspace(0, 0.5, 501)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.7))
    a = axs[0]
    a.plot(u, 2 * np.pi * u, color=INK2, lw=1.5, ls="--", label="ideal derivative |j2πu|")
    a.plot(u, 2 * np.abs(np.sin(np.pi * u)), color=BLUE, lw=2, label="backward difference 2|sin(πu)|")
    a.plot(u, np.abs(np.sin(2 * np.pi * u)), color=ORANGE, lw=2, label="central difference |sin(2πu)|")
    a.plot(u, 8 * np.abs(np.sin(2 * np.pi * u)) / 4, color=AQUA, lw=2, label="Sobel |H(0, v)| / 4")
    a.set_title("Derivative filters are high-pass (|H| along one axis)", fontsize=10)
    b = axs[1]
    for s, c in ((1.0, BLUE), (2.0, ORANGE), (4.0, AQUA)):
        H = 4 * np.pi ** 2 * u ** 2 * np.exp(-2 * np.pi ** 2 * s ** 2 * u ** 2)
        pk = FE.log_peak_frequency(s)
        b.plot(u, H / H.max(), color=c, lw=2, label=f"LoG, σ = {s:g} px: peak 1/(√2πσ) = {pk:.3f}")
        b.plot([pk], [1], "o", color=c, ms=6, mec=SURFACE, mew=1.5)
    b.plot(u, np.exp(-2 * np.pi ** 2 * 4 * u ** 2), color=MUTED, lw=1.5, ls=":", label="Gaussian low-pass, σ = 2")
    b.set_title("LoG is band-pass: σ chooses the edge scale (|H| / max)", fontsize=10)
    b.set_ylim(0, 1.5)
    for ax in axs:
        ax.set_xlabel("frequency (cycles / pixel)"); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "chart_transfer.png"), dpi=150)
    plt.close(fig)


def fig_fourier_edges(prompts, pid):
    plt = _plt()
    p = next(q for q in prompts["rgb"] if q["id"] == pid)
    img = load_img(p["image"])
    f = FE.to_gray(img)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(f))))
    _, _, mag, _ = FE.gradient(f, 2.0)
    lg = FE.laplacian_of_gaussian(f, 2.0)
    zc = FE.zero_crossings(lg)
    edges, _ = FE.fourier_edges(img, 2.0)
    fig, ax = plt.subplots(1, 5, figsize=(15, 3.8), layout="constrained")
    ims = [(spec, "gray", "log |F(u, v)| (centered)"), (np.sqrt(mag), "gray", "|∇(G∗f)| via j2πu·e^(−2π²σ²ρ²)"),
           (lg, "RdBu_r", "LoG via −4π²ρ²·e^(−2π²σ²ρ²)"), (~zc, "gray", "LoG zero crossings"),
           (~edges, "gray", "Gradient edges (thinned)")]
    for a, (im, cm, t) in zip(ax, ims):
        if cm == "RdBu_r":
            lim = np.percentile(np.abs(im), 99)
            a.imshow(im, cmap=cm, vmin=-lim, vmax=lim)
        else:
            a.imshow(im, cmap=cm)
        a.set_title(t, fontsize=9.5); a.axis("off")
    fig.savefig(os.path.join(OUT, "fig_fourier_edges.png"), dpi=120, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def fig_edge_orientation():
    """Eq. 12: an edge's spectrum lies on the line along the edge normal."""
    plt = _plt()
    n = 256
    x, y = np.mgrid[:n, :n].astype(float)
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.0), layout="constrained")
    for k, th in enumerate((0, 30)):
        t = np.deg2rad(th)
        # edge with normal (cos t, sin t) in (row, column) coordinates, inside a smooth window
        f = np.clip(0.5 + ((x - n / 2) * np.cos(t) + (y - n / 2) * np.sin(t)), 0, 1)   # anti-aliased step
        w = np.outer(np.hanning(n), np.hanning(n))
        spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(f * w))))
        ax[2 * k].imshow(f, cmap="gray"); ax[2 * k].set_title(f"Edge, normal at {th}°", fontsize=9.5)
        ax[2 * k + 1].imshow(spec, cmap="gray"); ax[2 * k + 1].set_title("log |F|: a line along the normal", fontsize=9.5)
    for a in ax:
        a.axis("off")
    fig.savefig(os.path.join(OUT, "fig_edge_orientation.png"), dpi=120, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def fig_texture(summary_texture):
    plt = _plt()
    f, truth = texture_image()
    e_v = FE.gabor_energy(f, 0.0, 0.14, 4.0, smooth=6.0)
    e_h = FE.gabor_energy(f, 0.14, 0.0, 4.0, smooth=6.0)
    seg_i, _, _ = FE.lowpass_regions(f, 1.0)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(f - f.mean()))))
    fig, ax = plt.subplots(1, 5, figsize=(14, 3.4), layout="constrained")
    items = [(f, "Two textures, same mean brightness"), (spec, "log |F|: two pairs of peaks"),
             (seg_i, f"Brightness + Otsu: {100 * summary_texture['intensity_accuracy']:.0f}% correct"),
             (e_v - e_h, "Gabor energy: band (0, 0.14)\nminus band (0.14, 0)"),
             (e_v > e_h, f"Gabor regions: {100 * summary_texture['gabor_accuracy']:.1f}% correct")]
    for a, (im, t) in zip(ax, items):
        a.imshow(im, cmap="RdBu_r" if "difference" in t else "gray")
        a.set_title(t, fontsize=9.5); a.axis("off")
    cs, _ = cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = cs[0][:, 0, :]
    ax[4].plot(c[:, 0], c[:, 1], color=ORANGE, lw=1.2)
    fig.savefig(os.path.join(OUT, "fig_texture.png"), dpi=120, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def fig_descriptors(prompts, desc, pid):
    plt = _plt()
    p = next(q for q in prompts["rgb"] if q["id"] == pid)
    img = load_img(p["image"])
    m = load_mask(classical_path("rgb", p["id"]))
    c = sc.boundary(m)[0]
    Z = FE.fourier_descriptors(c)
    fig = plt.figure(figsize=(13, 4.4), layout="constrained")
    gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 0.1, 2.6])
    x1, y1, x2, y2 = sc.expand_box(p["box"], img.shape, 0.08)
    for k, n0 in enumerate((2, 8, 32, 128)):
        a = fig.add_subplot(gs[0, k])
        a.imshow(rgb(img[y1:y2 + 1, x1:x2 + 1]), alpha=0.55)
        rec = FE.reconstruct(Z, n0)
        a.plot(c[:, 0] - x1, c[:, 1] - y1, color=INK, lw=0.6)
        a.plot(np.r_[rec[:, 0], rec[0, 0]] - x1, np.r_[rec[:, 1], rec[0, 1]] - y1, color=BLUE, lw=1.6)
        e = FE.descriptor_error(c, n0)[0]
        a.set_title(f"|n| ≤ {n0}\nmean error {e:.1f} px", fontsize=9.5); a.axis("off")
    a = fig.add_subplot(gs[0, 5])
    for mod, col, lab in (("rgb", BLUE, "RGB people"), ("thermal", ORANGE, "thermal people")):
        d = desc[mod]
        h = np.array(d["harmonics"])
        a.fill_between(h, d["mean_err_q25"], d["mean_err_q75"], color=col, alpha=0.15, lw=0)
        a.plot(h, d["mean_err_median"], "-o", color=col, lw=2, ms=5, mec=SURFACE, label=f"{lab} (median, {d['n']})")
    a.axhline(1, color=INK2, lw=1, ls="--"); a.text(1.1, 1.08, "1 px", color=INK2, fontsize=8.5)
    a.set_xscale("log", base=2); a.set_yscale("log")
    a.set_xlabel("harmonics kept, |n| ≤ n₀"); a.set_ylabel("mean boundary error (px)")
    a.set_title("Error vs harmonics kept, all people", fontsize=10)
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True); a.legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.savefig(os.path.join(OUT, "fig_descriptors.png"), dpi=120, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def all_figures(rgb_rows, th_rows, prompts, summary):
    rgb_pid = median_person(rgb_rows, "c_gt_iou")
    th_pid = median_person(th_rows, "c_sam2_iou")
    summary.setdefault("figures", {}).update(rgb_example=rgb_pid, thermal_example=th_pid)
    fig_rgb_steps(prompts, rgb_pid); fig_thermal_steps(prompts, th_pid); fig_palette(prompts)
    fig_examples("rgb", rgb_rows, prompts["rgb"]); fig_examples("thermal", th_rows, prompts["thermal"])
    chart_rgb_agreement(rgb_rows); chart_thermal_size(th_rows)
    chart_transfer(); fig_fourier_edges(prompts, rgb_pid); fig_edge_orientation()
    fig_texture(summary["theory"]["texture"]); fig_descriptors(prompts, summary["theory"]["descriptors"], rgb_pid)


# ------------------------------------------------------------------ 
# main
# ------------------------------------------------------------------
def write_csv(rows, path):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


def read_csv(path):
    return [{k: (v if v == "" or k in ("id", "image", "split", "size", "box") else float(v)) for k, v in r.items()}
            for r in csv.DictReader(open(path))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quick", action="store_true", help="every 5th person only")
    ap.add_argument("--figures-only", action="store_true", help="redraw figures from saved results")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    prompts = json.load(open(os.path.join(DATA, "prompts.json")))
    if a.figures_only:
        rgb_rows, th_rows = read_csv(os.path.join(OUT, "results_rgb.csv")), read_csv(os.path.join(OUT, "results_thermal.csv"))
        summary = json.load(open(os.path.join(OUT, "summary.json")))
        all_figures(rgb_rows, th_rows, prompts, summary); print("figures redrawn"); return
    man_p = os.path.join(DATA, "sam2", "manifest.json")
    manifest = json.load(open(man_p)) if os.path.exists(man_p) else {"images": {}}
    times = {k: v["seconds"] for k, v in manifest["images"].items()}
    sel = (lambda ps: ps[::5]) if a.quick else (lambda ps: ps)
    t0 = time.time()
    rgb_rows = run_modality("rgb", sel(prompts["rgb"]), times)
    th_rows = run_modality("thermal", sel(prompts["thermal"]), times)
    write_csv(rgb_rows, os.path.join(OUT, "results_rgb.csv"))
    write_csv(th_rows, os.path.join(OUT, "results_thermal.csv"))
    summary = dict(
        rgb=summarize("rgb", rgb_rows), thermal=summarize("thermal", th_rows),
        sam2={k: manifest.get(k) for k in ("model", "implementation", "torch", "device", "prompt")},
        params=dict(rgb=R.PARAMS, thermal=T.PARAMS), quick=a.quick,
    )
    summary["theory"] = theory_checks(rgb_rows, th_rows, prompts)
    all_figures(rgb_rows, th_rows, prompts, summary)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    r, t = summary["rgb"]["test"], summary["thermal"]["test"]
    print(f"\nRGB test ({r['n']} people): IoU classical vs SAM2 {r['classical_vs_sam2']['iou_mean']:.3f}, "
          f"classical vs truth {r['classical_vs_gt']['iou_mean']:.3f}, SAM2 vs truth {r['sam2_vs_gt']['iou_mean']:.3f}")
    print(f"Thermal test ({t['n']} people): IoU classical vs SAM2 {t['classical_vs_sam2']['iou_mean']:.3f}")
    print(f"Sobel / Laplacian in frequency vs spatial: {summary['theory']['max_diff_sobel']:.1e} / "
          f"{summary['theory']['max_diff_laplacian']:.1e};  {time.time() - t0:.0f} s;  results in {OUT}")


if __name__ == "__main__":
    main()
