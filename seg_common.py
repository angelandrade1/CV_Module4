"""
README
------
Purpose
    Code shared by segment_rgb.py, segment_thermal.py, validate.py and the web app:
      * box prompts           clip / expand a [x1, y1, x2, y2] box, crop with a margin
      * mask clean-up         keep the person's connected component, fill small holes, smooth
      * exact boundary        the outer contour(s) of a mask, every boundary pixel (no polygon
                              simplification), via OpenCV findContours with CHAIN_APPROX_NONE
      * comparison metrics    IoU, Dice, precision / recall, boundary F-score at a pixel tolerance,
                              mean symmetric boundary distance (ASSD) and 95th-percentile Hausdorff
      * drawing               outlines with a light halo, for figures and the live demo
    Nothing here is learned: every operation is fixed image processing (OpenCV + NumPy).

Usage
    import seg_common as sc
    m = sc.metrics(pred_mask, reference_mask, tol=2)
    contours = sc.boundary(pred_mask)

Inputs / outputs: NumPy arrays (masks are bool, H x W; boxes are [x1, y1, x2, y2], 0-based, inclusive).
Requirements: numpy, opencv-python
"""
import cv2
import numpy as np

HEX = {"classical": "#2a78d6", "sam2": "#eb6834", "gt": "#1baf7a"}
BGR = {k: tuple(int(v[i:i + 2], 16) for i in (5, 3, 1)) for k, v in HEX.items()}


# ------------------------------------------------------------------
# boxes
# ------------------------------------------------------------------
def clip_box(box, shape):
    H, W = shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, x2 = sorted((min(max(x1, 0), W - 1), min(max(x2, 0), W - 1)))
    y1, y2 = sorted((min(max(y1, 0), H - 1), min(max(y2, 0), H - 1)))
    return [x1, y1, x2, y2]


def expand_box(box, shape, frac):
    """Grow a box by `frac` of its width/height on every side, clipped to the image."""
    x1, y1, x2, y2 = box
    dx, dy = frac * (x2 - x1 + 1), frac * (y2 - y1 + 1)
    return clip_box([x1 - dx, y1 - dy, x2 + dx, y2 + dy], shape)


def box_mask(box, shape):
    m = np.zeros(shape[:2], bool)
    x1, y1, x2, y2 = box
    m[y1:y2 + 1, x1:x2 + 1] = True
    return m


# ------------------------------------------------------------------
# mask clean-up
# ------------------------------------------------------------------
def keep_person_component(mask, box):
    """Keep the connected component(s) that make up the person: the largest component inside the
    box, plus any other component at least 20% of its size (an arm or leg cut off by a gap).
    Components whose area lies mostly outside the box are dropped."""
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    inside = box_mask(box, mask.shape)
    areas = np.array([np.count_nonzero((lab == i) & inside) for i in range(n)])
    areas[0] = 0
    best = areas.max()
    keep = [i for i in range(1, n) if areas[i] >= 0.2 * best and areas[i] >= 0.5 * stats[i, cv2.CC_STAT_AREA]]
    return np.isin(lab, keep)


def fill_small_holes(mask, max_frac=0.002):
    """Fill background holes smaller than max_frac of the image area (sensor noise, texture).
    Large holes, such as the gap between an arm and the torso, are real background and stay."""
    inv = (~mask).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = mask.copy()
    H, W = mask.shape
    limit = max_frac * H * W
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        touches_edge = x == 0 or y == 0 or x + w == W or y + h == H
        if not touches_edge and a <= limit:
            out[lab == i] = True
    return out


def smooth_mask(mask, radius):
    """Morphological open then close with a disc: removes 1-2 px spurs and notches."""
    if radius <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m.astype(bool)


# ------------------------------------------------------------------
# boundary
# ------------------------------------------------------------------
def boundary(mask):
    """Exact outer boundary: list of (N, 2) int arrays of (x, y) pixel coordinates, longest first."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return sorted((c[:, 0, :] for c in cs), key=len, reverse=True)


def boundary_map(mask):
    """Boundary pixels of a mask: mask pixels with at least one 4-neighbor outside the mask."""
    m = mask.astype(np.uint8)
    if not m.any():
        return np.zeros(mask.shape, bool)
    er = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (m - er).astype(bool)


def _dist_to(b):
    """Distance from every pixel to the nearest True pixel of b (exact Euclidean)."""
    if not b.any():
        return np.full(b.shape, np.inf)
    return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


# ------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------
def metrics(pred, ref, tol=2.0):
    """Region and boundary agreement between a predicted mask and a reference mask.

    iou, dice           region overlap (1 = identical)
    precision, recall   share of predicted pixels inside the reference / of reference pixels found
    bf                  boundary F-score: a boundary pixel counts as matched if the other boundary
                        is within `tol` pixels (Martin et al. 2004; DAVIS 'F' measure)
    assd                mean symmetric boundary distance, pixels
    hd95                95th percentile of the symmetric boundary distances, pixels
    """
    pred, ref = pred.astype(bool), ref.astype(bool)
    inter, union = np.count_nonzero(pred & ref), np.count_nonzero(pred | ref)
    sp, sr = np.count_nonzero(pred), np.count_nonzero(ref)
    bp, br = boundary_map(pred), boundary_map(ref)
    if not bp.any() or not br.any():
        return dict(iou=float(inter / union) if union else 1.0, dice=0.0, precision=0.0, recall=0.0,
                    bf=0.0, assd=float("nan"), hd95=float("nan"))
    d_pr = _dist_to(br)[bp]          # predicted boundary -> reference boundary
    d_rp = _dist_to(bp)[br]
    bprec, brec = float(np.mean(d_pr <= tol)), float(np.mean(d_rp <= tol))
    both = np.concatenate([d_pr, d_rp])
    return dict(iou=inter / union, dice=2 * inter / (sp + sr), precision=inter / sp if sp else 0.0,
                recall=inter / sr if sr else 0.0,
                bf=2 * bprec * brec / (bprec + brec) if bprec + brec else 0.0,
                assd=float(both.mean()), hd95=float(np.percentile(both, 95)))


# ------------------------------------------------------------------
# drawing
# ------------------------------------------------------------------
def draw_outline(img, mask, color, thickness=2, halo=True):
    """Draw a mask's boundary on img (BGR, in place) with a thin light halo for contrast."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if halo:
        cv2.drawContours(img, cs, -1, (255, 255, 255), thickness + 2, cv2.LINE_AA)
    cv2.drawContours(img, cs, -1, color, thickness, cv2.LINE_AA)
    return img


def tint(img, mask, color, alpha=0.35):
    out = img.copy()
    out[mask] = ((1 - alpha) * out[mask] + alpha * np.array(color)).astype(np.uint8)
    return out


def draw_box(img, box, color=(255, 255, 255), thickness=1):
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), thickness + 2)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    return img


def disagreement(img_gray_bgr, pred, ref):
    """Agreement map: both = light gray, only classical = blue, only reference = orange."""
    out = (0.55 * img_gray_bgr).astype(np.uint8)
    out[pred & ref] = (225, 225, 225)
    out[pred & ~ref] = BGR["classical"]
    out[~pred & ref] = BGR["sam2"]
    return out
