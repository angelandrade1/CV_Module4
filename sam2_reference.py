"""
README
------
Purpose
    Runs Meta's Segment Anything Model 2 (SAM 2.1, a deep network) on every person in
    data/prompts.json, prompted with the SAME bounding box that the classical methods receive.
    These masks are the comparison the assignment asks for. SAM2 is NOT part of the classical
    solution: segment_rgb.py and segment_thermal.py use no learned model of any kind.

    Model      SAM 2.1 Hiera-Large (default), Meta's released weights, run through the Ultralytics
               implementation (the weights are downloaded from the Ultralytics GitHub release).
    Prompt     one box per person, [x1, y1, x2, y2]; all people in an image share one image encoding.
    Input      the image exactly as stored (thermal images stay pseudo-colored, as SAM2 sees them).

Usage
    pip install -r requirements-sam2.txt            # torch + ultralytics (large; optional)
    python sam2_reference.py --download             # fetch weights into models/ (not committed)
    python sam2_reference.py                        # all people: ~80 min on a 2-core x86 CPU, 
                                                    # ~5 min on an Apple M4 Pro CPU, ~2 min on a GPU
    python sam2_reference.py --download --model sam2.1_t.pt          # another model needs its own download
    python sam2_reference.py --model sam2.1_t.pt --modality thermal  # overwrites the committed thermal masks
    python sam2_reference.py --missing-only         # resume an interrupted run

Inputs   data/prompts.json, data/rgb/images, data/thermal/images, models/<model>.pt
Outputs  data/sam2/rgb/<person id>.png, data/sam2/thermal/<person id>.png   (0 / 255 masks)
         data/sam2/manifest.json                    model, device, versions, time per image

Requirements: torch, ultralytics (only for this script)
"""
import argparse
import json
import os
import platform
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODELS = os.path.join(HERE, "models")
RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
_CACHE = {}


def weights_path(name):
    """models/<name>, or a copy found via the SAM2_WEIGHTS_DIR environment variable."""
    for d in (os.environ.get("SAM2_WEIGHTS_DIR"), MODELS):
        if d and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return None


def download(name):
    os.makedirs(MODELS, exist_ok=True)
    dest = os.path.join(MODELS, name)
    if not os.path.exists(dest):
        print(f"downloading {RELEASE + name} ...")
        urllib.request.urlretrieve(RELEASE + name, dest + ".part")
        os.replace(dest + ".part", dest)
    return dest


def available(name="sam2.1_b.pt"):
    """True if torch + ultralytics import and the weights are present (used by the web app)."""
    try:
        import torch  # noqa: F401
        import ultralytics  # noqa: F401
    except Exception:
        return False
    return weights_path(name) is not None


def load(name):
    if name not in _CACHE:
        from ultralytics import SAM
        path = weights_path(name)
        if path is None:
            raise FileNotFoundError(f"{name} not found in {MODELS}; run: python sam2_reference.py --download")
        _CACHE[name] = SAM(path)
    return _CACHE[name]


def segment(image_bgr, boxes, model="sam2.1_l.pt"):
    """SAM2 masks for a list of [x1, y1, x2, y2] boxes -> list of bool arrays (image size)."""
    m = load(model)
    r = m(image_bgr, bboxes=[list(map(float, b)) for b in boxes], verbose=False)
    masks = r[0].masks.data.cpu().numpy().astype(bool)
    return [masks[i] for i in range(len(boxes))]


def main():
    ap = argparse.ArgumentParser(description="SAM2 reference masks for every prompt")
    ap.add_argument("--model", default="sam2.1_l.pt", help="sam2.1_t.pt, sam2.1_s.pt, sam2.1_b.pt or sam2.1_l.pt")
    ap.add_argument("--modality", choices=["rgb", "thermal", "all"], default="all")
    ap.add_argument("--download", action="store_true", help="download the weights and exit")
    ap.add_argument("--missing-only", action="store_true", help="skip people whose mask already exists")
    a = ap.parse_args()
    if a.download:
        print(download(a.model)); return

    import torch
    import ultralytics
    prompts = json.load(open(os.path.join(DATA, "prompts.json")))
    man_p = os.path.join(DATA, "sam2", "manifest.json")
    manifest = json.load(open(man_p)) if os.path.exists(man_p) else {"images": {}}
    manifest.update(model=a.model.replace(".pt", ""), implementation=f"ultralytics {ultralytics.__version__}",
                    torch=torch.__version__, device="cuda" if torch.cuda.is_available() else "cpu",
                    cpu=platform.processor() or platform.machine(), prompt="one bounding box per person")
    mods = ["rgb", "thermal"] if a.modality == "all" else [a.modality]
    for mod in mods:
        out_dir = os.path.join(DATA, "sam2", mod)
        os.makedirs(out_dir, exist_ok=True)
        by_image = {}
        for p in prompts[mod]:
            by_image.setdefault(p["image"], []).append(p)
        for i, (img_rel, ps) in enumerate(sorted(by_image.items()), 1):
            outs = [os.path.join(out_dir, p["id"] + ".png") for p in ps]
            if a.missing_only and all(os.path.exists(o) for o in outs):
                continue
            img = cv2.imread(os.path.join(DATA, img_rel), cv2.IMREAD_COLOR)
            t0 = time.perf_counter()
            masks = segment(img, [p["box"] for p in ps], a.model)
            dt = time.perf_counter() - t0
            for o, m in zip(outs, masks):
                cv2.imwrite(o, (m * 255).astype(np.uint8))
            manifest["images"][img_rel] = dict(people=len(ps), seconds=round(dt, 3))
            print(f"[{mod} {i}/{len(by_image)}] {img_rel}: {len(ps)} people, {dt:.1f} s", flush=True)
            if i % 10 == 0:
                json.dump(manifest, open(man_p, "w"), indent=1)
    json.dump(manifest, open(man_p, "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
