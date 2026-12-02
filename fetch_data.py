"""
README
------
Purpose
    Builds the data set used by every Module 4 script: color (RGB) photos of people with
    hand-drawn ground-truth masks, thermal images of people, and one bounding-box prompt per
    person. The SAME box is given to the classical methods (segment_rgb.py, segment_thermal.py)
    and to SAM2 (sam2_reference.py), so the comparison is like for like.

    RGB      Penn-Fudan Pedestrian Database (Wang, Shi, Song, Shen, ACCV 2007): 170 street
             photos, 423 annotated people (the data set's own description says 345), each with a
             hand-drawn pixel mask and a bounding box.
             Downloaded from a GitHub mirror of the original zip.
    Thermal  Roboflow "Thermal Dogs and People" (the data set the assignment links to; public
             domain): 103 thermal images that contain people, 140 person boxes. The images are
             pseudo-colored (a rainbow / iron palette), 416 x 416. No masks exist for them.

    Split    Parameters were tuned on the "dev" images only and reported on the held-out "test"
             images. RGB: FudanPed (dev, 74 images) / PennPed (test, 96 images).
             Thermal: Roboflow train split (dev) / valid + test splits (test).

Usage
    python fetch_data.py

Inputs   none (network: raw.githubusercontent.com)
Outputs  data/rgb/images/*.png        Penn-Fudan photos
         data/rgb/gt/*_mask.png       instance masks (0 = background, k = person k)
         data/thermal/images/*.jpg    thermal images (file names shortened)
         data/prompts.json            one entry per person: image, box [x1, y1, x2, y2] (0-based,
                                      inclusive), split, size, ground-truth reference (RGB only)
         data/SOURCES.md              where the data came from

Requirements: numpy, opencv-python
"""
import json
import os
import re
import urllib.parse
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
PF_URL = "https://raw.githubusercontent.com/swallan/PennFudanPed/master/"
TH_URL = "https://raw.githubusercontent.com/Faiz-Hussain650/IMAGE-PROCESSING-/main/"
PF_NAMES = [f"FudanPed{i:05d}" for i in range(1, 75)] + [f"PennPed{i:05d}" for i in range(1, 97)]


def get(url, path=None):
    if path and os.path.exists(path):
        return open(path, "rb").read()
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").write(data)
    return data


def size_class(h):
    """Person height in pixels -> size bin used in the results."""
    return "small" if h < 60 else ("medium" if h < 150 else "large")


def penn_fudan():
    prompts = []
    box_re = re.compile(r"Bounding box for object (\d+).*:\s*\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)")
    for name in PF_NAMES:
        img_p = os.path.join(DATA, "rgb", "images", name + ".png")
        gt_p = os.path.join(DATA, "rgb", "gt", name + "_mask.png")
        get(PF_URL + f"PNGImages/{name}.png", img_p)
        get(PF_URL + f"PedMasks/{name}_mask.png", gt_p)
        ann = get(PF_URL + f"Annotation/{name}.txt").decode("latin-1")
        gt = cv2.imread(gt_p, cv2.IMREAD_GRAYSCALE)
        H, W = gt.shape
        for k, x1, y1, x2, y2 in box_re.findall(ann):
            k = int(k)
            # annotation uses 1-based pixel coordinates ("Top left pixel co-ordinates : (1, 1)")
            box = [max(0, int(x1) - 1), max(0, int(y1) - 1), min(W - 1, int(x2) - 1), min(H - 1, int(y2) - 1)]
            if not (gt == k).any():
                continue
            prompts.append(dict(id=f"{name}_p{k}", image=f"rgb/images/{name}.png", box=box,
                                gt=f"rgb/gt/{name}_mask.png", gt_label=k,
                                split="dev" if name.startswith("Fudan") else "test",
                                height_px=box[3] - box[1] + 1, size=size_class(box[3] - box[1] + 1),
                                source="Penn-Fudan"))
        print(f"{name}: {sum(p['image'].endswith(name + '.png') for p in prompts)} people")
    return prompts


def thermal():
    prompts = []
    for split in ("train", "valid", "test"):
        ann = json.loads(get(TH_URL + f"{split}/_annotations.createml.json"))
        for entry in ann:
            people = [a for a in entry["annotations"] if a["label"] == "person"]
            if not people:
                continue
            src = re.sub(r"_jpg\.rf\..*$", "", entry["image"]).replace(" ", "_")   # e.g. IMG_0043_2
            short = f"{split}_{src}"
            img_p = os.path.join(DATA, "thermal", "images", short + ".jpg")
            get(TH_URL + f"{split}/" + urllib.parse.quote(entry["image"]), img_p)
            H, W = cv2.imread(img_p).shape[:2]
            for k, a in enumerate(people, 1):
                c = a["coordinates"]          # CreateML: center x, y and width, height
                box = [int(round(max(0, c["x"] - c["width"] / 2))), int(round(max(0, c["y"] - c["height"] / 2))),
                       int(round(min(W - 1, c["x"] + c["width"] / 2))), int(round(min(H - 1, c["y"] + c["height"] / 2)))]
                prompts.append(dict(id=f"{short}_p{k}", image=f"thermal/images/{short}.jpg", box=box,
                                    split="dev" if split == "train" else "test",
                                    height_px=box[3] - box[1] + 1, size=size_class(box[3] - box[1] + 1),
                                    source="Thermal Dogs and People"))
        print(f"thermal {split}: done")
    return prompts


SOURCES = """# Data sources

## RGB: Penn-Fudan Pedestrian Database
L. Wang, J. Shi, G. Song, I. Shen, "Object Detection Combining Recognition and Segmentation", ACCV 2007.
Original: https://www.cis.upenn.edu/~jshi/ped_html/ . Downloaded from the GitHub mirror
https://github.com/swallan/PennFudanPed (same files as the original zip).
170 images, 345 people, hand-drawn instance masks (PedMasks) and bounding boxes (Annotation).

## Thermal: Thermal Dogs and People (Roboflow)
Roboflow public data set by Joseph Nelson, the one linked in the assignment
(https://blog.roboflow.com/thermal-infrared-dataset-computer-vision/), released into the public domain.
Downloaded from the GitHub copy https://github.com/Faiz-Hussain650/IMAGE-PROCESSING- (416 x 416 export).
Only images that contain at least one person are used: 103 images, 140 person boxes.
The images are pseudo-colored with a rainbow ("iron") palette; there are no pixel masks.

## Prompts
prompts.json holds one bounding box per person, taken from each data set's own annotation.
The classical methods and SAM2 receive exactly the same box.
"""


def main():
    os.makedirs(DATA, exist_ok=True)
    rgb, th = penn_fudan(), thermal()
    json.dump(dict(rgb=rgb, thermal=th), open(os.path.join(DATA, "prompts.json"), "w"), indent=1)
    open(os.path.join(DATA, "SOURCES.md"), "w").write(SOURCES)
    for name, p in (("RGB", rgb), ("thermal", th)):
        print(f"{name}: {len({q['image'] for q in p})} images, {len(p)} people "
              f"(dev {sum(q['split'] == 'dev' for q in p)}, test {sum(q['split'] == 'test' for q in p)})")


if __name__ == "__main__":
    main()
