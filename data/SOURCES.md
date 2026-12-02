# Data sources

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
