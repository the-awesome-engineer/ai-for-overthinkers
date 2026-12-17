import numpy as np


def conv2d(img, k):
    ("Slide the kernel over the image; " "each output is one dot product.")
    kh, kw = k.shape
    H, W = img.shape
    out = np.zeros((H - kh + 1, W - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (img[i : i + kh, j : j + kw] * k).sum()
    return out


def iou(a, b):  # boxes as (x0, y0, x1, y1)
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


IMG = np.array(
    [[0, 0, 0, 9, 9, 9]] * 6, dtype=float
)  # dark left half, bright right half
EDGE = np.array(
    [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=float
)  # responds to dark-to-bright, left to right
if __name__ == "__main__":
    print(conv2d(IMG, EDGE))
    print(round(iou((0, 0, 4, 4), (2, 2, 6, 6)), 3))
