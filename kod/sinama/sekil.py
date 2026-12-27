"""Fotoğrafların panoramaya dizilmesi (makalenin 2. şekli için)."""
import math
import sys
from pathlib import Path

BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU), str(BU.parent), str(BU.parent / "olcut")]
import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import karsilastir as C
import ufuk_cikar as U

MUR, SOL, TUR, MAV = "#1f1f1f", "#6b6b6b", "#eb6834", "#2370cd"
M = "237 m"


def ters(az, el, f, cx, cy, yon, egim, yatik):
    """Azimut ve yükseklik -> piksel (isinlar'ın tersi). Arkada kalan: nan."""
    r = math.pi / 180
    a, e = (az - yon) * r, el * r
    x, y, z = np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)
    c, s = math.cos(egim * r), math.sin(egim * r)
    y, z = y * c + z * s, -y * s + z * c
    with np.errstate(all="ignore"):
        u, v = np.where(y > .2, x / y, np.nan), np.where(y > .2, z / y, np.nan)
    c, s = math.cos(yatik * r), math.sin(yatik * r)
    return cx + f * (u * c - v * s), cy - f * (u * s + v * c)


def ic(ad, ar):
    im = np.asarray(Image.open(U.K / "kare" / f"{ad}.jpg").convert("RGB"), np.float32)
    h, w = im.shape[:2]
    q = ar[ad.split("-")[1]]
    return im, (q["aralik"] / 10 * C.F_MM, w / 2 + q["cx"], h / 2 + q["cy"])


def panorama(durak, R, ar, bas, son, alt, ust, olcek):
    W, H = int((son - bas) * olcek), int((ust - alt) * olcek)
    az, el = np.meshgrid(bas + (np.arange(W) + .5) / olcek, ust - (np.arange(H) + .5) / olcek)
    P, ag = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32) + 1e-6
    for a in R:
        if a["durak"] != durak:
            continue
        im, (f, cx, cy) = ic(a["kare"], ar)
        x, y = ters(az, el, f, cx, cy, *(float(a[f"{p}_{M}"]) for p in ("yon", "egim", "yatik")))
        h, w = im.shape[:2]
        k = np.isfinite(x) & (x > 80) & (x < w - 80) & (y > 80) & (y < h - 80)
        g = np.clip(np.minimum(np.minimum(x - 80, w - 80 - x), np.minimum(y - 80, h - 80 - y)) / 500, 0, 1)
        g = np.where(k, g, 0) ** 6 + np.where(k, 1e-5, 0)                          # merkeze yakın kare baskın
        for i in range(3):
            P[..., i] += np.nan_to_num(ndi.map_coordinates(im[..., i], [np.nan_to_num(y, nan=-9), np.nan_to_num(x, nan=-9)], order=1)) * g
        ag += g
    return np.clip(P / ag[..., None] * 1.12, 0, 255).astype(np.uint8), (ag > 1e-5)
