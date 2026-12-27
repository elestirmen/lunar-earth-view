"""Haritaların izdüşümü ve renkleri: Dünya'ya bakan yüzün ortası merkezli, eşit uzaklıklı."""
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


BU = Path(__file__).resolve().parent
MAVI = LinearSegmentedColormap.from_list("mavi", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
MUR, SOL = "#1f1f1f", "#6b6b6b"


def izgara(n, r=102.0):
    """n x n görüntü noktasının enlem ve boylamı; merkez (0, 0), kenar r derece (eşit uzaklıklı)."""
    t = (np.arange(n) + .5) / n * 2 * r - r
    x, y = np.meshgrid(t, -t)
    c = np.hypot(x, y)
    s = np.radians(c)
    with np.errstate(all="ignore"):
        la = np.degrees(np.arcsin(np.clip(np.where(c > 0, y * np.sin(s) / c, 0), -1, 1)))
        lo = np.degrees(np.arctan2(np.where(c > 0, x * np.sin(s) / np.maximum(c, 1e-9), 0), np.cos(s)))
    return la, lo, c


def xy(la, lo):
    la, lo = math.radians(la), math.radians(lo)
    c = math.acos(max(-1, min(1, math.cos(la) * math.cos(lo))))
    k = math.degrees(c) / math.sin(c) if c > 1e-9 else 57.3
    return k * math.cos(la) * math.sin(lo), k * math.sin(la)
