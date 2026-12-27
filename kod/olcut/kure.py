"""Birleşik Ay yükseklik modeli (derecede 128 nokta, yaklaşık 237 m): 60° enlemlere kadar SLDEM2015, ötesinde LOLA kutup modelleri (240 m).
  python kod/olcut/kure.py   -> veri/kure128.npy (int16, 0,5 m)
Kaynak: https://imbrium.mit.edu/DATA/SLDEM2015/GLOBAL/FLOAT_IMG/ (SLDEM2015_128) ve https://imbrium.mit.edu/DATA/LOLA_GDR/POLAR/IMG/ (LDEM_60S_240M, LDEM_60N_240M)"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi

import tara as T

V = T.VERI


@njit(cache=True, parallel=True)
def ayikla(z, esik=400):
    """Sekiz komşusunun ortancasından 200 m'den (400 birim) çok ayrılan hücreleri ortancayla değiştirir (daha geniş pencere gerçek zirveleri de kırpar)."""
    n, m = z.shape
    o, say = z.copy(), 0
    for i in prange(n):
        v = np.empty(8, np.int32)
        for j in range(m):
            k = 0
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    if a or b:
                        v[k] = z[min(max(i + a, 0), n - 1), (j + b) % m]
                        k += 1
            s = np.sort(v)
            c = (s[3] + s[4]) // 2
            if abs(int(z[i, j]) - c) > esik:
                o[i, j] = c
                say += 1
    return o, say


def main():
    H = np.zeros((23040, 46080), np.int16)
    a = np.memmap(V / "SLDEM2015_128_FLOAT.IMG", "<f4", "r", shape=(15360, 46080))      # km, 60 K - 60 G, 0-360 D
    for b in range(0, 15360, 1920):
        H[3840 + b:3840 + b + 1920] = np.round(a[b:b + 1920] * 2000).astype(np.int16)
    for s, ad in ((1, "LDEM_60N_240M.IMG"), (-1, "LDEM_60S_240M.IMG")):
        p = np.fromfile(V / ad, "<i2").reshape(7760, 7760)
        i = np.arange(3840) if s > 0 else np.arange(23040 - 3840, 23040)
        la = 90 - (i + .5) / 128
        q = 2 * T.R * np.tan(math.pi / 4 - np.abs(la) * T.rad / 2) / 240.0
        lo = (np.arange(46080) + .5) / 128 * T.rad
        for b in range(0, 3840, 480):
            x, y = q[b:b + 480, None] * np.sin(lo), q[b:b + 480, None] * np.cos(lo) * (-s)
            H[i[b:b + 480]] = np.round(ndi.map_coordinates(p.astype(np.float32), [3879.5 - y, 3879.5 + x], order=1, mode="nearest")).astype(np.int16)
    H, n = ayikla(H)
    print("ayıklanan hücre", n, "en alçak / yüksek (m)", H.min() / 2, H.max() / 2)
    np.save(V / "kure128.npy", H)


def oku():
    return np.load(V / "kure128.npy").astype(np.float32) * .5



def uzak():
    """Derecede 64 noktalık ortalaması; ayrıntılı pencerenin dışında kalan uzak arazi için. Süreçler aynı dosyayı paylaşır."""
    y = V / "kure64.npy"
    if not y.exists():
        a = np.load(V / "kure128.npy", mmap_mode="r")
        b = np.empty((11520, 23040), np.float32)
        for i in range(0, 11520, 960):
            b[i:i + 960] = a[2 * i:2 * i + 1920].astype(np.float32).reshape(960, 2, 23040, 2).mean((1, 3)) * .5
        np.save(y, b)
    return np.load(y, mmap_mode="r")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
