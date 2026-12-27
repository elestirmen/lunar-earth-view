"""Sınırsız ölçüt: bütün kuşak için ölçüler. Tanım: RULES.md
  python kod/olcut/tablo.py [parca sayisi, denetim icin]   -> veri/olcut_tablo.npz
Her aday için saklanan: açıklık dağılımı (1° dilimler), d0 = 2..6 km için heybet ve boy, w = 8..12 için biçim, görünme payı, ortalama Dünya yüksekliği, ufuk uzaklığı."""
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "16")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from numba import njit, prange

import tara as T

R, rad, der = T.R, T.rad, T.der
YARI, N_ACI = 34, 69                                   # ortalama yönün iki yanında 34°, 1° aralık (Dünya ±10° + biçim penceresi 24°)
D0 = np.array([2e3, 3e3, 4e3, 5e3, 6e3])
WW = np.array([8.0, 9.0, 10.0, 11.0, 12.0])
AD = [f"aciklik_{i}" for i in range(12)] + [f"heybet_{i}" for i in range(2, 7)] + [f"boy_{i}" for i in range(2, 7)] + [f"bicim_{i}" for i in range(8, 13)] + ["gorunme", "dunya_yuk", "ufuk_km", "azimut"]


@njit(cache=True)
def kesit(W, Z, D, n, U, UK, A, B, j):
    """Bir yönün ufku, ufuk uzaklığı ve her d0 için heybet ile boy."""
    k = 0
    for i in range(n):
        if W[i] > W[k]:
            k = i
    U[j], UK[j] = W[k], D[k]
    for q in range(D0.shape[0]):
        A[j, q], B[j, q] = 0.0, 0.0
        if D[k] <= D0[q]:
            continue
        m, alt, ust = -90.0, 1e9, -1e9
        for i in range(k + 1):
            if D[i] <= D0[q]:
                m = max(m, W[i])
        t = m
        for i in range(k + 1):
            if D[i] > D0[q] and W[i] > t:                 # yalnız gözlemciden görünen yerler
                t = W[i]
                alt, ust = min(alt, Z[i]), max(ust, Z[i])
        A[j, q] = W[k] - m
        B[j, q] = ust - alt if ust > alt else 0.0


@njit(cache=True)
def ara(V, x):
    x = min(max(x + YARI, 0.0), 2 * YARI - .001)
    i = int(x)
    return V[i] * (1 - x + i) + V[i + 1] * (x - i)


@njit(cache=True)
def olculer(U, UK, A, B, la, lo, r0, az0, L, C):
    """Zaman ağırlıklı ölçüler; C: çıktı satırı."""
    n = L.shape[0]
    g = 0
    ag = np.zeros(2 * YARI + 1)
    yuk = 0.0
    for i in range(n):
        az, al, y = T.dunya(la, lo, r0, L[i, 0], L[i, 1], L[i, 2])
        yuk += al
        x = (az - az0 + 180) % 360 - 180
        if al + y < -12:
            continue
        tam = True
        for q in (-1.0, -.7, -.35, 0.0, .35, .7, 1.0):
            if al - y * math.sqrt(1 - q * q) < ara(U, x + q * y):
                tam = False
                break
        if not tam:
            continue
        g += 1
        c = al - y - ara(U, x)
        b = int(c)
        if b < 12:
            C[max(b, 0)] += 1.0 / n
        k = int(round(min(max(x, -10.0), 10.0))) + YARI
        ag[k] += 1
    C[27] = g / n
    C[28] = yuk / n
    C[30] = az0
    if g == 0:
        return
    ag /= g
    for k in range(YARI - 10, YARI + 11):
        if ag[k] == 0:
            continue
        for q in range(5):
            C[12 + q] += ag[k] * A[k, q]
            C[17 + q] += ag[k] * B[k, q]
            w = int(WW[q])
            s = 0.0
            for e in range(w, 2 * w + 1):
                s += U[k - e] + U[k + e]
            C[22 + q] += ag[k] * ((U[k - 1] + U[k] + U[k + 1]) / 3 - s / (2 * (w + 1)))
        C[29] += ag[k] * UK[k] / 1000


@njit(cache=True, parallel=True)
def hepsi(H, la, lo, z0, L):
    n = la.shape[0]
    S = np.zeros((n, 31), np.float32)
    for i in prange(n):
        W, Z, D = np.empty(420), np.empty(420), np.empty(420)
        r0 = R + z0[i]
        az, al, _ = T.dunya(la[i], lo[i], r0, 0.0, 0.0, 384400.0)
        U, UK, A, B, C = np.empty(N_ACI), np.empty(N_ACI), np.zeros((N_ACI, 5)), np.zeros((N_ACI, 5)), np.zeros(31)
        for j in range(N_ACI):
            m = T.isin(H, la[i], lo[i], r0, az + j - YARI, W, Z, D)
            kesit(W, Z, D, m, U, UK, A, B, j)
        olculer(U, UK, A, B, la[i], lo[i], r0, az, L, C)
        S[i] = C
    return S


def main():
    t0 = time.time()
    H, L = T.yukseklik(), T.librasyon()
    la, lo, z = T.adaylar(H)
    if len(sys.argv) > 1:
        k = np.random.default_rng(0).choice(len(la), int(sys.argv[1]), replace=False)
        la, lo, z = la[k], lo[k], z[k]
    print(len(la), "aday", flush=True)
    P, b = [], 200000
    for i in range(0, len(la), b):
        P.append(hepsi(H, la[i:i + b], lo[i:i + b], z[i:i + b], L))
        print(i + len(P[-1]), round(time.time() - t0), "sn", flush=True)
    S = np.concatenate(P)
    if len(sys.argv) == 1:
        np.savez(T.VERI / "olcut_tablo.npz", la=la.astype(np.float32), lo=lo.astype(np.float32), z=z.astype(np.float32), S=S)
    return la, lo, z, S


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    la, lo, z, S = main()
    print("sütunlar: 0-11 açıklık dilimi, 12-16 heybet, 17-21 boy, 22-26 biçim, 27 görünme, 28 Dünya yüksekliği, 29 ufuk km, 30 azimut")
    print(np.percentile(S, [1, 25, 50, 75, 99], axis=0).T.round(2)[[0, 5, 12, 14, 16, 17, 19, 21, 22, 24, 26, 27, 28, 29]])
