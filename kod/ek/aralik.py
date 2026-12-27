"""Açı aralığı yeterli mi? 200 yerde ufuk 1° ve 0,125° aralıkla; ince hesapta diskin kenarı 41 noktada ufukla karşılaştırılır.
python kod/ek/aralik.py   -> aralik.json"""

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "14")
BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik"), str(BU.parent / "makale")]
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from numba import njit, prange
from scipy.stats import spearmanr

import gok
import tara as T

oku = lambda ad: list(csv.DictReader(open(BU.parent / ad, encoding="utf-8-sig")))
yv = lambda v, n=3: round(float(v), n)


@njit(parallel=True)
def ince(H, la, lo, z0, L, d, nd):
    n = la.shape[0]
    Y = int(round(12 / d))
    N = 2 * Y + 1
    C = np.zeros((n, 3))
    for i in prange(n):
        W, Zz, D = np.empty(600), np.empty(600), np.empty(600)
        r0 = T.R + z0[i]
        a0 = T.dunya(la[i], lo[i], r0, 0.0, 0.0, 384400.0)[0]
        U, A = np.empty(N), np.zeros(N)
        for j in range(N):
            m = T.isin(H, la[i], lo[i], r0, a0 + (j - Y) * d, W, Zz, D, T.UZAK, 240.0, T.GOZ, 240.0)
            k = 0
            y = -90.0
            for s in range(m):
                if W[s] > W[k]:
                    k = s
                if D[s] <= 4e3:
                    y = max(y, W[s])
            U[j] = W[k]
            if D[k] > 4e3:
                A[j] = W[k] - y
        for t in range(L.shape[0]):
            az, al, y = T.dunya(la[i], lo[i], r0, L[t, 0], L[t, 1], L[t, 2])
            x = (az - a0 + 180) % 360 - 180
            if al + y < -12 or abs(x) > 10.9:
                continue
            def_ = x / d + Y
            q = int(def_)
            u = U[q] * (1 - def_ + q) + U[q + 1] * (def_ - q)
            c = al - y - u
            tam = c >= 0
            for e in range(nd + 1):
                w = -1 + 2 * e / nd
                v = (x + w * y) / d + Y
                q = int(v)
                if al - y * math.sqrt(max(0.0, 1 - w * w)) < U[q] * (1 - v + q) + U[q + 1] * (v - q):
                    tam = False
                    break
            if tam:
                C[i, 2] += 1 / L.shape[0]
                if c < 5:
                    j = int(round(def_))
                    C[i, 0] += A[j] / L.shape[0]
                    C[i, 1] += 1 / L.shape[0]
    return C


t0, H, L, r = time.time(), np.load(T.VERI / "kure128.npy").astype(np.float32) * 0.5, gok.seri(4), np.random.default_rng(4)
R = [a for a in oku("olcut/olcut_hucreler.csv") if float(a["puan"]) > 0.5]
Q = [a for a in oku("olcut/olcut_yerler.csv") if float(a["kabul_ilk50"]) >= 0.9] + [R[i] for i in r.choice(len(R), 194, replace=False)]
la, lo = (np.array([float(a[k]) for a in Q]) for k in ("enlem", "boylam"))
z = np.array([T.kot(H, a, b) for a, b in zip(la, lo)])
a, b = ince(H, la, lo, z, L, 1.0, 8), ince(H, la, lo, z, L, 0.125, 40)
v = b[:, 0] / a[:, 0]
o = dict(
    yer=len(Q),
    puan_orani=dict(ortanca=yv(np.median(v)), en_az=yv(v.min()), en_cok=yv(v.max())),
    sira_bagintisi=yv(spearmanr(a[:, 0], b[:, 0])[0], 4),
    gorunme_payi_farki_en_cok=yv(abs(b[:, 2] - a[:, 2]).max(), 4),
)
print(json.dumps(o, ensure_ascii=False, indent=1), round(time.time() - t0), "sn")
(BU / "aralik.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
