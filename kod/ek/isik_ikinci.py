"""Işıklı puanın ayrı bir yolla ikinci hesabı: kesit her anda Dünya'nın tam yönünde alınır, 4 km'den uzak her görünen parça doldurduğu açıyla sayılır,
parçadan Güneş'e doğrudan ışın izlenir. 20 yer: b, c, e; 65°'den yüksek enlemde 8, öbür yerlerde 9.
  python kod/ek/isik_ikinci.py   -> isik_ikinci.csv, isik_ikinci.json"""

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

import gok
import tara as T
import isik as I
import saglamlik as G

oku = lambda ad: list(csv.DictReader(open(BU.parent / ad, encoding="utf-8-sig")))
yv = lambda v, n=3: round(float(v), n)


@njit
def gunes_var(H, pa, po, r0, az, el):
    f, l, a, d = pa * T.rad, po * T.rad, az * T.rad, 0.0
    t0 = math.tan(el * T.rad)
    while d < 200e3:
        d += max(110.0, 0.004 * d)
        t = d / T.R
        p, q = T._nokta(f, l, a, t)
        z = T.kot(H, p, q)
        X, Yy = (T.R + z) * math.sin(t), (T.R + z) * math.cos(t) - r0
        if Yy >= X * t0:
            return False
        if d > 3e3 and (T.R + 11e3) * math.cos(t) - r0 < X * t0:
            return True
    return True


@njit(parallel=True)
def dogrudan(H, la, lo, z0, L):
    n = la.shape[0]
    C = np.zeros((n, 4))
    m = L.shape[0]
    for i in range(n):
        r0 = T.R + z0[i]
        T0 = np.zeros((m, 4))
        for t in prange(m):
            az, al, y = T.dunya(la[i], lo[i], r0, L[t, 0], L[t, 1], L[t, 2])
            if al + y < -12:
                continue
            W, Zz, D = np.empty(5000), np.empty(5000), np.empty(5000)
            tam = True
            u0 = 0.0
            for e in range(-8, 9):
                w = e / 8
                k = T.isin(H, la[i], lo[i], r0, az + w * y, W, Zz, D, T.UZAK, 120.0, T.GOZ, 120.0)
                u = W[:k].max()
                if e == 0:
                    u0 = u
                if al - y * math.sqrt(1 - w * w) < u:
                    tam = False
                    break
            c = al - y - u0
            if not tam or c < 0 or c >= 5:
                continue
            k = T.isin(H, la[i], lo[i], r0, az, W, Zz, D, T.UZAK, 120.0, T.GOZ, 120.0)
            ek = -90.0
            for s in range(k):
                if D[s] <= 4e3:
                    ek = max(ek, W[s])
            h = max(0.0, u0 - ek)
            T0[t, 0] = h
            ge, gg, be, bg = L[t, 4] * T.rad, L[t, 3] * T.rad, L[t, 1] * T.rad, L[t, 0] * T.rad
            if math.sin(ge) * math.sin(be) + math.cos(ge) * math.cos(be) * math.cos(gg - bg) > 0 or h <= 0:
                continue
            top = 0.0
            ust = ek
            for s in range(k):
                if D[s] > 4e3 and W[s] > ust:
                    dw = W[s] - ust
                    ust = W[s]
                    pa, po = T._nokta(la[i] * T.rad, lo[i] * T.rad, az * T.rad, D[s] / T.R)
                    ga, gy, _ = T.dunya(pa, po, T.R, L[t, 3], L[t, 4], 149.6e6)
                    if gy < -6.5:
                        continue
                    b = 237.0 / T.R * T.der
                    kx = b / max(math.cos(pa * T.rad), 1e-3)
                    gx = (T.kot(H, pa, po + kx) - T.kot(H, pa, po - kx)) / 474.0
                    gn = (T.kot(H, min(pa + b, 90.0), po) - T.kot(H, max(pa - b, -90.0), po)) / 474.0
                    cg = math.cos(gy * T.rad)
                    if -gx * cg * math.sin(ga * T.rad) - gn * cg * math.cos(ga * T.rad) + math.sin(gy * T.rad) <= 0:
                        continue
                    if gunes_var(H, pa, po, T.R + T.kot(H, pa, po) + 0.5, ga, gy):
                        top += dw
            T0[t, 1] = top
            T0[t, 2] = 1.0 if top >= h / 2 else 0.0
        for q in range(3):
            C[i, q] = T0[:, q].mean()
    return C


t0, H, L, r = time.time(), np.load(T.VERI / "kure128.npy").astype(np.float32) * 0.5, gok.seri(6), np.random.default_rng(8)
Y, R = oku("isik/isik_yerler.csv"), [a for a in oku("isik/isik_hucreler.csv") if float(a["isikli"]) > 0.2]
ku, di = [a for a in R if abs(float(a["enlem"])) > 65], [a for a in R if abs(float(a["enlem"])) <= 65]
Q = [a for a in Y if a["harf"] in "bce"] + [ku[i] for i in r.choice(len(ku), 8, replace=False)] + [di[i] for i in r.choice(len(di), 9, replace=False)]
la, lo = (np.array([float(a[k]) for a in Q]) for k in ("enlem", "boylam"))
z = np.array([T.kot(H, a, b) for a, b in zip(la, lo)])
E, C = I.hepsi(*I.BOS, H, la, lo, z, L, 240.0, 0.03, False)[0], dogrudan(H, la, lo, z, L)
G.yaz(
    BU / "isik_ikinci.csv",
    [
        dict(
            enlem=yv(la[i], 4),
            boylam=yv((lo[i] + 180) % 360 - 180, 4),
            isiksiz=yv(E[i, 0]),
            isiksiz_ikinci=yv(C[i, 0]),
            isikli=yv(E[i, 1]),
            isikli_ikinci=yv(C[i, 1]),
            iyi_zaman=yv(E[i, 2], 4),
            iyi_zaman_ikinci=yv(C[i, 2], 4),
        )
        for i in range(len(Q))
    ],
)
q, f = C[:, 1] / E[:, 1], 100 * (C[:, 2] - E[:, 2])
o = dict(
    yer=len(Q),
    baginti=yv(np.corrcoef(C[:, 1], E[:, 1])[0, 1], 4),
    oran=dict(ortanca=yv(np.median(q)), en_az=yv(q.min()), en_cok=yv(q.max())),
    iyi_zaman_farki_yuzde_puan=dict(ortanca=yv(np.median(f), 2), en_buyuk=yv(abs(f).max(), 2)),
)
print(json.dumps(o, ensure_ascii=False, indent=1), round(time.time() - t0), "sn")
(BU / "isik_ikinci.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
