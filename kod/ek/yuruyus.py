"""Yürüyüşün öbür yönü: rastgele inilebilir noktalardan, 20°'den az eğimli hücrelerden en çok 2 km yürüyerek ulaşılan en iyi puan (237 m'lik model).
python kod/ek/yuruyus.py   -> yuruyus.json     (önce kod/yer: yerinde.py ve kutup.py)"""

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
from numba import njit

import gok
import tara as T
import goz_hizasi as Z

oku = lambda ad: list(csv.DictReader(open(BU.parent / ad, encoding="utf-8-sig")))
yv = lambda v, n=3: round(float(v), n)


@njit
def ulasilan(H, la, lo, adim=237.0, menzil=2000.0):
    n = int(menzil / adim) + 1
    N = 2 * n + 1
    Zz = np.empty((N + 2, N + 2))
    P = np.empty((N, N, 2))
    for i in range(N + 2):
        for j in range(N + 2):
            y, x = (n + 1 - i) * adim, (j - n - 1) * adim
            p, q = T._nokta(la * T.rad, lo * T.rad, math.atan2(x, y), math.hypot(x, y) / T.R)
            Zz[i, j] = T.kot(H, p, q)
            if 0 < i <= N and 0 < j <= N:
                P[i - 1, j - 1, 0], P[i - 1, j - 1, 1] = p, q
    E = np.empty((N, N))
    for i in range(N):
        for j in range(N):
            E[i, j] = math.atan(math.hypot(Zz[i + 1, j + 2] - Zz[i + 1, j], Zz[i, j + 1] - Zz[i + 2, j + 1]) / (2 * adim)) / T.rad
    U = np.full((N, N), 1e9)
    U[n, n] = 0
    b = np.zeros((N, N), np.bool_)
    O = [(la, lo, Zz[n + 1, n + 1])]
    while True:
        m, a, c = 1e9, -1, -1
        for i in range(N):
            for j in range(N):
                if not b[i, j] and U[i, j] < m:
                    m, a, c = U[i, j], i, j
        if a < 0 or m > menzil:
            return O
        b[a, c] = True
        if m > 0:
            O.append((P[a, c, 0], P[a, c, 1], Zz[a + 1, c + 1]))
        for i in range(max(a - 1, 0), min(a + 2, N)):
            for j in range(max(c - 1, 0), min(c + 2, N)):
                if not b[i, j] and E[i, j] < 20:
                    d = m + adim * math.hypot(i - a, j - c)
                    if d < U[i, j]:
                        U[i, j] = d


t0, H, L, r, son = time.time(), np.load(T.VERI / "kure128.npy").astype(np.float32) * 0.5, gok.seri(20), np.random.default_rng(12), {}
k, d = np.load(T.VERI / "yer" / "yerinde.npz")["kusak"], np.load(T.VERI / "yer" / "kutup.npz")
yz = lambda v: {str(q): yv(np.percentile(v, q), 2) for q in (25, 50, 75, 90, 95)}
for ad, x, y, n in (("kenar kuşağı, 60°'den aşağı enlemler", k[:, 0], k[:, 1], 6000), ("güney kutbu 6°", d["la"], d["lo"], 5000)):
    N = [ulasilan(H, float(x[i]), float((y[i] + 360) % 360)) for i in r.choice(len(x), n, replace=False)]
    u, M = np.cumsum([0] + [len(q) for q in N]), np.array([w for q in N for w in q])
    C = Z.hepsi(H, M[:, 0], M[:, 1], M[:, 2], L)[:, 0].astype(float)
    e, o = np.array([C[u[i] : u[i + 1]].max() for i in range(n)]), C[u[:-1]]
    son[ad] = dict(nokta=n, yerinde=yz(o), yuruyunce=yz(e), pay={f"S >= {t}": dict(yerinde=yv((o >= t).mean()), yuruyunce=yv((e >= t).mean())) for t in (1, 2, 4)})
    print(ad, son[ad], round(time.time() - t0), "sn", flush=True)
(BU / "yuruyus.json").write_text(json.dumps(son, ensure_ascii=False, indent=1), encoding="utf-8")
