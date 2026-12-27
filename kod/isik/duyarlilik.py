"""Denetim 3: E 60-120°, X 3-8°, d0 2-6 km değişince hücrelerin ışıklı puanlarının sıra bağıntısı. Her hücrede ışıklı ve ışıksız puanı en yüksek 15'er aday alınır.
  python kod/isik/duyarlilik.py   -> duyarlilik.json, veri/isik/esnek.npz"""
import json
import sys
import time

import numpy as np
from scipy.stats import spearmanr

import gok
import isik as I
import tara as T

sys.stdout.reconfigure(encoding="utf-8")
V = T.VERI / "isik"
d, C = np.load(V / "aday.npz"), np.load(V / "tarama.npz")["C"]
la, lo, z, h = d["la"], d["lo"], d["z"], d["h"]
bas = np.nonzero(np.r_[True, h[1:] != h[:-1]])[0]
son = np.r_[bas[1:], len(h)]
f = V / "esnek.npz"
if not f.exists():
    sec, no = [], []
    for g, (a, b) in enumerate(zip(bas, son)):
        q = set(range(a, min(a + 15, b))) | set((a + np.argsort(-np.nan_to_num(C[a:b, 1], nan=-1))[:15]).tolist())
        q = [i for i in q if np.isfinite(C[i, 1])] or [a]
        sec += q
        no += [g] * len(q)
    sec, no = np.array(sec), np.array(no)
    H, t0 = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5, time.time()
    S = np.zeros((len(sec), 6, 6, 5), np.float32)
    for i in range(0, len(sec), 4000):
        S[i:i + 4000] = I.hepsi(*I.BOS, H, *(v[sec[i:i + 4000]].astype(float) for v in (la, lo, z)), gok.seri(2), 240.0, .03, True)[1]
        print(i, len(sec), round(time.time() - t0), "sn", flush=True)
    np.savez(f, S=S, no=no, sec=sec)
e = np.load(f)
S, no = e["S"], e["no"]
M = np.zeros((len(bas),) + S.shape[1:], np.float32)
np.maximum.at(M, no, S)
b = M[2, ...] * 0
T0 = M[:, 2, 2, 2]                                       # E 90, X 5, d0 4
r = {(int(I.EL[i]), x + 3, q + 2): float(spearmanr(T0, M[:, i, x, q])[0]) for i in range(5) for x in range(6) for q in range(5)}
v = np.array(list(r.values()))
o = dict(bicim=len(v), en_az=round(float(v.min()), 3), en_az_nerede=str(min(r, key=r.get)), ortalama=round(float(v.mean()), 3), gecti=bool(v.min() >= .9),
         yalniz_E={str(int(I.EL[i])): round(r[int(I.EL[i]), 5, 4], 3) for i in range(5)}, yalniz_X={str(x): round(r[90, x, 4], 3) for x in range(3, 9)}, yalniz_d0={str(q): round(r[90, 5, q], 3) for q in range(2, 7)},
         isiksiz_ile=round(float(spearmanr(T0, M[:, 5, 2, 2])[0]), 3))
print(json.dumps(o, ensure_ascii=False, indent=1))
(gok.BU / "duyarlilik.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
