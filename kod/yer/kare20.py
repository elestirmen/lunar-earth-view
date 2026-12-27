"""Aday bölgelerle aynı büyüklükte karşılaştırma: kenar kuşağında (60°'den aşağı enlemler) rastgele 400 adet 20 km x 20 km kare; her karede 2 km yürüyüşle ulaşılan en iyi nokta (237 m'lik model).
  python kod/yer/kare20.py   -> kare20.csv, kare20.json"""
import json
import sys

import numpy as np

import kusak as Q
from kusak import G, I, T, gok

sys.stdout.reconfigure(encoding="utf-8")
d, yol = np.load(T.VERI / "isik" / "aday.npz"), np.load(T.VERI / "yer" / "yol.npy")
la, lo, z, p = (d[k].astype(float) for k in ("la", "lo", "z", "p"))
lo = (lo + 180) % 360 - 180
r = np.random.default_rng(5)
M = []
while len(M) < 400:
    a, o = np.degrees(np.arcsin(r.uniform(-np.sin(np.radians(60)), np.sin(np.radians(60))))), r.uniform(-180, 180)
    c = np.degrees(np.arccos(np.cos(np.radians(a)) * np.cos(np.radians(o))))
    if 60.4 <= c <= 99.6:
        M.append((a, o))
y = 10000 / T.R * T.der
s = np.argsort(la)
ls = la[s]
no, idx = [], []
for i, (a, o) in enumerate(M):
    k = s[np.searchsorted(ls, a - y):np.searchsorted(ls, a + y)]
    k = k[np.abs((lo[k] - o + 180) % 360 - 180) <= y / np.cos(np.radians(a))]
    k = k[yol[k] >= 0]
    no += [i] * len(k)
    idx += k.tolist()
no, idx = np.array(no), np.array(idx)
print(len(idx), "aday,", round(len(idx) / 400), "kare başına")
C = np.zeros((len(idx), 5))
h = p[idx] > .02
C[h] = I.hepsi(*I.BOS, np.load(T.VERI / "kure128.npy").astype(np.float32) * .5, la[idx][h], lo[idx][h], z[idx][h], gok.seri(2), 240.0, .03, False)[0]
S = np.zeros((400, 3))
np.maximum.at(S, no, C[:, :3])
G.yaz(Q.BU / "kare20.csv", [dict(enlem=round(a, 3), boylam=round(o, 3), isiksiz_gezi=round(float(v[0]), 3), isikli_gezi=round(float(v[1]), 3), iyi_an_yuzde=round(100 * float(v[2]), 1)) for (a, o), v in zip(M, S)])
o = {k: {str(q): round(float(np.percentile(S[:, j], q)), 2) for q in (10, 25, 50, 75, 90, 100)} for j, k in enumerate(("isiksiz", "isikli"))}
o["iyi_an_yuzde"] = {str(q): round(float(np.percentile(100 * S[:, 2], q)), 1) for q in (25, 50, 75, 90, 100)}
print(json.dumps(o, ensure_ascii=False))
(Q.BU / "kare20.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
