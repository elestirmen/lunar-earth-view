"""Yükseklikten bağımsız arama: adaylar karelerin en yüksek noktası olduğu için sonuç etkileniyor mu?
  python kod/ek/arama.py   -> arama.csv, arama.json
24 hücrede yaklaşık 470 m aralıklı düzenli ızgara, ardından en iyi 25 noktanın çevresindeki bütün hücreler (237 m); eski arama da aynı çekirdekle yeniden hesaplanır."""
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
from scipy.stats import spearmanr

import gok
import tara as T
import goz_hizasi as Z
import saglamlik as G

oku = lambda ad: list(csv.DictReader(open(BU.parent / ad, encoding="utf-8-sig")))
yv = lambda v, n=3: round(float(v), n)

t0, H, L, r = time.time(), np.load(T.VERI / "kure128.npy").astype(np.float32) * .5, gok.seri(20), np.random.default_rng(3)
R = oku("olcut/olcut_hucreler.csv")
p, no = np.array([float(a["puan"]) for a in R]), np.array([int(a["hucre"]) for a in R])
ust, alt = np.nonzero(p >= np.quantile(p, .9))[0], np.nonzero((p > .5) & (p < np.quantile(p, .9)))[0]
sec = np.r_[r.choice(ust, 10, replace=False), r.choice(alt, 14, replace=False)]
d = np.load(T.VERI / "isik" / "aday.npz")
dl, dn, dz, dh = (d[k] for k in ("la", "lo", "z", "h"))


def hesap(i, j):
    la, lo = 90 - (i + .5) / 128, ((j % 46080) + .5) / 128
    return la, lo, Z.hepsi(H, la.astype(float), lo.astype(float), H[i, j % 46080].astype(float), L)


S = []
for n, s in enumerate(sec):
    q = no[s]
    b = dh == q
    e = Z.hepsi(H, dl[b].astype(float), dn[b].astype(float), dz[b].astype(float), L)
    a0, a1, o = dl[b].min() - .05, dl[b].max() + .05, (dn[b] + 180) % 360 - 180
    if np.ptp(o) > 180:
        o = dn[b] % 360
    dj = max(2, int(round(2 / max(math.cos(math.radians((a0 + a1) / 2)), .02))))          # boylam adımı, km olarak sabit kalsın diye
    I, J = np.meshgrid(np.arange(int((90 - a1) * 128), int((90 - a0) * 128) + 1, 2), np.arange(int(np.floor((o.min() - .05) * 128)), int((o.max() + .05) * 128) + 1, dj), indexing="ij")
    I, J = I.ravel(), J.ravel()
    k = G.hucre(90 - (I + .5) / 128, ((J % 46080) + .5) / 128)[0] == q
    I, J = I[k], J[k]
    la, lo, C = hesap(I, J)
    c = np.degrees(np.arccos(np.cos(np.radians(la)) * np.cos(np.radians(lo))))
    C[(c < 60) | (c > 100)] = 0
    son = []
    for u in (0, 1):                                                                       # 0: puan, 1: yalnız göz hizasının üstü
        w, g, gj = np.argsort(-C[:, u])[:25], np.arange(-2, 3), np.arange(-dj, dj + 1)
        X = np.unique(np.c_[(I[w][:, None, None] + g[None, :, None] + 0 * gj).ravel(), (J[w][:, None, None] + 0 * g[None, :, None] + gj).ravel()], axis=0)
        l2, n2, C2 = hesap(X[:, 0], X[:, 1])
        C2[G.hucre(l2, n2)[0] != q] = 0
        son.append(C2[int(C2[:, u].argmax())])
    m = e[int(e[:, 0].argmax())]
    S.append(dict(hucre=int(q), kume="üst onda bir" if n < 10 else "öbür", enlem=yv(dl[b].mean(), 1), eski=yv(m[0]), duzenli=yv(son[0][0]), eski_goz_payi=yv(m[1] / max(m[0], 1e-6)), duzenli_goz_payi=yv(son[0][1] / max(son[0][0], 1e-6)), eski_goz=yv(e[:, 1].max()), duzenli_goz=yv(son[1][1]), nokta=len(I)))
    print(S[-1], round(time.time() - t0), "sn", flush=True)
G.yaz(BU / "arama.csv", S)
v = {k: np.array([a[k] for a in S], float) for k in S[0] if k not in ("kume",)}
o = {"sira_bagintisi": yv(spearmanr(v["eski"], v["duzenli"])[0])}
for ad, k in (("ust", slice(0, 10)), ("obur", slice(10, 24))):
    x, y = v["duzenli"][k] / v["eski"][k], v["duzenli_goz"][k] / np.maximum(v["eski_goz"][k], .01)
    o[ad] = dict(hucre=len(x), oran_ortanca=yv(np.median(x)), oran_en_cok=yv(x.max()), goz_payi_eski=yv(np.median(v["eski_goz_payi"][k])), goz_payi_duzenli=yv(np.median(v["duzenli_goz_payi"][k])), goz_puani_oran_ortanca=yv(np.median(y)))
print(json.dumps(o, ensure_ascii=False, indent=1))
(BU / "arama.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
