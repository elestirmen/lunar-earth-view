"""Hücre sonuçları ve altı yer. python kod/isik/ozet.py   -> isik_hucreler.csv, isik_yerler.csv, isik_sonuc.json"""
import csv
import json
import math
import sys

import numpy as np
from scipy.stats import spearmanr

import gok
import isik as I
import saglamlik as G
import tara as T

sys.stdout.reconfigure(encoding="utf-8")
BU, V = gok.BU, T.VERI / "isik"
d, C = np.load(V / "aday.npz"), np.load(V / "tarama.npz")["C"]
la, lo, z, h, p = (d[k] for k in ("la", "lo", "z", "h", "p"))
bas = np.nonzero(np.r_[True, h[1:] != h[:-1]])[0]
son = np.r_[bas[1:], len(h)]
R = []
for a, b in zip(bas, son):
    c = np.nan_to_num(C[a:b], nan=0.0)
    i = int(c[:, 1].argmax()) if c[:, 1].max() > 0 else 0
    j = a + i
    R.append(dict(hucre=int(h[a]), enlem=round(float(la[j]), 4), boylam=round(float((lo[j] + 180) % 360 - 180), 4), kot=round(float(z[j]), 1), isikli=round(float(c[i, 1]), 3), o_yerin_isiksizi=round(float(max(c[i, 0], 0) or p[j]), 3), hucre_isiksiz=round(float(p[a]), 3), iyi_zaman=round(float(c[i, 2]), 4), yakin=round(float(c[i, 3]), 4), no=int(d["no"][j])))
yaz = lambda ad, S: G.yaz(BU / ad, S)
yaz("isik_hucreler.csv", R)
x, y = np.array([r["hucre_isiksiz"] for r in R]), np.array([r["isikli"] for r in R])
E, B_ = np.abs([r["enlem"] for r in R]), np.array([r["boylam"] for r in R])
m = x > .5
o = dict(hucre=len(R), isikli_en_yuksek=round(float(y.max()), 2), isiksiz_en_yuksek=round(float(x.max()), 2), siralama_bagintisi=round(float(spearmanr(x, y)[0]), 3), toplam_oran=round(float(y[m].sum() / x[m].sum()), 3),
         en_iyi_yuzde10_ortak=round(len(set(np.argsort(-x)[:142].tolist()) & set(np.argsort(-y)[:142].tolist())) / 142, 2))
o["enlem"] = {f"{a}-{b}": dict(hucre=int(k.sum()), oran_ortanca=round(float(np.median(y[k] / x[k])), 3), isikli_ortanca=round(float(np.median(y[k])), 2), isikli_en_yuksek=round(float(y[k].max()), 2), isiksiz_en_yuksek=round(float(x[k].max()), 2)) for a, b in ((0, 30), (30, 50), (50, 60), (60, 70), (70, 80), (80, 90)) for k in [m & (E >= a) & (E < b)]}
o["dogu_bati"] = {ad: dict(hucre=int(k.sum()), isikli_ortalama=round(float(y[k].mean()), 2)) for ad, k in (("doğu", m & (E < 60) & (B_ > 0)), ("batı", m & (E < 60) & (B_ < 0)))}

# altı yer: ışığın Ay gününe dağılımı ve süresi (240 m model, hücrenin eski en iyi noktası)
A = [a for a in csv.DictReader(open(BU.parent / "olcut" / "olcut_yerler.csv", encoding="utf-8-sig")) if float(a["kabul_ilk50"]) >= .9]
HA = {(81.6, 23.6): "a", (5.4, 79.3): "b", (-36.4, 77.0): "c", (-77.2, 7.6): "d", (-44.1, -74.9): "e", (82.5, -70.2): "f"}
H = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5
HL = {r["hucre"]: r for r in R}
S = []
for a in A:
    q = (float(a["enlem"]), float(a["boylam"]))
    c, _ = I.hepsi(*I.BOS, H, np.array([q[0]]), np.array([q[1]]), np.array([T.kot(H, *q)]), gok.seri(1), 240.0, .01, False)
    r = HL[int(G.hucre(np.array([q[0]]), np.array([q[1]]))[0][0])]
    S.append(dict(harf=HA[round(q[0], 1), round(q[1], 1)], enlem=q[0], boylam=q[1], isiksiz=round(c[0, 0], 2), isikli=round(c[0, 1], 2), iyi_zaman=round(c[0, 2], 4), yakin=round(c[0, 3], 3), yakin_yarim_evre=round(c[0, 4], 3), hucrenin_en_iyi_isiklisi=r["isikli"], hucre_iyi_zaman=r["iyi_zaman"]))
S.sort(key=lambda s: s["harf"])
yaz("isik_yerler.csv", S)
o["yerler"] = S
(BU / "isik_sonuc.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in o.items() if k != "yerler"}, ensure_ascii=False, indent=1))
for s in S:
    print(s)
print("ışıklı puanı en yüksek 12 hücre")
for i in np.argsort(-y)[:12]:
    r = R[i]
    print(r["enlem"], r["boylam"], "ışıklı", r["isikli"], "aynı yerin ışıksızı", r["o_yerin_isiksizi"], "iyi zaman %", round(100 * r["iyi_zaman"], 1), "hücrenin ışıksız sırası", int((x > x[i]).sum()) + 1)
