"""Önceki sonuçlardan ek toplamlar: gök konumu ve zaman adımının etkisi; ışıklı payın aynı noktadaki ve ayrı en iyilerdeki değeri; uygun anların boylama dağılımı;
dokuz bölgenin karşılaştırma kareleriyle aynı modelde (237 m) puanı ve en büyük bölgenin yaklaşık 19 km'lik kareleri.
  python kod/ek/toplamlar.py   -> toplamlar.json"""
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "14")
BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik"), str(BU.parent / "makale")]
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

import tara as T

oku = lambda ad: list(csv.DictReader(open(BU.parent / ad, encoding="utf-8-sig")))
yv = lambda v, n=3: round(float(v), n)

V, o = T.VERI, {}
d = np.load(V / "isik" / "aday.npz")
la, lo, p, h = (d[k].astype(float) for k in ("la", "lo", "p", "h"))
C, K, yol = np.load(V / "isik" / "tarama.npz")["C"].astype(float), np.load(V / "yer" / "kusak.npz")["C"].astype(float), np.load(V / "yer" / "yol.npy")
f = np.isfinite(C[:, 0]) & (p > 1)
o["gok_ve_zaman_adimi"] = dict(nokta=int(f.sum()), fark_ortanca=yv(np.median(abs(C[f, 0] - p[f]))), fark_y99=yv(np.percentile(abs(C[f, 0] - p[f]), 99)))
bas = np.nonzero(np.r_[True, h[1:] != h[:-1]])[0]                                          # adaylar hücre içinde puana göre sıralı: ilki en iyisi
s0, s1 = p[bas], np.nan_to_num(C[bas, 1])
R = oku("isik/isik_hucreler.csv")
en, iyi, E, B = (np.array([float(a[k]) for a in R]) for k in ("isikli", "iyi_zaman", "enlem", "boylam"))
E, B, m = abs(E), abs(B), s0 > .5
o["kalan_pay"] = dict(hucre=int(m.sum()), toplam_ayni_nokta=yv(s1[m].sum() / s0[m].sum()), toplam_ayri_en_iyi=yv(en[m].sum() / s0[m].sum()))
for a, b in ((0, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 90)):
    k = m & (E >= a) & (E < b)
    o["kalan_pay"][f"enlem {a}-{b}"] = dict(hucre=int(k.sum()), ayni_nokta=yv(np.median(s1[k] / s0[k])), ayri_en_iyi=yv(np.median(en[k] / s0[k])))
o["uygun_an_yuzde_60_ustu_enlem"] = {}
for a, b in ((0, 30), (30, 60), (60, 90), (90, 180)):
    k = m & (E > 60) & (B >= a) & (B < b)
    o["uygun_an_yuzde_60_ustu_enlem"][f"boylam {a}-{b}"] = dict(hucre=int(k.sum()), ortanca=yv(100 * np.median(iyi[k]), 2), en_cok=yv(100 * iyi[k].max(), 2))
q = 2 * T.R / 1000 * np.tan(np.radians(90 + la) / 2)
x, y, g = q * np.sin(np.radians(lo)), q * np.cos(np.radians(lo)), la < -82
ince, o["bolge"] = {a["bolge"]: a for a in oku("yer/bolge_gezi.csv")}, {}
for ad, b in json.loads((BU.parent / "yer" / "bolgeler.json").read_text(encoding="utf-8"))["bolge"].items():
    P = np.array(b["kose_km"])
    x0, y0, gx, gy = P[:, 0].min(), P[:, 1].min(), np.ptp(P[:, 0]), np.ptp(P[:, 1])
    t = g & (x >= x0) & (x <= x0 + gx) & (y >= y0) & (y <= y0 + gy)
    u = t & (yol >= 0)
    o["bolge"][ad] = dict(alan_km2=round(float(gx * gy)), puan_237=yv(p[u].max(), 2), puan_60=float(ince[ad]["isiksiz_gezi"]), isikli_237=yv(np.nan_to_num(K[u, 1]).max(), 2), isikli_60=float(ince[ad]["isikli_gezi"]))
    if gx * gy > 2000:
        w = [(x >= x0 + i * 19.25) & (x < x0 + (i + 1) * 19.25) & (y >= y0 + j * 19.25) & (y < y0 + (j + 1) * 19.25) for i in range(int(gx // 19)) for j in range(int(gy // 19))]
        v = [p[u & k].max() if (u & k).any() else 0.0 for k in w if (t & k).sum() > 50]
        o["bolge"][ad]["kareler"] = dict(sayi=len(v), ortanca=yv(np.median(v), 2), en_cok=yv(max(v), 2))
print(json.dumps(o, ensure_ascii=False, indent=1))
(BU / "toplamlar.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
