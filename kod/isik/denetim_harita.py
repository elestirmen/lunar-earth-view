"""Denetim 1: LOLA ekibinin yayımladığı ortalama Güneş ve Dünya görünürlüğü haritalarıyla (65°'den yukarısı, 240 m) karşılaştırma, 1000 rastgele nokta.
  python kod/isik/denetim_harita.py   -> denetim_harita.csv, denetim_harita.json"""
import csv
import json
import math
import sys
import time

import numpy as np

import gok
import isik as I
import kure
import tara as T

sys.stdout.reconfigure(encoding="utf-8")
t0 = time.time()
r = np.random.default_rng(3)
n = 500
la = np.degrees(np.arcsin(r.uniform(math.sin(math.radians(65)), 1, n)))
la, lo = np.r_[la, -np.degrees(np.arcsin(r.uniform(math.sin(math.radians(65)), 1, n)))], r.uniform(0, 360, 2 * n)
q = 2 * T.R * np.tan(math.pi / 4 - np.abs(la) * T.rad / 2) / 240.0
s = np.sign(la)
i, j = np.round(3209.5 - q * np.cos(lo * T.rad) * -s).astype(int), np.round(3209.5 + q * np.sin(lo * T.rad)).astype(int)
# noktayı haritanın hücre ortasına taşı
y, x = 3209.5 - i, j - 3209.5
la = s * (90 - 2 * np.degrees(np.arctan(np.hypot(x, y) * 240.0 / 2 / T.R)))
lo = np.degrees(np.arctan2(x, y * -s)) % 360
Y = np.zeros((2 * n, 2))
for a, m in (("N", s > 0), ("S", s < 0)):
    for k, e in enumerate(("", "_EARTH")):
        Y[m, k] = np.memmap(T.VERI / "isik" / f"AVGVISIB_65{a}_240M_201608{e}.IMG", "<i2", "r", shape=(6420, 6420))[i[m], j[m]] * 4e-5
H = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5
C = I.ortalama_gorunme(*I.BOS, H, la, lo, gok.seri(4), 360, 240.0, .01)
print("hesap", round(time.time() - t0), "sn")
o = {}
for k, ad in enumerate(("Güneş", "Dünya")):
    d = C[:, k] - Y[:, k]
    o[ad] = dict(nokta=2 * n, baginti=round(float(np.corrcoef(C[:, k], Y[:, k])[0, 1]), 4), ortanca_mutlak_fark=round(float(np.median(abs(d))), 4), ortalama_fark=round(float(d.mean()), 4), y95=round(float(np.percentile(abs(d), 95)), 3), en_buyuk=round(float(abs(d).max()), 3))
    o[ad]["gecti"] = o[ad]["baginti"] >= .95 and o[ad]["ortanca_mutlak_fark"] <= .03
ara = (Y[:, 1] > .02) & (Y[:, 1] < .98)
o["Dünya"].update(ara_nokta=int(ara.sum()), ara_baginti=round(float(np.corrcoef(C[ara, 1], Y[ara, 1])[0, 1]), 4), ara_ortanca=round(float(np.median(abs(C[ara, 1] - Y[ara, 1]))), 4))
print(json.dumps(o, ensure_ascii=False, indent=1))
(gok.BU / "denetim_harita.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
with open(gok.BU / "denetim_harita.csv", "w", newline="", encoding="utf-8-sig") as g:
    w = csv.writer(g)
    w.writerow(["enlem", "boylam", "gunes_harita", "gunes_hesap", "dunya_harita", "dunya_hesap"])
    w.writerows([[round(float(v), 4) for v in a] for a in np.c_[la, lo, Y[:, 0], C[:, 0], Y[:, 1], C[:, 1]]])
