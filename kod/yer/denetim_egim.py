"""Denetim 2: 60 m'lik modelde inilebilir denen noktalar NASA'nın 5 m'lik modellerinde de uygun mu? (https://pgda.gsfc.nasa.gov/products/78, Barker ve ark. 2021)
  python kod/yer/denetim_egim.py   -> denetim_egim.json"""
import json
import sys
from pathlib import Path

BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU), str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik")]
import numpy as np
import rasterio
from scipy.signal import oaconvolve

import kutup as Q
import tara as T
import yakin as Y

sys.stdout.reconfigure(encoding="utf-8")
F, K = Q.pencere()
la, lo, X, Y_ = Q.izgara(F, K)
o = 2 / (1 + np.sin(np.radians(-la)))
E = Q.egim(F, 60.0, o)
G = Q.inilebilir(E)
son, top = {}, []
for s, ad in (("Site01", "Connecting Ridge"), ("Site06", "Nobile Rim 1"), ("Site23", "Malapert Massif"), ("Haworth", "Haworth")):
    with rasterio.open(T.VERI / "yer" / "kaynak" / f"dem_{s}.tif") as d:
        z, t = d.read(1).astype(np.float64), d.transform
        if d.nodata is not None:
            z[z == d.nodata] = np.nan
    bos = ~np.isfinite(z) | (np.abs(z) > 20000)
    z[bos] = 0
    px = t.a
    n = int(100 / px)
    y, x = np.mgrid[-n:n + 1, -n:n + 1] * px
    m = np.hypot(x, y) <= 100
    kx, ky = (x * m) / (x[m] ** 2).sum(), (y * m) / (y[m] ** 2).sum()
    gx, gy = oaconvolve(z, kx[::-1, ::-1], mode="same"), oaconvolve(z, ky[::-1, ::-1], mode="same")
    kotu = oaconvolve(bos.astype(float), m.astype(float), mode="same") > .5
    x0, x1, y1, y0 = t.c / 1000, (t.c + px * z.shape[1]) / 1000, t.f / 1000, (t.f - px * z.shape[0]) / 1000
    k = (X > x0 + .2) & (X < x1 - .2) & (Y_ > y0 + .2) & (Y_ < y1 - .2)
    i, j = np.nonzero(k)
    c, r = ((X[i, j] * 1000 - t.c) / px).astype(int), ((t.f - Y_[i, j] * 1000) / px).astype(int)
    ok = ~kotu[r, c]
    i, j, r, c = i[ok], j[ok], r[ok], c[ok]
    e5 = np.degrees(np.arctan(np.hypot(gx[r, c], gy[r, c]) * o[i, j]))
    a, b = G[i, j], e5 < 10
    f = z[r, c] - F[i, j]
    son[ad] = dict(hucre=len(i), inilebilir_60=round(float(a.mean()), 3), uygun_5=round(float(b.mean()), 3), inilebilirlerin_uygunu=round(float(b[a].mean()), 4), uygunlarin_bulunani=round(float(a[b].mean()), 3), inilebilirlerde_egim_y95=round(float(np.percentile(e5[a], 95)), 1), kot_farki_ortanca=round(float(np.median(f)), 2), kot_farki_y95=round(float(np.percentile(abs(f - np.median(f)), 95)), 1))
    top.append((a.sum(), (a & b).sum()))
    print(ad, son[ad])
t = np.sum(top, 0)
son["hepsi"] = dict(inilebilir=int(t[0]), uygun_pay=round(float(t[1] / t[0]), 4), gecti=bool(t[1] / t[0] >= .9))
print(son["hepsi"])
(BU / "denetim_egim.json").write_text(json.dumps(son, ensure_ascii=False, indent=1), encoding="utf-8")
