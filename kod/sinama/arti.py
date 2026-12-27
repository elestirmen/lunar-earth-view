"""Karelerdeki artı işaretlerinden ölçek (piksel / 10 mm) ve orta artının yeri; film kutusu başına.
  python kod/sinama/arti.py   -> veri/apollo/arti.json"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi

import secim
import ufuk_cikar as U


def olc(ad):
    g = U.oku(ad)
    h = np.clip(ndi.median_filter(g, (1, 21)) - g, 0, 25) * (g > 45)                    # ince dikey koyu çizgi
    v = np.clip(ndi.median_filter(g, (21, 1)) - g, 0, 25) * (g > 45)
    a = np.sqrt(np.maximum(ndi.uniform_filter(h, (61, 3)), 0) * np.maximum(ndi.uniform_filter(v, (3, 61)), 0))
    H, W = g.shape
    a[:90], a[-90:], a[:, :90], a[:, -90:] = 0, 0, 0, 0
    b = ndi.maximum_filter(a, 9)
    en = (-1,)
    for tur, (S, D, ad_) in enumerate(((np.arange(444, 466, 1.0), 60, 4), (None, 6, 1))):
        if tur:
            S = en[1] + np.arange(-1.5, 1.6, .25)
        cx0, cy0 = (W / 2, H / 2) if not tur else en[2:4]
        for s in S:
            for cx in np.arange(cx0 - D, cx0 + D + 1, ad_):
                X = cx + s * np.arange(-2, 3)
                for cy in np.arange(cy0 - D, cy0 + D + 1, ad_):
                    Y = cy + s * np.arange(-2, 3)
                    y, x = np.meshgrid(Y, X, indexing="ij")
                    k = (y > 95) & (y < H - 95) & (x > 95) & (x < W - 95)
                    p = b if not tur else a
                    q = np.minimum(p[y[k].astype(int), x[k].astype(int)], 8).sum()
                    if q > en[0] or (tur and en[0] == -2):
                        en = (q, s, cx, cy)
        if not tur:
            en = (-2, *en[1:])
    return dict(ad=ad, guc=float(en[0]), aralik=float(en[1]), cx=float(en[2] - W / 2), cy=float(en[3] - H / 2), W=W, H=H)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    L = [a for _, a in U.kareler() if secim.aralik(a)]
    sec = []
    for m in ("134", "137", "138", "145", "140", "146"):
        k = [a for a in L if a.split("-")[1] == m]
        sec += k[:: max(1, len(k) // 6)][:6]
    with ThreadPoolExecutor(8) as h:
        R = list(h.map(olc, sec))
    son = {}
    for m in ("134", "137", "138", "145", "140", "146"):
        k = [r for r in R if r["ad"].split("-")[1] == m]
        print(m, [(r["ad"][-5:], r["aralik"], round(r["cx"]), round(r["cy"]), round(r["guc"], 1)) for r in k])
        iyi = sorted(k, key=lambda r: -r["guc"])[:4]
        son[m] = dict(aralik=float(np.median([r["aralik"] for r in iyi])), cx=float(np.median([r["cx"] for r in iyi])), cy=float(np.median([r["cy"] for r in iyi])))
    (U.K / "arti.json").write_text(json.dumps(son))
    print(json.dumps(son, indent=1), len(L), "kare seçili")
