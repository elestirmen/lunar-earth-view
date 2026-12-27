"""Altı yerin Dünya yönündeki kesiti ve göz hizası ayrıştırmasının hücre tablosu.
  python kod/makale/kesit6.py   -> kesit6.json, goz_hucreler.csv"""
import csv, json, sys
from pathlib import Path
BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik")]
import numpy as np
import kure, tara as T, saglamlik as G, adlar
sys.stdout.reconfigure(encoding="utf-8")
H = kure.oku()
W, Z, D = np.empty(900), np.empty(900), np.empty(900)
def kes(a, o):
    r0 = T.R + T.kot(H, a, o)
    az = T.dunya(a, o, r0, 0., 0., 384400.)[0]
    n = T.isin(H, a, o, r0, az, W, Z, D, T.UZAK, 240., T.GOZ, 240.)
    w, z, d = W[:n], Z[:n] - (r0 - T.R), D[:n]
    k = int(w.argmax())
    # görünen uzak arazinin en alçak yeri
    t = np.maximum.accumulate(np.r_[-90, w])[:-1]
    g = (w > t) & (d > 4e3) & (np.arange(n) <= k)
    i = int(np.where(g, z, 1e9).argmin())
    dip = int(z[:k + 1].argmin())
    return dict(azimut=round(az, 1), ufuk=round(float(w[k]), 1), sirt_km=round(float(d[k] / 1000), 1), sirt_kot=round(float(z[k])), dip_kot=round(float(z[dip])), dip_km=round(float(d[dip] / 1000), 1), gorunen_en_alcak=round(float(z[i])), gorunen_en_alcak_km=round(float(d[i] / 1000), 1), ilk_1km_egim=round(float(w[d <= 1000].max()), 1))
S = {}
for r in csv.DictReader(open(BU.parent / "isik/isik_yerler.csv", encoding="utf-8-sig")):
    a, o = float(r["enlem"]), float(r["boylam"])
    S[r["harf"]] = kes(a, o)
    print(r["harf"], a, o, S[r["harf"]], adlar.yakinlar(a, o, 200)[:3])
(BU / "kesit6.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
d, C = np.load(T.VERI / "isik" / "aday.npz"), np.nan_to_num(np.load(T.VERI / "makale" / "goz.npz")["C"])
h, p, la, lo = d["h"], d["p"], d["la"], (d["lo"] + 180) % 360 - 180
bas = np.nonzero(np.r_[True, h[1:] != h[:-1]])[0]; son = np.r_[bas[1:], len(h)]
R = []
for a, b in zip(bas, son):
    i, j = a + int(p[a:b].argmax()), a + int(C[a:b, 1].argmax())
    R.append(dict(hucre=int(h[a]), puan=round(float(p[i]), 3), goz_ustu=round(float(C[j, 1]), 3), enlem=round(float(la[j]), 4), boylam=round(float(lo[j]), 4), toplam_orada=round(float(C[j, 0]), 3), yakinlik=round(float(C[j, 2]), 3), en_iyi_noktanin_goz_ustu=round(float(C[i, 1]), 3)))
G.yaz(BU / "goz_hucreler.csv", R)
for r in sorted(R, key=lambda r: -r["goz_ustu"])[:8]:
    print(r, kes(r["enlem"], r["boylam"]), adlar.yakinlar(r["enlem"], r["boylam"], 150)[:2])
