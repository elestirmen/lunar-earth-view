"""Makale için betimleyici ek sayılar: hücre puanlarının dağılımı, en iyi noktaların bakış geometrisi (yakın zemin ve ufkun açısı), altı yer.
  python kod/makale/ek_hesap.py   -> ek_hesap.json"""
import csv, json, sys
from pathlib import Path
BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik")]
import numpy as np
import kure, tara as T, saglamlik as G
sys.stdout.reconfigure(encoding="utf-8")
H = kure.oku()
oku = lambda ad: list(csv.DictReader(open(BU.parent / ad, encoding="utf-8-sig")))
A = oku("olcut/olcut_hucreler.csv")
al = lambda k: np.array([float(a[k]) for a in A])
p, la, lo, uf, dy, go, yk, hb = (al(k) for k in ("puan", "enlem", "boylam", "ufuk_km", "dunya_yuk", "gorunme", "yakinlik", "heybet"))
W, Z, D = np.empty(600), np.empty(600), np.empty(600)
def bak(a, o, d0=4e3):
    """Ortalama Dünya yönünde: ufuk açısı, 4 km'ye kadarki zeminin en yüksek açısı, ufuk uzaklığı."""
    r0 = T.R + T.kot(H, a, o)
    az = T.dunya(a, o, r0, 0., 0., 384400.)[0]
    n = T.isin(H, a, o, r0, az, W, Z, D, T.UZAK, 240., T.GOZ, 240.)
    k = int(W[:n].argmax()); m = D[:n] <= d0
    return float(W[k]), float(W[:n][m].max()), float(D[k] / 1000)
B = np.array([bak(a, o) for a, o in zip(la, lo)])
q = lambda v, s=(10, 25, 50, 75, 90): {str(i): round(float(np.percentile(v, i)), 2) for i in s}
c = np.degrees(np.arccos(np.cos(np.radians(la)) * np.cos(np.radians(lo))))
ust = p >= np.quantile(p, .95)
o = dict(hucre=len(p), puan=q(p), en_yuksek=round(float(p.max()), 2), sifir=int((p == 0).sum()), onun_ustu=int((p >= 10).sum()), besin_ustu=int((p >= 5).sum()),
         uste_ufuk=q(B[ust, 0]), uste_yakin=q(B[ust, 1]), uste_uzaklik=q(uf[ust]), uste_say=int(ust.sum()), uste_dunya=q(dy[ust]), uste_gorunme=q(go[ust]), uste_yakinlik=q(yk[ust]), uste_heybet=q(hb[ust]), uste_c=q(c[ust]),
         kusak={f"{a}-{b}": dict(hucre=int(k.sum()), ortanca=round(float(np.median(p[k])), 2), en_yuksek=round(float(p[k].max()), 2)) for a, b in ((60, 70), (70, 80), (80, 90), (90, 101)) for k in [(c >= a) & (c < b)]},
         altida={h: None for h in "abcdef"})
Y = {r["harf"]: r for r in oku("isik/isik_yerler.csv")}
for h, r in Y.items():
    a, o_ = float(r["enlem"]), float(r["boylam"])
    i = int(np.argmin((la - a) ** 2 + ((lo - o_ + 180) % 360 - 180) ** 2))
    u, y, d = bak(a, o_)
    o["altida"][h] = dict(ufuk=round(u, 1), yakin=round(y, 1), ufuk_km=round(d, 1), dunya=float(dy[i]), gorunme=float(go[i]), yakinlik=float(yk[i]), heybet=float(hb[i]), puan=float(p[i]), boy=float(A[i]["boy"]), kot=round(float(T.kot(H, a, o_))))
print(json.dumps(o, ensure_ascii=False, indent=1))
(BU / "ek_hesap.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
