"""Dokuz aday bölgede gezi manzarası: bölge içindeki yüksek noktalardan (yaklaşık 1,9 km'lik karelerin en yükseği), inilebilir bir yere en çok 2 km yürüyüşle bağlı olanlar; 60 m'lik model.
  python kod/yer/bolge_gezi.py   -> bolge_gezi.csv"""
import json
import sys

import numpy as np

import kusak as Q
import kutup
from kusak import G, I, T, gok

sys.stdout.reconfigure(encoding="utf-8")
d = np.load(T.VERI / "isik" / "aday.npz")
la, lo = d["la"], d["lo"]
k = np.nonzero(la < -82)[0]
la, lo = la[k].astype(float), lo[k].astype(float)
q = 2 * T.R * np.tan(np.radians(90 + la) / 2) / 1000
x, y = q * np.sin(np.radians(lo)), q * np.cos(np.radians(lo))
F, K = kutup.pencere(222.0, 225.0)
H, L, R = np.asarray(np.load(T.VERI / "kure64.npy", mmap_mode="r")), gok.seri(2), []
for ad, b in json.loads((Q.BU / "bolgeler.json").read_text(encoding="utf-8"))["bolge"].items():
    P = np.array(b["kose_km"])
    m = (x >= P[:, 0].min()) & (x <= P[:, 0].max()) & (y >= P[:, 1].min()) & (y <= P[:, 1].max())
    a, o = la[m], lo[m]
    z = np.array([I.Y.kot2(F, K, H, p, q_) for p, q_ in zip(a, o)])
    yol = Q.hepsi(F, K, H, a, o, 60.0, 100.0)
    C = I.hepsi(F, K, H, a, o, z, L, 60.0, .03, False)[0]
    u = yol >= 0
    i, j = np.where(u, C[:, 0], -1).argmax(), np.where(u, C[:, 1], -1).argmax()
    R.append(dict(bolge=ad, yuksek_nokta=int(m.sum()), ulasilan=int(u.sum()), isiksiz_gezi=round(float(C[i, 0]), 2), yol_m=int(yol[i]), enlem=round(float(a[i]), 2), boylam=round(float(o[i] if o[i] < 180 else o[i] - 360), 1), yakin_yuzde=round(100 * float(C[i, 3]), 1), isikli_gezi=round(float(C[j, 1]), 2), iyi_an_yuzde=round(100 * float(C[j, 2]), 1), iyi_an_en_yuksek=round(100 * float(C[u, 2].max()), 1), isiksiz_hepsi=round(float(C[:, 0].max()), 2)))
    print(R[-1], flush=True)
G.yaz(Q.BU / "bolge_gezi.csv", R)
