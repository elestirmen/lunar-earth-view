"""Göz hizasının üstündeki arazi puanı en yüksek on hücrenin 59/60 m'lik modelle denetimi (sahte yükselti var mı?).
  python kod/makale/goz_ince.py   -> goz_ince.csv"""
import csv, sys
from pathlib import Path
BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik")]
import numpy as np
import kure, tara as T, yakin as Y, saglamlik as G
sys.stdout.reconfigure(encoding="utf-8")
R = sorted(csv.DictReader(open(BU / "goz_hucreler.csv", encoding="utf-8-sig")), key=lambda r: -float(r["goz_ustu"]))[:10]
H1, H = kure.oku(), np.asarray(kure.uzak())
W, Z, D = np.empty(4000), np.empty(4000), np.empty(4000)
son = []
for r in R:
    a, o = float(r["enlem"]), float(r["boylam"])
    z1 = T.kot(H1, a, o); az = T.dunya(a, o, T.R + z1, 0., 0., 384400.)[0]
    n = T.isin(H1, a, o, T.R + z1, az, W, Z, D, T.UZAK, 240., T.GOZ, 240.); k = int(W[:n].argmax()); kaba = (W[k], D[k] / 1000, Z[k] - z1)
    m = T._nokta(a * T.rad, o * T.rad, az * T.rad, 8e3 / T.R)
    F, K = Y.pencere(round(m[0], 3), round((m[1] + 180) % 360 - 180, 3), 17)
    z2 = Y.kot2(F, K, H, a, o)
    n = Y.isin2(F, K, H, a, o, T.R + z2, az, W, Z, D); k = int(W[:n].argmax())
    son.append(dict(enlem=a, boylam=o, goz_ustu=float(r["goz_ustu"]), kaba_ufuk=round(float(kaba[0]), 1), kaba_km=round(float(kaba[1]), 1), kaba_boy=round(float(kaba[2])), ince_ufuk=round(float(W[k]), 1), ince_km=round(float(D[k] / 1000), 1), ince_boy=round(float(Z[k] - z2))))
    print(son[-1], flush=True)
G.yaz(BU / "goz_ince.csv", son)
