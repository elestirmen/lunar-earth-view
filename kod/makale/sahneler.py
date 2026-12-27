"""Makalenin görünüş şekli için üç sahne: krater kenarı (e), göz hizasının üstündeki dağ (g), güney kutbuna yakın yer (d).
  python kod/makale/sahneler.py e|g|d [en]   -> veri/makale/sahne_<ad>.npz
Güneş ve Dünya konumları JPL Horizons serisinden; Dünya diskinin yüzü ve bulutları DSCOVR EPIC fotoğrafından."""
import csv, json, math, os, sys
from pathlib import Path
os.environ.setdefault("NUMBA_NUM_THREADS", "7")
BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik")]
import ephem
import numpy as np
import bakis as B, gok, isik as I, kure, sahne as S, tara as T, zaman
sys.stdout.reconfigure(encoding="utf-8")
Yr = {r["harf"]: (float(r["enlem"]), float(r["boylam"])) for r in csv.DictReader(open(BU.parent / "isik/isik_yerler.csv", encoding="utf-8-sig"))}
Yr["g"] = (-24.5664, -63.8789)
EN, W, ALT_UST = 40.0, 1240, {"e": (-33.0, 11.0), "g": (-14.0, 30.0), "d": (-33.0, 11.0)}

def merc(w):
    return math.log(math.tan(math.pi / 4 + w * T.rad / 2)) * T.der

def main(ad):
    la, lo = Yr[ad]
    H, L = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5, gok.seri(1)
    r0 = T.R + T.kot(H, la, lo)
    az0 = T.dunya(la, lo, r0, 0., 0., 384400.)[0]
    C = zaman.cizelge(*I.BOS, H, la, lo, r0, L[:6000], 1)                     # ilk 8,3 yıl
    b, g, e, s = (np.radians(L[:6000, k]) for k in (1, 0, 4, 3))
    uz = np.degrees(np.arccos(np.clip(np.sin(e) * np.sin(b) + np.cos(e) * np.cos(b) * np.cos(s - g), -1, 1)))
    evre = (1 - np.cos(np.radians(uz))) / 2
    P = np.array([(*T.dunya(la, lo, r0, *q[:3]), *T.dunya(la, lo, T.R, q[3], q[4], 149.6e6)[:2]) for q in L[:6000]])
    x = (P[:, 0] - az0 + 180) % 360 - 180
    Q = B.Yer(la, lo, az0, ileri_km=46, yan_km=34, H=np.asarray(kure.uzak()))
    A, U = S.ufuk(Q, az0)
    c = P[:, 1] - P[:, 2] - np.interp(x, A - az0, U)
    if ad == "d":
        k = (C[:, 4] > 0) & (C[:, 1] == 0) & (evre > .6)
    else:
        k = C[:, 2] > 0
        k &= C[:, 1] >= .9 * C[:, 0]
    k &= (c > .6) & (c < (4 if ad == "d" else 2.6)) & (np.abs(x) < 5)
    i = np.nonzero(k)[0]
    print(ad, "uygun an", len(i))
    i = i[np.argmin(np.abs(evre[i] - (.8 if ad != "d" else .7)) * 6 + np.abs(x[i]) / 5 + np.abs(c[i] - 1.6) / 2)]
    t = ephem.Date(ephem.Date("2026/1/1") + i * 730 / 1440)
    o = dict(ad=ad, enlem=la, boylam=lo, tarih=str(t), evre=round(float(evre[i]), 3), dunya_az=round(float(P[i, 0]), 2), dunya_yuk=round(float(P[i, 1]), 2), yaricap=round(float(P[i, 2]), 3), sapma=round(float(x[i]), 2), alt_kenar_sirt=round(float(c[i]), 2), gunes_yuk=round(float(P[i, 4]), 1), gunes_dunya=round(float(uz[i]), 1),
             gunes_yone=round(float((P[i, 3] - az0 + 180) % 360 - 180), 1), arazi=round(float(C[i, 0]), 1), aydinlik=round(float(C[i, 1]), 1), yerel_saat=round(float(((lo - L[i, 3]) / 15 + 12) % 24), 1))
    print(o, flush=True)
    Q.isikla(L[i, 3], L[i, 4])
    a, u = ALT_UST[ad]
    ol = W / EN
    Hp = int(round((merc(u) - merc(a)) * ol))
    G, m, _ = S.arazi(Q, EN, W, Hp, merc(u))
    K, bilgi = S.disk(t, la, lo, P[i, 2] / math.cos(P[i, 1] * T.rad) * ol)
    o.update(epic=bilgi["epic"], merc_ust=merc(u), olcek=ol)
    np.savez(T.VERI / "makale" / f"sahne_{ad}.npz", G=G, m=m, K=K, o=json.dumps(o, ensure_ascii=False))
    print(G.shape, float(np.percentile(G[m > .5], 50)), float(G.max()), bilgi, flush=True)

if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(a)
