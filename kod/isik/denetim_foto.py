"""Denetim 5: Apollo 17 panoramalarında ufkun hemen altındaki uzak arazi (3 km'den uzak, ufkun 0,2-4° altı): hesapta gölgede olan yerler fotoğrafta da karanlık mı?
  python kod/isik/denetim_foto.py   -> denetim_foto.json, veri/isik/foto.npz
Panorama saatleri Apollo Lunar Surface Journal görüntü listesinden (uçuş saati; UTC = 7 Aralık 1972 02:53 + uçuş saati)."""
import csv
import json
import math
import sys

import ephem
import numpy as np
from numba import njit, prange

import gok
sys.path.insert(0, str(gok.BU.parent / "sinama"))
import bakis as B
import isik as I
import kure
import secim
import sekil as S
import tara as T
import ufuk_cikar as U
import yakin as Y

SAAT = {"1": "122:26:14", "2": "143:22:04", "3": "144:53:05", "4": "145:49:03", "5": "146:48:44", "6": "165:34:03", "7": "166:26:19", "8": "167:07:20", "9": "168:20:42"}
DAZ, DER = .25, np.arange(.2, 4.01, .2)


def gunes_yeri(gs):
    h, m, s = (int(v) for v in gs.split(":"))
    b, e, uz, sb, se = B.an(ephem.Date(ephem.Date("1972/12/7 02:53:00") + h / 24 + m / 1440 + s / 86400))
    return sb, se


@njit(cache=True, parallel=True)
def serit(F, K, H, la, lo, r0, sb, se, n_az, der):
    """(azimut, derinlik) -> 1 aydınlık, 0 gölge, -1 yok ya da 3 km'den yakın; ve ufuk açısı, geliş açısının kosinüsü."""
    A, G, UF = np.full((n_az, len(der)), -1.0), np.zeros((n_az, len(der))), np.zeros(n_az)
    for i in prange(n_az):
        W, Z, D = np.empty(4000), np.empty(4000), np.empty(4000)
        az = i * 360.0 / n_az
        n = Y.isin2(F, K, H, la, lo, r0, az, W, Z, D, 1.5)
        k = int(np.argmax(W[:n]))
        UF[i] = W[k]
        for j in range(len(der)):
            h, q = W[k] - der[j], 0
            while W[q] < h:
                q += 1
            if D[q] < 3000:
                continue
            pa, po = T._nokta(la * T.rad, lo * T.rad, az * T.rad, D[q] / T.R)
            z = I.kot3(F, K, H, pa, po)
            b = 60.0 / T.R * T.der
            kx = b / math.cos(pa * T.rad)
            gx = (I.kot3(F, K, H, pa, po + kx) - I.kot3(F, K, H, pa, po - kx)) / 120
            gy = (I.kot3(F, K, H, pa + b, po) - I.kot3(F, K, H, pa - b, po)) / 120
            ga, ge, _ = T.dunya(pa, po, T.R, sb, se, 149.6e6)
            cg = math.cos(ge * T.rad)
            c = (-gx * cg * math.sin(ga * T.rad) - gy * cg * math.cos(ga * T.rad) + math.sin(ge * T.rad)) / math.sqrt(1 + gx * gx + gy * gy)
            G[i, j] = c
            A[i, j] = 1.0 if c > 0 and ge > I.ufuk_yonu(F, K, H, pa, po, T.R + z + .5, ga, 60.0, .01) else 0.0
    return A, G, UF


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    g = B.gunes(20.19, 30.75, *B.an("1972/12/11 21:56")[3:])
    print("11 Aralık 1972 21:56: hesap yükseklik, azimut", [round(v, 1) for v in g[::-1]], "| ALSJ 14,3 ve 96,2")
    H = np.load(T.VERI / "kure64.npy", mmap_mode="r")
    H = np.asarray(H)
    F, K = Y.pencere(20.19, 30.75, 45.0)
    R = [a for a in csv.DictReader(open(gok.BU.parent / "sinama" / "sinama_kareler.csv", encoding="utf-8-sig")) if a["durak"] != "A"]
    ar = json.loads((U.K / "arti.json").read_text())
    V, son, sak = {}, [], {}
    for s, t in SAAT.items():
        la, lo, r0 = secim.YER[s]
        V[s] = serit(F, K, H, la, lo, r0, *gunes_yeri(t), int(360 / DAZ), DER)
    for a in R:
        A, G, UF = V[a["durak"]]
        im = U.oku(a["kare"])
        h, w = im.shape
        q = ar[a["kare"].split("-")[1]]
        f, cx, cy = q["aralik"] / 10 * S.C.F_MM, w / 2 + q["cx"], h / 2 + q["cy"]
        az = np.arange(len(UF)) * DAZ
        AZ, DE = np.meshgrid(az, DER, indexing="ij")
        x, y = S.ters(AZ, UF[:, None] - DE, f, cx, cy, *(float(a[f"{p}_59 m"]) for p in ("yon", "egim", "yatik")))
        k = np.isfinite(x) & (x > 100) & (x < w - 100) & (y > 100) & (y < h - 100) & (A >= 0)
        sut = np.zeros_like(k)
        for b, e in secim.aralik(a["kare"]):
            sut |= (x >= b / 372 * w) & (x <= e / 372 * w)
        k &= sut
        if k.sum() < 100:
            continue
        im = S.ndi.uniform_filter(im, 15)
        p = im[y[k].astype(int), x[k].astype(int)]
        c, ge = A[k], G[k]
        sak[a["kare"]] = np.stack([AZ[k], DE[k], p, c, ge]).astype(np.float32)
        ay, go = p[c == 1], p[c == 0]
        e = dict(kare=a["kare"], durak=a["durak"], nokta=int(k.sum()), golge_pay=round(float((c == 0).mean()), 3))
        if min(len(ay), len(go)) >= 20:
            r = S.ndi.rankdata if hasattr(S.ndi, "rankdata") else __import__("scipy.stats", fromlist=["rankdata"]).rankdata
            u = r(np.r_[ay, go])[:len(ay)].sum() - len(ay) * (len(ay) + 1) / 2
            e.update(auc=round(float(u / len(ay) / len(go)), 3), cift=len(ay) * len(go))
        son.append(e)
    np.savez_compressed(T.VERI / "isik" / "foto.npz", **sak)
    q = [e for e in son if "auc" in e]
    ozet = dict(kare=len(son), nokta=sum(e["nokta"] for e in son), golge_payi=round(sum(e["nokta"] * e["golge_pay"] for e in son) / sum(e["nokta"] for e in son), 3), auc_kare=len(q),
                auc=round(float(np.average([e["auc"] for e in q], weights=[e["cift"] for e in q])), 3), auc_ortanca=round(float(np.median([e["auc"] for e in q])), 3))
    ozet["durak"] = {s: dict(gunes=[round(v, 1) for v in B.gunes(*secim.YER[s][:2], *gunes_yeri(SAAT[s]))[::-1]], golge_payi=round(sum(e["nokta"] * e["golge_pay"] for e in son if e["durak"] == s) / max(1, sum(e["nokta"] for e in son if e["durak"] == s)), 3), auc=[(e["kare"][-5:], e["auc"]) for e in q if e["durak"] == s]) for s in SAAT}
    print(json.dumps({k: v for k, v in ozet.items() if k != "durak"}, ensure_ascii=False))
    for s, v in ozet["durak"].items():
        print(s, v)
    (gok.BU / "denetim_foto.json").write_text(json.dumps(dict(ozet=ozet, kare=son), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
