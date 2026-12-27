"""Altı yerde iyi zamanların dağılımı: Güneş o sırada nerede, bir kerede kaç gün sürüyor, Ay gününde kaç saat, Dünya'nın evresi.
  python kod/isik/zaman.py   -> isik_zaman.csv
İyi zaman: Dünya'nın tamamı görünüyor, sırta 5 dereceden yakın, en az yarısı aydınlık ve altındaki uzak arazinin en az yarısı güneş alıyor.
Zaman çizelgesi, isik.hepsi aynı yer için tek tek anlarla (her an bir satırlık seri) çağrılarak kurulur."""
import csv
import math
import sys

import numpy as np
from numba import njit, prange

import gok
import isik as I
import tara as T

sys.stdout.reconfigure(encoding="utf-8")


@njit(cache=True, parallel=True)
def cizelge(F, K, H, la, lo, r0, L, parca):
    """Her an için iyi mi (1/0); seri küçük parçalara bölünür, her parça tek başına değerlendirilir."""
    n = L.shape[0]
    C = np.zeros((n, 5))
    for i in prange(n):
        S = np.zeros((6, 6, 5))
        C[i] = np.array(I.yer(F, K, H, la, lo, r0, L[i:i + 1], 240.0, .03, S, False))
    return C


def main():
    H = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5
    L = gok.seri(1)
    R = [r for r in csv.DictReader(open(gok.BU / "isik_yerler.csv", encoding="utf-8-sig"))]
    son, HI = [], {}
    for r in R:
        la, lo = float(r["enlem"]), float(r["boylam"])
        r0 = T.R + T.kot(H, la, lo)
        # Dünya'nın sırta yakın ve yarıdan dolu olduğu anlar dışında hesap gerekmez; hızlı ön eleme
        a = np.array([[*T.dunya(la, lo, r0, *q[:3])[:2], *T.dunya(la, lo, T.R, q[3], q[4], 149.6e6)[:2]] for q in L])
        b, g, e, s = (np.radians(L[:, k]) for k in (1, 0, 4, 3))
        uz = np.degrees(np.arccos(np.clip(np.sin(e) * np.sin(b) + np.cos(e) * np.cos(b) * np.cos(s - g), -1, 1)))
        k = np.nonzero((uz >= 90) & (a[:, 3] > -7))[0]
        C = cizelge(*I.BOS, H, la, lo, r0, L[k], 1)
        iyi = np.zeros(len(L), bool)
        iyi[k] = C[:, 2] > 0
        if iyi.sum() < 20:
            son.append(dict(harf=r["harf"], iyi_yuzde=round(100 * iyi.mean(), 2)))
            print(son[-1])
            continue
        d = np.diff(np.r_[0, iyi.astype(int), 0])
        sure = (np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0]) * 730 / 1440
        gun = len(L) * 730 / 1440
        saat = ((lo - L[:, 3]) / 15 + 12) % 24                                                 # Ay'ın yerel güneş saati (24 saat = 29,5 gün)
        evre = (1 - np.cos(np.radians(uz))) / 2
        HI[r["harf"]] = np.histogram(saat[iyi], np.arange(25))[0] / np.histogram(saat, np.arange(25))[0]
        y = lambda v: "-".join(f"{q:.0f}" for q in np.percentile(v[iyi], [10, 90]))
        son.append(dict(harf=r["harf"], iyi_yuzde=round(100 * iyi.mean(), 2), yilda_gun=round(365.25 * iyi.mean(), 1), kac_kez_yilda=round(len(sure) / gun * 365.25, 1), sure_ortanca_gun=round(float(np.median(sure)), 1), sure_en_uzun_gun=round(float(sure.max()), 1),
                        yerel_saat=y(saat), gunes_yuksekligi=y(a[:, 3]), evre_yuzde=y(100 * evre), evre_en_dolu=round(float(100 * evre[iyi].max())), bosluk_en_uzun_gun=round(float(np.diff(np.nonzero(iyi)[0]).max() * 730 / 1440))))
        print(son[-1], flush=True)
    np.savez(T.VERI / "isik" / "saat.npz", **HI)
    al = list(dict.fromkeys(k for s in son for k in s))
    with open(gok.BU / "isik_zaman.csv", "w", newline="", encoding="utf-8-sig") as g_:
        w = csv.DictWriter(g_, al)
        w.writeheader()
        w.writerows(son)


if __name__ == "__main__":
    main()
