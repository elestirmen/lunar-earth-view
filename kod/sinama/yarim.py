"""Kameranın üç açısı ufkun bir parçasına oturtulur, fark öbür parçada ölçülür (B takımı).
  python kod/sinama/yarim.py   -> yarim.json, yarim.csv
karsilastir.py'nin yazdığı ufuk doğrultuları (fark.npz) kullanılır; oturtma, bu doğrultulara uygulanan üç küçük dönmedir (kameranın üç açısıyla aynı serbestlik)."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

BU = Path(__file__).resolve().parent
K = BU.parents[1] / "veri" / "apollo"
rad = math.pi / 180


def al(S, az):
    k = (az % 360) / 360 * len(S)
    i = np.floor(k).astype(int)
    return S[i % len(S)] * (1 - k + i) + S[(i + 1) % len(S)] * (k - i)


def don(az, el, orta, p):
    """Doğrultuları yön, eğim ve yatıklık kadar (derece) döndürür; orta: karenin baktığı yön."""
    a, e = (az - orta) * rad, el * rad
    x, y, z = np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)
    c, s = math.cos(p[2] * rad), math.sin(p[2] * rad)
    y, z = y * c + z * s, -y * s + z * c
    c, s = math.cos(p[1] * rad), math.sin(p[1] * rad)
    x, z = x * c - z * s, x * s + z * c
    return orta + p[0] + np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    F, H = np.load(K / "fark.npz"), np.load(K / "hesap.npz")
    R = [a for a in csv.DictReader(open(BU / "sinama_kareler.csv", encoding="utf-8-sig")) if a["durak"] != "A"]
    kok = lambda r: float(np.sqrt(np.mean(r ** 2)))
    sat, oz = [], {}
    for m in ("59 m", "237 m", "5 m"):
        for a in R:
            az, el, _, uz = F[f"{a['kare']}|{m}"].astype(float)
            orta = az[len(az) // 2]
            az = orta + (az - orta + 180) % 360 - 180
            S, yf = H[f"{m}|{a['durak']}"][0].astype(float), float(a[f"yon_farki_{m}"])
            alt, ust = np.array([min(-3 - yf, -.01), -20, -20]), np.array([max(3 - yf, .01), 20, 20])      # yön, fotoğraftan bulunanın ±3° çevresinde kalır
            r = lambda p, k: (lambda t: t[1] - al(S, t[0]))(don(az[k], el[k], orta, p))
            q = np.argsort(np.argsort(az)) / len(az)
            e = dict(kare=a["kare"], durak=a["durak"], model=m, genislik=round(float(np.ptp(az)), 1))
            for ad, parca in (("yari", (q < .5, q >= .5)), ("ucte_bir", ((q > 1 / 3) & (q < 2 / 3),))):
                f, u = [], []
                for sina in parca:
                    p = least_squares(r, np.zeros(3), args=(~sina,), bounds=(alt, ust)).x
                    f.append(r(p, sina))
                    u.append(uz[sina])
                f, u = np.concatenate(f), np.concatenate(u) > 3000
                e[f"{ad}_uzak"] = round(kok(f[u]), 3) if u.sum() > 60 else ""
                e[f"{ad}_hepsi"] = round(kok(f), 3)
            t = r(np.zeros(3), np.ones(len(az), bool))
            e["tam_uzak"] = round(kok(t[uz > 3000]), 3) if (uz > 3000).sum() > 60 else ""
            sat.append(e)
        v = {k: np.array([x[k] for x in sat if x["model"] == m and x[k] != ""], float) for k in ("tam_uzak", "yari_uzak", "ucte_bir_uzak")}
        oz[m] = {k: dict(kare=len(x), ortanca=round(float(np.median(x)), 3), y90=round(float(np.percentile(x, 90)), 3), en_buyuk=round(float(x.max()), 2), sinir_0_3_ustu=int((x > .3).sum()), sinir_0_5_ustu=int((x > .5).sum())) for k, x in v.items()}
    with open(BU / "yarim.csv", "w", newline="", encoding="utf-8-sig") as g:
        w = csv.DictWriter(g, sat[0].keys())
        w.writeheader()
        w.writerows(sat)
    (BU / "yarim.json").write_text(json.dumps(oz, ensure_ascii=False, indent=1), encoding="utf-8")
    for m, x in oz.items():
        for k, y in x.items():
            print(m, k, y)
    for m in ("59 m", "237 m"):
        print(m, "yarıda en büyük:", [(x["kare"][-5:], x["durak"], x["yari_uzak"], x["genislik"]) for x in sorted((x for x in sat if x["model"] == m and x["yari_uzak"] != ""), key=lambda x: -x["yari_uzak"])[:8]])


if __name__ == "__main__":
    main()
