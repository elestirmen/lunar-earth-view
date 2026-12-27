"""İngilizce sütunlu tablolar -> tables/cells.csv, tables/candidates.csv.gz, tables/south_pole_points.csv.gz
  python kod/makale/tablo_en.py
candidates.csv.gz için bütün hesabın ara dosyaları (veri/isik/aday.npz, veri/makale/goz.npz, veri/yer/kusak.npz, veri/yer/yol.npy) gerekir; yoksa o tablo atlanır."""
import csv, gzip, io, sys
from pathlib import Path
BU = Path(__file__).resolve().parent
A = BU.parent
sys.path.insert(0, str(A))
import numpy as np
import tara as T
sys.stdout.reconfigure(encoding="utf-8")
CIK = A.parent / "tables"
oku = lambda ad: {r["hucre"]: r for r in csv.DictReader(open(A / ad, encoding="utf-8-sig"))}
boy = lambda lo: (np.asarray(lo, float) + 180) % 360 - 180


def hucreler():
    O, G, I, K = oku("olcut/olcut_hucreler.csv"), oku("makale/goz_hucreler.csv"), oku("isik/isik_hucreler.csv"), oku("yer/kusak_hucreler.csv")
    assert O.keys() == G.keys() == I.keys() == K.keys()
    bas = "cell cell_lat cell_lon lat lon S near_share mean_extent disc_visible_share earth_elevation skyline_km S_eye_lat S_eye_lon S_eye S_sun_lat S_sun_lon S_sun favourable_share best_sunlit_point_reachable S_walk S_sun_walk walk_m".split()
    with open(CIK / "cells.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(bas)
        for h, o in O.items():
            g, i, k = G[h], I[h], K[h]
            w.writerow([h, o["h_enlem"], o["h_boylam"], o["enlem"], o["boylam"], o["puan"], o["yakinlik"], o["heybet"], o["gorunme"], o["dunya_yuk"], o["ufuk_km"], g["enlem"], g["boylam"], g["goz_ustu"],
                        i["enlem"], i["boylam"], i["isikli"], i["iyi_zaman"], k["en_iyiye_inilir"], k["isiksiz_gezi"], k["isikli_gezi"], k["yol_m"]])
    print("cells.csv", len(O))


def yaz(ad, bas, S, bicim):
    """Sütunları gzip'li CSV olarak yazar; sonlu olmayan değer boş kalır. Dosyada tarih saklanmaz, aynı girdi aynı baytları verir."""
    with open(CIK / ad, "wb") as h, gzip.GzipFile(filename="", mode="wb", fileobj=h, mtime=0, compresslevel=9) as z, io.TextIOWrapper(z, encoding="utf-8", newline="") as f:
        f.write(",".join(bas) + "\n")
        n = len(S[0])
        for a in range(0, n, 200000):
            P = [[format(v, b) if v == v else "" for v in s[a:a + 200000].tolist()] for s, b in zip(S, bicim)]
            f.write("\n".join(map(",".join, zip(*P))) + "\n")
    print(ad, n)


def kutup():
    d, e = np.load(T.VERI / "yer" / "kutup.npz"), np.load(T.VERI / "yer" / "kutup_ek.npz")
    b = lambda k: np.r_[d[k], e[k]]
    C = b("C")
    yaz("south_pole_points.csv.gz", "lat lon x_km y_km height_m slope_deg within_6deg sun_visible_share earth_visible_share S S_sun favourable_share near_share".split(),
        [b("la"), boy(b("lo")), b("x"), b("y"), b("z"), b("egim"), np.r_[np.ones(len(d["la"]), int), np.zeros(len(e["la"]), int)], C[:, 0], C[:, 1], C[:, 2], C[:, 3], C[:, 4], C[:, 5]],
        [".4f", ".4f", ".2f", ".2f", ".1f", ".1f", "d", ".4f", ".4f", ".3f", ".3f", ".4f", ".4f"])


def adaylar():
    y = [T.VERI / a for a in ("isik/aday.npz", "makale/goz.npz", "yer/kusak.npz", "yer/yol.npy")]
    if not all(a.exists() for a in y):
        print("candidates.csv.gz atlandı: ara dosyalar yok")
        return
    d, g, k, yol = np.load(y[0]), np.load(y[1])["C"], np.load(y[2])["C"], np.load(y[3])
    yaz("candidates.csv.gz", "cell lat lon height_m S S_eye S_sun walk_m".split(), [d["h"], d["la"], boy(d["lo"]), d["z"], d["p"], g[:, 1], k[:, 1], yol], ["d", ".4f", ".4f", ".1f", ".3f", ".3f", ".3f", ".0f"])


if __name__ == "__main__":
    CIK.mkdir(exist_ok=True)
    hucreler(), kutup(), adaylar()
