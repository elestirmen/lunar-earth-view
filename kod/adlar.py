"""Verilen noktanın yakınındaki resmî Ay adları (IAU / USGS, Gazetteer of Planetary Nomenclature)."""
import sys
import zipfile

import numpy as np

import tara as T


def tablo():
    b = zipfile.ZipFile(T.VERI / "iau" / "ay.zip").read("MOON_nomenclature_center_pts.dbf")
    n, bas, boy = int.from_bytes(b[4:8], "little"), int.from_bytes(b[8:10], "little"), int.from_bytes(b[10:12], "little")
    A, p, q = {}, 32, 1
    while b[p] != 0x0D:
        ad, en = b[p:p + 11].split(b"\0")[0].decode(), b[p + 16]
        A[ad] = (q, q + en)
        p, q = p + 32, q + en
    al = lambda i, k: b[bas + i * boy + A[k][0]:bas + i * boy + A[k][1]].decode("utf-8", "replace").strip()
    return A, [{k: al(i, k) for k in A} for i in range(n)]


def yakinlar(la, lo, km=90, harfli=False):
    _, Q = tablo.d if hasattr(tablo, "d") else setattr(tablo, "d", tablo()) or tablo.d
    r = []
    for a in Q:
        p, q, cap = float(a["center_lat"]), float(a["center_lon"]), float(a["diameter"] or 0)
        d = T.R / 1000 * np.arccos(np.clip(np.sin(la * T.rad) * np.sin(p * T.rad) + np.cos(la * T.rad) * np.cos(p * T.rad) * np.cos((q - lo) * T.rad), -1, 1))
        if d < max(km, cap / 2) and (harfli or "Satellite" not in a["type"]):
            r.append((round(float(d)), a["name"], a["type"].split(",")[0], round(cap), round(p, 1), round((q + 180) % 360 - 180, 1)))
    return sorted(r)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for k in sys.argv[1:]:
        la, lo = map(float, k.split(","))
        print(k, "->", "; ".join(f"{n} ({t} {c} km) {d} km" for d, n, t, c, _, _ in yakinlar(la, lo)[:7]))
