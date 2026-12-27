"""Panorama kareleri arasındaki yön farkı, yalnız fotoğraflardan (yükseklik modeli kullanılmaz).
  python kod/sinama/yonler.py   -> veri/apollo/ciftler.json: [{a, b, aci, uyum, ikinci}]  (aci = b'nin yönü - a'nın yönü, derece)
Her karede ufkun hemen altındaki 0,2-5°'lik uzak arazi şeridi ufka göre düzeltilir; iki karenin şeritleri yatay kaydırılarak en yüksek bağıntı aranır.
Nokta eşleştirme (SIFT) denendi: noktaların çoğu yakın zeminde, kamera dönerken yer de değiştirdiği için dönme 2°'den çok bozuluyor; uzak arazide ise yeterli nokta yok."""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi

import secim
import ufuk_cikar as U

F_MM, ADIM, DERIN = 61.1, .05, np.arange(.2, 5.0, .06)


def serit(ad, y, q, egim, yatik):
    """(derinlik, azimut) şeridi; azimut kameranın baktığı yöne göre -30..30°. Seçilmeyen sütunlar nan."""
    import karsilastir as C
    g = U.oku(ad)
    h, w = g.shape
    x, k = np.arange(w), np.zeros(w, bool)
    for a, b in secim.aralik(ad):
        k |= (x >= a / 372 * w) & (x <= b / 372 * w)
    k &= C.temiz(y[:w])
    f, cx, cy = q["aralik"] / 10 * F_MM, w / 2 + q["cx"], h / 2 + q["cy"]
    az, _ = C.isinlar(x[k].astype(float), y[:w][k].astype(float), f, cx, cy, 0.0, egim, yatik)
    a = np.arange(-30, 30, ADIM)
    s = np.argsort(az)
    X, Y = np.interp(a, az[s], x[k][s], left=np.nan, right=np.nan), np.interp(a, az[s], y[:w][k][s], left=np.nan, right=np.nan)
    en = np.min(np.abs(a[:, None] - az[s][::8][None]), 1) > .5
    X[en] = np.nan
    v = ndi.map_coordinates(ndi.gaussian_filter(g, 2), [np.nan_to_num(Y + np.radians(DERIN)[:, None] * f, nan=-9), np.broadcast_to(np.nan_to_num(X, nan=-9), (len(DERIN), len(a)))], order=1, cval=0)
    v = np.where(np.isfinite(X) & (Y + np.radians(DERIN)[:, None] * f < h - 80), v, np.nan)
    m = np.isfinite(v)
    z = np.where(m, v, 0)
    n = np.maximum(ndi.gaussian_filter(m.astype(float), (6, 30)), 1e-3)
    o = ndi.gaussian_filter(z, (6, 30)) / n
    return np.where(m, (v - o) / np.maximum(o, 8), np.nan)


@njit(cache=True, parallel=True)
def _tara(A, B, K, enaz):
    n, r = A.shape[1], np.full(len(K), -2.0)
    for q in prange(len(K)):
        k = K[q]
        a0, b0, w = max(k, 0), max(-k, 0), n - abs(k)
        s = u = v = uu = vv = uv = 0.0
        for i in range(A.shape[0]):
            for j in range(w):
                x, y = A[i, a0 + j], B[i, b0 + j]
                if x == x and y == y:
                    s += 1
                    u += x
                    v += y
                    uu += x * x
                    vv += y * y
                    uv += x * y
        if s >= enaz:
            r[q] = (uv - u * v / s) / np.sqrt(max((uu - u * u / s) * (vv - v * v / s), 1e-12))
    return r


def kaydir(A, B, enaz=9.0):
    """B(az - k) ile A(az) en iyi k: b'nin yönü - a'nın yönü. Dönen: açı, bağıntı, 2°'den uzaktaki en iyi ikinci bağıntı."""
    K = np.arange(-int(40 / ADIM), int(40 / ADIM) + 1, 2)
    r = _tara(A, B, K, enaz / ADIM * len(DERIN) * .6)
    if r.max() < -1:
        return None
    i = int(r.argmax())
    return K[i] * ADIM, float(r[i]), float(max(r[np.abs(K - K[i]) * ADIM > 2].max(), 0))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d, ar = np.load(U.K / "ufuk.npz"), json.loads((U.K / "arti.json").read_text())
    R = {a["kare"]: a for a in csv.DictReader(open(Path(__file__).resolve().parent / "ilk" / "sinama_kareler.csv", encoding="utf-8-sig"))}     # eğim ve yatıklık ilk uydurmadan (şerit ufka göre düzeldiği için etkisi küçük)
    e = lambda v: (float(v) + 180) % 360 - 180
    L = [(str(a), str(s), y) for a, s, y in zip(d["ad"], d["durak"], d["y"]) if secim.aralik(str(a)) and str(s) != "A"]
    with ThreadPoolExecutor(8) as h:
        S = list(h.map(lambda t: serit(t[0], t[2], ar[t[0].split("-")[1]], e(R[t[0]]["egim_59 m"]), e(R[t[0]]["yatik_59 m"])), L))
    no, C = [int(a[-5:]) for a, _, _ in L], []
    for i in range(len(L)):
        k = [n for n, t in zip(no, L) if t[1] == L[i][1]]
        for j in range(i + 1, len(L)):                                              # çekim sırasında en çok 6 kare ara ya da panoramanın başı ile sonu
            if L[i][1] == L[j][1] and (no[j] - no[i] <= 6 or (no[i] - min(k)) + (max(k) - no[j]) <= 3):
                C.append((i, j))
    K = [kaydir(S[i], S[j]) for i, j in C]
    E = [dict(a=L[i][0], b=L[j][0], aci=round(k[0], 2), uyum=round(k[1], 3), ikinci=round(k[2], 3)) for (i, j), k in zip(C, K) if k and k[1] >= .45 and k[2] < .75 * k[1]]
    (U.K / "ciftler.json").write_text(json.dumps(E))
    print(len(L), "kare,", len(E), "güvenilir çift; çifti olan kare", len({x for q in E for x in (q["a"], q["b"])}), "| uyum ortancası", round(float(np.median([q["uyum"] for q in E])), 2))
    for s in "123456789":
        k = {a for a, t, _ in L if t == s}
        q = [x for x in E if x["a"] in k]
        print(s, len(k), "kare", len(q), "çift, çiftsiz:", [a[-5:] for a in sorted(k - {y for x in q for y in (x["a"], x["b"])})])


if __name__ == "__main__":
    main()
