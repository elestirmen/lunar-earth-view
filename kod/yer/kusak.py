"""Hesap 1: kenar kuşağında, manzarası iyi yerlere inilebiliyor mu? İnilebilir hücre: eğimi 10°'den az; yürüyüş: 20°'den az eğimli hücrelerden en çok 2 km.
  python kod/yer/kusak.py          -> veri/yer/kusak.npz, kusak_hucreler.csv (237 m, bütün adaylar)
  python kod/yer/kusak.py denetim  -> denetim_kaba.json (60 yerde 237 m ile 60 m karşılaştırması)"""
import csv
import json
import math
import sys
import time
from pathlib import Path

BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik")]
import numpy as np
from numba import njit, prange

import gok
import isik as I
import saglamlik as G
import tara as T
import yakin as Y

rad = T.rad


@njit(cache=True)
def ulas(F, K, H, la, lo, adim, inis_r, menzil=2000.0):
    """En kısa yürüyüş yoluyla ulaşılan inilebilir hücre var mı? Nokta çevresinde adim aralıklı düz ızgara kurulur; dönen: yol (m), yoksa -1."""
    n = int(menzil / adim) + 2
    N = 2 * n + 1
    Z = np.empty((N + 2, N + 2))
    for i in range(N + 2):
        for j in range(N + 2):
            y, x = (n + 1 - i) * adim, (j - n - 1) * adim
            p, q = T._nokta(la * rad, lo * rad, math.atan2(x, y), math.hypot(x, y) / T.R)
            Z[i, j] = I.kot3(F, K, H, p, q)
    E = np.empty((N, N))
    for i in range(N):
        for j in range(N):
            E[i, j] = math.atan(math.hypot(Z[i + 1, j + 2] - Z[i + 1, j], Z[i, j + 1] - Z[i + 2, j + 1]) / (2 * adim)) / rad
    r = int(inis_r / adim)
    U = np.full((N, N), 1e9)
    U[n, n] = 0.0
    bitti = np.zeros((N, N), np.bool_)
    while True:                                                     # Dijkstra (ızgara küçük olduğu için düz arama)
        m, a, b = 1e9, -1, -1
        for i in range(N):
            for j in range(N):
                if not bitti[i, j] and U[i, j] < m:
                    m, a, b = U[i, j], i, j
        if a < 0 or m > menzil:
            return -1.0
        bitti[a, b] = True
        if a - r >= 0 and b - r >= 0 and a + r < N and b + r < N:
            iyi = True
            for i in range(a - r, a + r + 1):
                for j in range(b - r, b + r + 1):
                    if math.hypot(i - a, j - b) * adim <= inis_r and E[i, j] >= 10:
                        iyi = False
            if iyi:
                return m
        for i in range(max(a - 1, 0), min(a + 2, N)):
            for j in range(max(b - 1, 0), min(b + 2, N)):
                if not bitti[i, j] and E[i, j] < 20:
                    d = m + adim * math.hypot(i - a, j - b)
                    if d < U[i, j]:
                        U[i, j] = d


@njit(cache=True, parallel=True)
def hepsi(F, K, H, la, lo, adim, inis_r):
    C = np.empty(la.shape[0])
    for i in prange(la.shape[0]):
        C[i] = ulas(F, K, H, la[i], lo[i], adim, inis_r)
    return C


def main():
    t0 = time.time()
    d = {k: v for k, v in np.load(T.VERI / "isik" / "aday.npz").items()}
    C = np.load(T.VERI / "isik" / "tarama.npz")["C"]
    la, lo, z, p, h = (d[k] for k in ("la", "lo", "z", "p", "h"))
    H = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5
    f = T.VERI / "yer" / "yol.npy"
    if not f.exists():
        k = np.nonzero(p > .02)[0]
        yol = np.full(len(la), np.nan, np.float32)
        yol[k] = hepsi(*I.BOS, H, la[k].astype(float), lo[k].astype(float), 237.0, 100.0)
        np.save(f, yol)
    yol = np.load(f)
    print("yol", round(time.time() - t0), "sn; inilebilen aday payı", round(float((yol[np.isfinite(yol)] >= 0).mean()), 3), flush=True)
    bas = np.nonzero(np.r_[True, h[1:] != h[:-1]])[0]
    son = np.r_[bas[1:], len(h)]
    uy = yol >= 0
    L, parca = gok.seri(2), 40
    while True:                                                     # koşulu sağlayan adaylarla ışıklı puanın en iyisi; hesaplanmamış olup geçebilecek aday kalmayana kadar
        sec = []
        for a, b in zip(bas, son):
            v = np.where(uy[a:b], np.nan_to_num(C[a:b, 1], nan=0), 0)
            en = v.max()
            k = a + np.nonzero(uy[a:b] & ~np.isfinite(C[a:b, 1]) & (p[a:b] * .6 > max(en, .02)))[0]
            if len(k):
                sec.append(k[:parca])
        if not sec:
            break
        q = np.concatenate(sec)
        for i in range(0, len(q), 20000):
            r = q[i:i + 20000]
            C[r] = I.hepsi(*I.BOS, H, la[r].astype(float), lo[r].astype(float), z[r].astype(float), L, 240.0, .03, False)[0]
        print(len(sec), "hücre", len(q), "aday", round(time.time() - t0), "sn", flush=True)
        parca = min(parca * 2, 1000)
    np.savez(T.VERI / "yer" / "kusak.npz", C=C)
    R = []
    for a, b in zip(bas, son):
        v = np.nan_to_num(C[a:b, 1], nan=0)
        w = np.where(uy[a:b], v, -1)
        i, j = a + int(v.argmax()), a + int(w.argmax())
        k = a + int(np.where(uy[a:b], p[a:b], -1).argmax())
        R.append(dict(hucre=int(h[a]), enlem=round(float(la[j]), 4), boylam=round(float((lo[j] + 180) % 360 - 180), 4), isikli=round(float(v.max()), 3), en_iyiye_inilir=int(uy[i]), isikli_gezi=round(float(max(w.max(), 0)), 3), yol_m=round(float(yol[j])) if uy[j] else "", isiksiz=round(float(p[a]), 3), isiksiz_gezi=round(float(p[k]) if uy[k] else 0.0, 3)))
    G.yaz(BU / "kusak_hucreler.csv", R)
    x, y = np.array([r["isikli"] for r in R]), np.array([r["isikli_gezi"] for r in R])
    m = x > .5
    from scipy.stats import spearmanr
    o = dict(hucre=len(R), isikli_05_ustu=int(m.sum()), en_iyi_noktaya_inilir=round(float(np.mean([r["en_iyiye_inilir"] for r, k in zip(R, m) if k])), 3), gezi_oran_ortanca=round(float(np.median(y[m] / x[m])), 3), gezi_oran_y10=round(float(np.percentile(y[m] / x[m], 10)), 3), baginti=round(float(spearmanr(x, y)[0]), 3), gezi_en_yuksek=round(float(y.max()), 2), gezi_sifir=int((y[m] == 0).sum()), sure=round(time.time() - t0))
    print(json.dumps(o, ensure_ascii=False, indent=1))
    (BU / "kusak_sonuc.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")


def denetim():
    H64, H = np.asarray(np.load(T.VERI / "kure64.npy", mmap_mode="r")), np.load(T.VERI / "kure128.npy").astype(np.float32) * .5
    A = list(csv.DictReader(open(BU.parent / "isik" / "isik_ince.csv", encoding="utf-8-sig")))
    son = []
    for a in A:
        la, lo = float(a["enlem"]), float(a["boylam"])
        kaba = hepsi(*I.BOS, H, np.array([la]), np.array([lo]), 237.0, 100.0)[0]
        F = None
        for _, f in sorted((abs(float(f.stem.split("_")[0]) - la) + abs((float(f.stem.split("_")[1]) - lo + 180) % 360 - 180) * math.cos(la * rad), f) for f in (T.VERI / "pencere").glob("*.npz"))[:4]:
            F, K = Y.pencere(*(float(v) for v in f.stem.split("_")))
            y, x = Y.satir_sutun(K, la, lo)
            if 40 < y < F.shape[0] - 40 and 40 < x < F.shape[1] - 40:
                break
            F = None
        if F is None:
            print("pencere yok", la, lo)
            continue
        ince = hepsi(F, K, H64, np.array([la]), np.array([lo]), 60.0, 100.0)[0]
        son.append(dict(kume=a["kume"], enlem=la, boylam=lo, isikli=float(a["ince_isikli"]), yol_237=round(float(kaba)), yol_60=round(float(ince))))
    k, i = np.array([s["yol_237"] >= 0 for s in son]), np.array([s["yol_60"] >= 0 for s in son])
    o = dict(yer=len(son), uyusma=round(float((k == i).mean()), 3), gecti=bool((k == i).mean() >= .8), kaba_var=int(k.sum()), ince_var=int(i.sum()), yalniz_kaba=int((k & ~i).sum()), yalniz_ince=int((i & ~k).sum()), yerler=son)
    print({q: v for q, v in o.items() if q != "yerler"})
    (BU / "denetim_kaba.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    denetim() if len(sys.argv) > 1 else main()
