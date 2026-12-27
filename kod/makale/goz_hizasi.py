"""Puanın ne kadarı göz hizasının üstündeki araziden geliyor? Aynı puan, yalnız 0°'nin üstünde kalan uzak arazi sayılarak bütün adaylarda yeniden hesaplanır
(tanım değişmez, betimleyici ayrıştırma).
  python kod/makale/goz_hizasi.py [saniye]  -> veri/makale/goz.npz (yarıda kalırsa sürdürür), goz_hizasi.json"""
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("NUMBA_NUM_THREADS", "14")
BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik")]
import math
import numpy as np
from numba import njit, prange
import gok, tara as T
sys.stdout.reconfigure(encoding="utf-8")
Y_, N = 11, 23

@njit(cache=True)
def ara(V, x):
    x = min(max(x + Y_, 0.0), 2 * Y_ - .001)
    i = int(x)
    return V[i] * (1 - x + i) + V[i + 1] * (x - i)

@njit(cache=True, parallel=True)
def hepsi(H, la, lo, z0, L):
    n = la.shape[0]
    C = np.zeros((n, 3), np.float32)
    for i in prange(n):
        W, Z, D = np.empty(600), np.empty(600), np.empty(600)
        r0 = T.R + z0[i]
        az0 = T.dunya(la[i], lo[i], r0, 0.0, 0.0, 384400.0)[0]
        U, A, B = np.empty(N), np.zeros(N), np.zeros(N)
        for j in range(N):
            m = T.isin(H, la[i], lo[i], r0, az0 + j - Y_, W, Z, D, T.UZAK, 240.0, T.GOZ, 240.0)
            k, y = 0, -90.0
            for s in range(m):
                if W[s] > W[k]:
                    k = s
                if D[s] <= 4e3:
                    y = max(y, W[s])
            U[j] = W[k]
            if D[k] > 4e3:
                A[j], B[j] = W[k] - y, max(0.0, W[k] - max(y, 0.0))
        a = b = p = 0.0
        for t in range(L.shape[0]):
            az, al, y = T.dunya(la[i], lo[i], r0, L[t, 0], L[t, 1], L[t, 2])
            x = (az - az0 + 180) % 360 - 180
            if al + y < -12 or abs(x) > Y_ - 1:
                continue
            c = al - y - ara(U, x)
            if c < 0 or c >= 5:
                continue
            tam = True
            for q in (-1.0, -.7, -.35, .35, .7, 1.0):
                if al - y * math.sqrt(1 - q * q) < ara(U, x + q * y):
                    tam = False
                    break
            if tam:
                j = int(round(x)) + Y_
                a += A[j]; b += B[j]; p += 1
        C[i, 0], C[i, 1], C[i, 2] = a / L.shape[0], b / L.shape[0], p / L.shape[0]
    return C

def main(sure):
    t0 = time.time()
    (T.VERI / "makale").mkdir(exist_ok=True)
    f = T.VERI / "makale" / "goz.npz"
    d = np.load(T.VERI / "isik" / "aday.npz")
    la, lo, z, p, h = (d[k] for k in ("la", "lo", "z", "p", "h"))
    C = np.load(f)["C"] if f.exists() else np.full((len(la), 3), np.nan, np.float32)
    H, L = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5, gok.seri(20)
    s = np.nonzero((p > .05) & ~np.isfinite(C[:, 0]))[0]
    s = s[np.random.default_rng(0).permutation(len(s))]
    print(len(s), "aday kaldı", round(time.time() - t0), "sn", flush=True)
    for i in range(0, len(s), 50000):
        if time.time() - t0 > sure:
            break
        k = s[i:i + 50000]
        C[k] = hepsi(H, la[k].astype(float), lo[k].astype(float), z[k].astype(float), L)
        print(i + len(k), round(time.time() - t0), "sn", flush=True)
    np.savez(f, C=C)
    bitti = int(np.isfinite(C[p > .05, 0]).sum()), int((p > .05).sum())
    print("hesaplanan / gereken", bitti)
    if bitti[0] == bitti[1]:
        ozet(C, p, h)

def ozet(C, p, h):
    from scipy.stats import spearmanr
    C = np.nan_to_num(C)
    bas = np.nonzero(np.r_[True, h[1:] != h[:-1]])[0]
    m0, m1 = np.maximum.reduceat(p, bas), np.maximum.reduceat(C[:, 1], bas)
    son = np.r_[bas[1:], len(h)]
    e = np.array([a + int(p[a:b].argmax()) for a, b in zip(bas, son)])
    u = m0 >= np.quantile(m0, .95)
    o = dict(aday=int(len(p)), eski_puanla_fark_ortanca=round(float(np.median(np.abs(C[p > 1, 0] - p[p > 1]))), 3), baginti=round(float(spearmanr(m0, m1)[0]), 3), ust_yuzde5_ortak=round(float((u & (m1 >= np.quantile(m1, .95))).sum() / u.sum()), 3), ust_yuzde10_ortak=round(float(((m0 >= np.quantile(m0, .9)) & (m1 >= np.quantile(m1, .9))).sum() / (m0 >= np.quantile(m0, .9)).sum()), 3),
             goz_ustu_en_yuksek=round(float(m1.max()), 2), goz_ustu_hucre_ortanca=round(float(np.median(m1)), 2), en_iyi_noktada_goz_ustu_payi=dict(hepsi=round(float(np.median((C[e, 1] / np.maximum(C[e, 0], 1e-6))[m0 > .5])), 3), ust5=round(float(np.median((C[e, 1] / np.maximum(C[e, 0], 1e-6))[u])), 3)))
    print(json.dumps(o, ensure_ascii=False, indent=1))
    (BU / "goz_hizasi.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1e9)
