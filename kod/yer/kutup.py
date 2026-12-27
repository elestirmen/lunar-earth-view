"""Hesap 2: güney kutbuna en çok 6° uzaklıkta, yaklaşık 1 km aralıkla inilebilir noktalarda görünürlük ve manzara (60 m'lik model).
  python kod/yer/kutup.py      -> veri/yer/kutup.npz (yarıda kalırsa sürdürür)
  python kod/yer/kutup.py ek   -> kutup_ek.npz: aday bölgelerin 6°'den uzakta kalan kısımları"""
import json
import math
import sys
import time
from pathlib import Path

BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik")]
import numpy as np
from scipy import ndimage as ndi

import gok
import isik as I
import tara as T
import yakin as Y


def pencere(km=184.0, yari=187.0):
    """Güney kutbunun çevresi, 60 m. Merkez tam kutup alınmaz: orada azimut belirsiz olduğu için pencere sınırı yanlış çıkıyor."""
    F, K = Y.pencere(-89.99, 0.0, yari, 16)
    y0, y1, x0, x1 = K[4] - K[1], K[4] - K[1] - F.shape[0], K[2] - K[4], K[2] - K[4] + F.shape[1]
    assert min(y0, -y1, -x0, x1) * K[3] / 1000 > km, "pencere kutbun çevresini tam kaplamıyor"
    return F, K


def egim(F, px=60.0, enlem_olcek=None):
    """Hücre eğimi (derece); enlem_olcek: kutup izdüşümünün büyütme katsayısı."""
    gy, gx = np.gradient(F, px)
    return np.degrees(np.arctan(np.hypot(gx, gy) * (1.0 if enlem_olcek is None else enlem_olcek)))


def inilebilir(E, sinir=10.0, px=60.0, r=100.0):
    n = int(r / px)
    a = np.hypot(*np.mgrid[-n - 1:n + 2, -n - 1:n + 2]) * px <= r
    return ndi.maximum_filter(E, footprint=a) < sinir


def izgara(F, K):
    """Hücre ortalarının enlem ve boylamı, kutuptan uzaklık (km)."""
    i, j = np.mgrid[0:F.shape[0], 0:F.shape[1]].astype(np.float64)
    y, x = K[4] - i - K[1], j + K[2] - K[4]
    r = np.hypot(x, y) * K[3]
    c = 2 * np.arctan(r / 2 / T.R)
    return -(90 - np.degrees(c)), np.degrees(np.arctan2(x, y)), x * K[3] / 1000, y * K[3] / 1000


def main(ek=False):
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    F, K = pencere(222.0, 225.0) if ek else pencere()
    la, lo, X, Y_ = izgara(F, K)
    # izdüşüm kutuptan uzaklaştıkça büyütür: gerçek uzunluk = harita uzunluğu x (1 + sin|enlem|) / 2; eğim bunun tersiyle çarpılır
    E = egim(F, 60.0, 2 / (1 + np.sin(np.radians(-la))))
    if ek:
        dis = np.zeros(la.shape, bool)
        for q in json.loads((BU / "bolgeler.json").read_text(encoding="utf-8"))["bolge"].values():
            P = np.array(q["kose_km"])
            dis |= (X >= P[:, 0].min()) & (X <= P[:, 0].max()) & (Y_ >= P[:, 1].min()) & (Y_ <= P[:, 1].max())
    G = inilebilir(E) & ((la > -84) & dis if ek else la <= -84)
    print("6° içinde inilebilir alan payı", round(float(G.sum() / (la <= -84).sum()), 3), round(time.time() - t0), "sn", flush=True)
    b = 17
    n, m = F.shape[0] // b, F.shape[1] // b
    g = G[:n * b, :m * b].reshape(n, b, m, b).transpose(0, 2, 1, 3).reshape(n, m, -1)
    u = np.hypot(*(np.mgrid[0:b, 0:b] - b // 2)).ravel()
    s = np.where(g, u, 99).argmin(2)
    v = g.any(2)
    p, q = np.nonzero(v)
    i, j = p * b + s[p, q] // b, q * b + s[p, q] % b
    P = dict(la=la[i, j], lo=lo[i, j], x=X[i, j], y=Y_[i, j], z=F[i, j].astype(float), egim=E[i, j])
    print(len(i), "nokta", flush=True)
    H, L = np.asarray(np.load(T.VERI / "kure64.npy", mmap_mode="r")), gok.seri(4)
    f = T.VERI / "yer" / ("kutup_ek.npz" if ek else "kutup.npz")
    C = np.load(f)["C"] if f.exists() else np.full((len(i), 7), np.nan)
    k = np.random.default_rng(0).permutation(len(i))
    k = k[~np.isfinite(C[k, 0])]
    for a in range(0, len(k), 4000):
        r = k[a:a + 4000]
        C[r, :2] = I.ortalama_gorunme(F, K, H, P["la"][r], P["lo"][r], L, 180, 60.0, .02)
        C[r, 2:] = I.hepsi(F, K, H, P["la"][r], P["lo"][r], P["z"][r], gok.seri(2), 60.0, .03, False)[0]
        np.savez(f, C=C, **P)
        print(a + len(r), len(k), round(time.time() - t0), "sn", flush=True)


if __name__ == "__main__":
    main(len(sys.argv) > 1)
