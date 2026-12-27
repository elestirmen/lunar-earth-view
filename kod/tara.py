"""Ortak hesaplar: Dünya'nın gökteki yeri, bir yöndeki kesit, aday noktalar.
ldem_64.img: LOLA LDEM_64 V3.1 (derecede 64 nokta), https://imbrium.mit.edu/DATA/LOLA_GDR/CYLINDRICAL/IMG/LDEM_64.IMG; yalnız ölçütün ilk biçiminde kullanıldı."""
import math
import os
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "8")
import ephem
import numpy as np
from numba import njit

BU = Path(__file__).resolve().parent
VERI = BU.parent / "veri"
R, RD, GOZ, UZAK = 1737400.0, 6371.0, 2.0, 200e3
KOSUL = dict(gorunme_A=.95, gorunme_B=(.20, .80), aciklik=10.0, sirt_km=(10.0, 150.0), dag_m=1500.0, belirgin=1.0, ayri_km=200.0)
C = np.cos
rad, der = math.pi / 180, 180 / math.pi


def yukseklik():
    return np.memmap(VERI / "ldem_64.img", "<i2", "r", shape=(11520, 23040)).astype(np.float32) * .5


def kabartma():
    """Haritaların zemini için seyreltilmiş yükseklik (derecede 8 nokta, m)."""
    return np.load(VERI / "kabartma.npz")["H"].astype(np.float32) * .5


def librasyon(bas="2026/1/1", gun=6798, adim=5.0):
    """18,6 yıl boyunca Dünya'nın Ay'daki alt noktası (derece) ve uzaklığı (km)."""
    m, d0, L = ephem.Moon(), ephem.Date(bas), []
    for t in np.arange(0, gun, adim):
        m.compute(d0 + float(t))
        L.append((m.libration_long * der, m.libration_lat * der, m.earth_distance * 149597870.7))
    return np.array(L)


@njit(cache=True)
def kot(H, la, lo):
    """İki doğrusal ara değer; la, lo derece."""
    n = H.shape[1] / 360.0
    y, x = (90 - la) * n - .5, (lo % 360) * n - .5
    y = min(max(y, 0.0), H.shape[0] - 1.001)
    i, j = int(y), int(math.floor(x))
    u, v, m = y - i, x - j, H.shape[1]
    j0, j1 = j % m, (j + 1) % m
    return (H[i, j0] * (1 - u) + H[i + 1, j0] * u) * (1 - v) + (H[i, j1] * (1 - u) + H[i + 1, j1] * u) * v


@njit(cache=True)
def dunya(la, lo, r0, bl, bb, uz):
    """Alt noktası (bl boylam, bb enlem; derece), uzaklığı uz (km) olan Dünya'nın azimutu, yüksekliği ve yarıçapı (derece)."""
    f, l, F, L = la * rad, lo * rad, bb * rad, bl * rad
    ex, ey, ez = uz * math.cos(F) * math.cos(L), uz * math.cos(F) * math.sin(L), uz * math.sin(F)
    q = r0 / 1000
    ex, ey, ez = ex - q * math.cos(f) * math.cos(l), ey - q * math.cos(f) * math.sin(l), ez - q * math.sin(f)
    d = -math.sin(l) * ex + math.cos(l) * ey
    k = -math.sin(f) * math.cos(l) * ex - math.sin(f) * math.sin(l) * ey + math.cos(f) * ez
    u = math.cos(f) * math.cos(l) * ex + math.cos(f) * math.sin(l) * ey + math.sin(f) * ez
    n = math.sqrt(ex * ex + ey * ey + ez * ez)
    return (math.atan2(d, k) * der) % 360, math.asin(u / n) * der, math.asin(RD / n) * der


@njit(cache=True)
def _nokta(f, l, a, t):
    """(f, l) radyan noktasından a yönünde t radyan ötedeki nokta (derece)."""
    s = math.sin(f) * math.cos(t) + math.cos(f) * math.sin(t) * math.cos(a)
    f2 = math.asin(min(1.0, max(-1.0, s)))
    return f2 * der, (l + math.atan2(math.sin(a) * math.sin(t) * math.cos(f), math.cos(t) - math.sin(f) * s)) * der


@njit(cache=True)
def isin(H, la, lo, r0, az, W, Z, D, uzak=UZAK, ilk=300.0, goz=GOZ, hucre=470.0):
    """Bir yöndeki kesit: açı W (derece), kot Z, uzaklık D. Dönen: adım sayısı."""
    f, l, a, d, n = la * rad, lo * rad, az * rad, 0.0, 0
    e = r0 + goz
    while d < uzak and n < W.shape[0]:
        d += ilk if d < 5000 else max(hucre, .01 * d)
        t = d / R
        p, q = _nokta(f, l, a, t)
        z = kot(H, p, q)
        W[n], Z[n], D[n] = math.atan2((R + z) * math.cos(t) - e, (R + z) * math.sin(t)) * der, z, d
        n += 1
    return n


def adaylar(H, b=4):
    """60-100° kuşağında, yaklaşık 1,9 km'lik karelerin en yüksek hücreleri."""
    Y, X, n = [], [], H.shape[1] / 360
    for i in range(0, H.shape[0], b):
        la = 90 - (i + b / 2) / n
        g = max(b, int(round(b / max(math.cos(la * rad), b / H.shape[1]))))           # sütun genişliği, km olarak sabit kalsın diye
        k = H.shape[1] // g
        lo = (np.arange(k) + .5) * g / n
        c = np.degrees(np.arccos(np.clip(math.cos(la * rad) * C(np.radians(lo)), -1, 1)))
        j = np.nonzero((c >= 60) & (c <= 100))[0]
        if len(j) == 0:
            continue
        s = H[i:i + b, :k * g].reshape(b, k, g).transpose(1, 0, 2).reshape(k, -1)[j]
        q = s.argmax(1)
        Y.append(i + q // g)
        X.append(j * g + q % g)
    Y, X = np.concatenate(Y), np.concatenate(X)
    return 90 - (Y + .5) / n, (X + .5) / n, H[Y, X].astype(float)
