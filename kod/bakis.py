"""Ay yüzeyinde duran birinin gözünden, yükseklik modelinden hesaplanan görünüş.
İki katman: gözlemcinin çevresinde ince ızgara (SLDEM2015 ya da LOLA 60 m, 30 m'ye ara değerle), uzakta seyrek model. Işık, gölge ve bakış yuvarlak Ay üstünde, düşey abartma yok.
Kare: yatayda azimut, düşeyde yükseklik açısı (Mercator; daireler daire kalır)."""
import math
import sys

import ephem
import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi

import tara as T
import yakin as Y

R, rad, der = T.R, T.rad, T.der


# ---- gök
def an(tarih):
    """Tarih (UTC) -> Dünya'nın alt noktası (boylam, enlem), uzaklığı (km), Güneş'in alt noktası (boylam, enlem)."""
    m = ephem.Moon()
    m.compute(ephem.Date(tarih))
    return m.libration_long * der, m.libration_lat * der, m.earth_distance * 149597870.7, (90 - m.colong * der + 180) % 360 - 180, m.subsolar_lat * der


def gunes(la, lo, sb, se):
    """Güneş'in azimutu ve yüksekliği (derece)."""
    return T.dunya(la, lo, R, sb, se, 149.6e6)[:2]


def ay_alti(tarih):
    """Dünya'da Ay'ın tam tepede olduğu nokta (enlem, boylam): Ay'dan görünen Dünya diskinin merkezi. Ve Güneş'in tepede olduğu nokta."""
    d, r = ephem.Date(tarih), []
    g = ephem.Observer()
    g.lon, g.lat = "0", "0"
    g.date = d
    st = g.sidereal_time()
    for c in (ephem.Moon(), ephem.Sun()):
        c.compute(d, epoch=d)
        r.append((c.g_dec * der, ((c.g_ra - st) * der + 180) % 360 - 180))
    return r


# ---- arazi
@njit(cache=True, parallel=True)
def _izgara(F, K, H, la, lo, az, n, m, px, y0):
    """Yerel ızgara: +y bakış yönü, +x sağ; satır 0 en yakın. Kenarı px metre."""
    Z = np.zeros((n, m), np.float32)
    for i in prange(n):
        for j in range(m):
            y, x = y0 + i * px, (j - (m - 1) / 2) * px
            p, q = T._nokta(la * rad, lo * rad, az * rad + math.atan2(x, y), math.hypot(x, y) / R)
            Z[i, j] = Y.kot2(F, K, H, p, q)
    return Z


@njit(cache=True, parallel=True)
def _golge(Z, px, ga, ge, y0, uz=70e3):
    """Güneş'in açık kalan payı (0-1): ga bakış yönüne göre azimut, ge yükseklik (derece). Güneş diski 0,53°."""
    n, m = Z.shape
    S = np.ones((n, m), np.float32)
    dy, dx = math.cos(ga * rad), math.sin(ga * rad)
    te = math.tan(ge * rad)
    for i in prange(n):
        for j in range(m):
            z0, d, e = Z[i, j], 0.0, -90.0
            while d < uz:
                d += px * (1 + d / 4000)
                a, b = i + dy * d / px, j + dx * d / px
                if a < 0 or b < 0 or a >= n - 1 or b >= m - 1:
                    break
                a0, b0 = int(a), int(b)
                u, v = a - a0, b - b0
                q = (Z[a0, b0] * (1 - u) + Z[a0 + 1, b0] * u) * (1 - v) + (Z[a0, b0 + 1] * (1 - u) + Z[a0 + 1, b0 + 1] * u) * v
                w = math.atan((q - z0 - d * d / (2 * R)) / d) * der
                if w > e:
                    e = w
                if d * te - d * d / (2 * R) > 9000:
                    break
            S[i, j] = min(max((ge - e + .27) / .54, 0.0), 1.0)
    return S


def golgelendir(Z, px, y0, ga, ge, goz_kot, doku=None, yumusat=0.0):
    """Ay toprağının ışığı (Lommel-Seeliger ile Lambert karışımı), gölge ve hafif ortam ışığı."""
    z = ndi.gaussian_filter(Z, yumusat) if yumusat else Z
    gy, gx = np.gradient(z, px)
    n, m = Z.shape
    yy, xx = np.mgrid[0:n, 0:m].astype(np.float32)
    yy, xx = y0 + yy * px, (xx - (m - 1) / 2) * px
    s = np.sqrt(1 + gx ** 2 + gy ** 2)
    lx, ly, lz = math.sin(ga * rad) * math.cos(ge * rad), math.cos(ga * rad) * math.cos(ge * rad), math.sin(ge * rad)
    m0 = np.clip((-gx * lx - gy * ly + lz) / s, 0, 1)
    d2 = xx ** 2 + yy ** 2
    vx, vy, vz = -xx, -yy, goz_kot - (z - d2 / (2 * R))
    mu = np.clip((-gx * vx - gy * vy + vz) / s / np.sqrt(d2 + vz ** 2 + 1), .02, 1)
    I = m0 * (1.3 / (m0 + mu + .02) * .55 + .45) * _golge(Z, px, ga, ge, y0)
    I = I + .012
    return (I * doku if doku is not None else I).astype(np.float32)


@njit(cache=True)
def _al(A, i, j):
    a, b = int(i), int(j)
    u, v = i - a, j - b
    return (A[a, b] * (1 - u) + A[a + 1, b] * u) * (1 - v) + (A[a, b + 1] * (1 - u) + A[a + 1, b + 1] * u) * v


@njit(cache=True, parallel=True)
def _ciz(Z1, I1, p1, y1, Z2, I2, p2, y2, goz, az0, en, W, H, ust, bas):
    """az0: karenin ortasının bakış yönüne göre azimutu; en: yatay açı; ust: üst kenarın Mercator yüksekliği (derece). Dönen: ışık, uzaklık (gökyüzü: -1)."""
    G, D = np.zeros((H, W), np.float32), np.full((H, W), -1.0, np.float32)
    o = W / en                                                            # piksel / derece
    for j in prange(W):
        a = (az0 + ((j + .5) / W - .5) * en) * rad
        s, c = math.sin(a), math.cos(a)
        d, rt, vo, ip, dp = bas, H, 1e9, -1.0, bas
        while d < 300e3 and rt > 0:
            x, y = d * s, d * c
            i, k = (y - y1) / p1, x / p1 + (Z1.shape[1] - 1) / 2
            if 0 <= i < Z1.shape[0] - 1 and 0 <= k < Z1.shape[1] - 1:
                z, q, g = _al(Z1, i, k), _al(I1, i, k), p1
            else:
                i, k = (y - y2) / p2, x / p2 + (Z2.shape[1] - 1) / 2
                if not (0 <= i < Z2.shape[0] - 1 and 0 <= k < Z2.shape[1] - 1):
                    break
                z, q, g = _al(Z2, i, k), _al(I2, i, k), p2
            t = d / R
            w = math.atan2((R + z) * math.cos(t) - goz, (R + z) * math.sin(t))
            v = (ust - math.log(math.tan(math.pi / 4 + w / 2)) * der) * o     # satır (kesirli)
            if v < vo:
                r0 = min(rt, max(0, int(math.ceil(v - .5))))
                for r in range(r0, rt):
                    f = min(max((vo - r - .5) / (vo - v), 0.0), 1.0)
                    G[r, j] = (ip * (1 - f) + q * f) if ip >= 0 else q
                    D[r, j] = dp * (1 - f) + d * f if ip >= 0 else d
                rt, vo = r0, v
            ip, dp = q, d
            d += max(4.0, min(g * .35, d * .0012))
    return G, D


class Yer:
    """Bir gözlem yeri: arazi katmanları bir kez kurulur."""

    def __init__(self, la, lo, bakis, ileri_km=62, yan_km=46, px=30.0, geri_km=8, goz=2.0, H=None, pencere=None, tepe_kot=None):
        self.la, self.lo, self.bakis, self.px = la, lo, bakis, px
        self.H = T.yukseklik() if H is None else H
        m = T._nokta(la * rad, lo * rad, bakis * rad, (pencere or ileri_km / 2) * 1000 / R)
        self.F, self.K = Y.pencere(round(m[0], 3), round(m[1], 3), ileri_km / 2 + 3)
        n, w = int((ileri_km + geri_km) * 1000 / px), int(2 * yan_km * 1000 / px) | 1
        self.y1, self.y2, self.p2 = -geri_km * 1000.0, -20e3, 250.0
        self.Z1 = _izgara(self.F, self.K, self.H, la, lo, bakis, n, w, px, self.y1)
        bos, k = np.zeros((2, 2), np.float32), np.array([0, 1e9, 1e9, 512.0, 60.0, 0])
        self.Z2 = _izgara(bos, k, self.H, la, lo, bakis, int(300e3 / self.p2), int(260e3 / self.p2) | 1, self.p2, self.y2)
        self.kot = Y.kot2(self.F, self.K, self.H, la, lo)
        self.goz = R + self.kot + goz

    def isikla(self, sb, se, doku=None, yumusat=1.0):
        a, e = gunes(self.la, self.lo, sb, se)
        self.gaz, self.gyuk = a, e
        g = (a - self.bakis + 180) % 360 - 180
        self.I1 = golgelendir(self.Z1, self.px, self.y1, g, e, self.kot + 2, doku, yumusat)
        self.I2 = golgelendir(self.Z2, self.p2, self.y2, g, e, self.kot + 2)
        return g, e

    def ciz(self, en, W, H, ust, sapma=0.0, bas=25.0):
        return _ciz(self.Z1, self.I1, self.px, self.y1, self.Z2, self.I2, self.p2, self.y2, self.goz, sapma, en, W, H, ust, bas)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    # denetim: Apollo 11 ve 17
    for ad, t, la, lo in (("Apollo 11", "1969/7/21 03:00", .674, 23.473), ("Apollo 17", "1972/12/13 23:00", 20.19, 30.77)):
        b, e, u, sb, se = an(t)
        print(ad, "Dünya", T.dunya(la, lo, R - 2000, b, e, u), "Güneş", gunes(la, lo, sb, se), "Dünya'nın Ay'a bakan yüzü ve Güneş altı", ay_alti(t))
