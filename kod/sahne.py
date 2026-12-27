"""Bir yerin sahnesi: ufuk, Dünya diski (DSCOVR EPIC fotoğrafı), arazi.
  Dünya'nın yeri, büyüklüğü, dönüklüğü, görünen yüzü ve aydınlık kısmı seçilen tarih için hesaplanır; bulutlar başka bir günün fotoğrafından gelir."""
import json
import math
import urllib.request

import ephem
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import bakis as B
import tara as T
import yakin as Y

R, rad, der = T.R, T.rad, T.der




def ufuk(Q, az0, yari=40, adim=.25):
    A = az0 + np.arange(-yari, yari + adim / 2, adim)
    U, W, Z, D = np.empty(len(A)), np.empty(3000), np.empty(3000), np.empty(3000)
    for i, a in enumerate(A):
        n = Y.isin2(Q.F, Q.K, Q.H, Q.la, Q.lo, R + Q.kot, a % 360, W, Z, D)
        U[i] = W[:n].max()
    return A, U


# ---- Dünya
def _v(la, lo):
    return np.array([math.cos(la * rad) * math.cos(lo * rad), math.cos(la * rad) * math.sin(lo * rad), math.sin(la * rad)])


def yonler(tarih, la, lo):
    """Dünya'ya bağlı eksenlerde: Dünya'dan Ay'a, Dünya'dan Güneş'e birim vektörler ve gözlemcinin başucu yönü."""
    (m1, m2), (s1, s2) = B.ay_alti(tarih)
    b, e = B.an(tarih)[:2]
    d = float(ephem.Date(tarih)) - float(ephem.Date("2000/1/1 12:00"))
    E1 = (125.045 - .0529921 * d) * rad                                       # Ay'ın kutbu (IAU, ana terim)
    kutup = _v(66.5392 + 1.5419 * math.cos(E1), 269.9949 - 3.8787 * math.sin(E1))
    a = ephem.Moon(ephem.Date(tarih), epoch=ephem.Date(tarih))
    yildiz = m2 * rad - float(a.g_ra)                                         # gök boylamından Dünya boylamına dönüş
    c, s = math.cos(yildiz), math.sin(yildiz)
    kutup = np.array([c * kutup[0] - s * kutup[1], s * kutup[0] + c * kutup[1], kutup[2]])
    ay, gunes = _v(m1, m2), _v(s1, s2)
    e1 = -ay                                                                  # Ay'dan Dünya'ya; Ay'a bağlı eksenlerde (e, b) yönü
    ek = np.cross(kutup, e1)
    ek /= np.linalg.norm(ek)
    P, Q_ = np.column_stack([e1, ek, np.cross(e1, ek)]), None
    s1_, z = _v(e, b), np.array([0, 0, 1.0])
    ek2 = np.cross(z, s1_)
    ek2 /= np.linalg.norm(ek2)
    Q_ = np.column_stack([s1_, ek2, np.cross(s1_, ek2)])
    return ay, gunes, P @ Q_.T @ _v(la, lo)


def epic(la, lo):
    """Merkezi (la, lo)'ya en yakın EPIC fotoğrafı."""
    k = T.VERI / "dunya" / "epic"
    k.mkdir(parents=True, exist_ok=True)
    al = lambda u: urllib.request.urlopen(u, timeout=60).read()
    x = max(-1, min(1, math.sin(max(-23.3, min(23.3, la)) * rad) / math.sin(23.44 * rad)))
    g = [round(80 + math.asin(x) * der / .9856), round(80 + 182.6 - math.asin(x) * der / .9856)]
    L = []
    for yil in (2021, 2022):
        for n in g:
            for ek in (-2, 0, 2):
                t = ephem.Date(ephem.Date(f"{yil}/1/1") + (n + ek) % 365).tuple()
                ad = k / f"{t[0]}-{t[1]:02d}-{t[2]:02d}.json"
                if not ad.exists():
                    try:
                        ad.write_bytes(al(f"https://epic.gsfc.nasa.gov/api/natural/date/{ad.stem}"))
                    except Exception:
                        continue
                L += json.loads(ad.read_bytes())
    d = lambda a: float(np.dot(_v(a["centroid_coordinates"]["lat"], a["centroid_coordinates"]["lon"]), _v(la, lo)))
    a = max(L, key=d)
    ad = k / (a["image"] + ".png")
    if not ad.exists():
        t = a["date"][:10].replace("-", "/")
        ad.write_bytes(al(f"https://epic.gsfc.nasa.gov/archive/natural/{t}/png/{a['image']}.png"))
    f = np.asarray(Image.open(ad).convert("RGB"), np.float32)
    c = a["centroid_coordinates"]
    return f, (c["lat"], c["lon"]), a["date"], math.degrees(math.acos(min(1, d(a))))


def disk(tarih, la, lo, r, ss=3):
    """Yarıçapı r piksel olan Dünya (n x n x 4, 0-255 ve 0-1). Üst, gözlemcinin başucu."""
    ay, gun, bas = yonler(tarih, la, lo)
    (m1, m2), _ = B.ay_alti(tarih)
    f, (c1, c2), gunu, uz = epic(m1, m2)
    g = f.sum(2)
    y, x = np.nonzero(ndi.binary_opening(g > 40, iterations=2))
    x0, y0, rr = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2, (x.max() - x.min() + y.max() - y.min()) / 4 * .992
    us = bas - bas @ ay * ay
    us /= np.linalg.norm(us)
    sag = np.cross(us, ay)
    n = int(r * 2.2) | 1
    t = ((np.arange(n * ss) + .5) / ss - n / 2) / r
    u, v = np.meshgrid(t, -t)
    h = u * u + v * v
    w = np.sqrt(np.clip(1 - h, 0, None))
    P = u[..., None] * sag + v[..., None] * us + w[..., None] * ay
    o, z = _v(c1, c2), np.array([0, 0, 1.0])                                  # EPIC karesi: kuzey yukarı
    eu = z - z @ o * o
    eu /= np.linalg.norm(eu)
    es = np.cross(eu, o)
    F = np.dstack([ndi.map_coordinates(f[..., i], [y0 - P @ eu * rr, x0 + P @ es * rr], order=1, mode="nearest") for i in range(3)])
    m = P @ gun
    L = np.clip((m + .07) / .55, 0, 1) ** .8 * np.clip(.62 + .5 * m, 0, 1)
    F = np.clip(F * L[..., None] * 1.55, 0, 255)
    a = (np.clip((1.0 - np.sqrt(h)) * r + .5, 0, 1)).astype(np.float32)
    C = np.dstack([F * a[..., None], a]).reshape(n, ss, n, ss, 4).mean((1, 3))
    return C, dict(epic=gunu, epic_uzak=round(uz, 1), yuz=(round(m1, 1), round(m2, 1)))


# ---- arazi


def arazi(Q, en, W, H, ust, sapma=0.0, ss=2, bas=25.0):
    """Işık (0-1 dolayı) ve gökyüzü örtmesi."""
    G, D = Q.ciz(en, W * ss, H * ss, ust, sapma, bas)
    m = (D > 0).astype(np.float32)
    k = lambda a: a.reshape(H, ss, W, ss).mean((1, 3))
    return k(G * m), k(m), D
