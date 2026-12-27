"""Ayrıntılı yükseklik pencereleri.
60° enlemlere kadar SLDEM2015 (59 m), ötesinde LOLA LDEM_60S/60N_60M (60 m). Yalnız gereken satır parçaları indirilir (veri/pencere). Pencere dışında çağıranın verdiği seyrek model."""
import http.client
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit
from scipy import ndimage as ndi

import tara as T

R, rad, der = T.R, T.rad, T.der
PENCERE = T.VERI / "pencere"
SLDEM = ("asc-pds-services.s3.us-west-2.amazonaws.com", "/mosaic/LolaKaguya_Topo/Lunar_LRO_LOLAKaguya_DEMmerge_60N60S_512ppd.tif", 984003, 184320, 61440)
KUTUP = {s: ("imbrium.mit.edu", f"/DATA/LOLA_GDR/POLAR/IMG/LDEM_60{a}_60M.IMG", 0, 31040, 31040) for s, a in ((-1, "S"), (1, "N"))}
_y = threading.local()


def _baytlar(sunucu, yol, a, b):
    for deneme in range(6):
        try:
            if getattr(_y, "h", None) is None or _y.s != sunucu:
                _y.h, _y.s = http.client.HTTPSConnection(sunucu, timeout=30), sunucu
            _y.h.request("GET", yol, headers={"Range": f"bytes={a}-{b}"})
            r = _y.h.getresponse()
            d = r.read()
            if r.status == 206 and len(d) == b - a + 1:
                return d
        except Exception:
            pass
        _y.h = None
        time.sleep(1 + 2 * deneme)
    raise OSError("okunamadı " + yol)


@njit(cache=True)
def satir_sutun(K, la, lo):
    """Enlem ve boylamın (derece) pencere içindeki kesirli satır ve sütunu. K: tür (0 silindirik, 1 kutup), ilk satır, ilk sütun, ölçek, yarı en, kutup işareti."""
    if K[0] == 0:
        return (K[4] - la) * K[3] - .5 - K[1], ((lo + 180) % 360) * K[3] - .5 - K[2]
    q = 2 * R * math.tan(math.pi / 4 - abs(la) * rad / 2) / K[3]
    x, y = q * math.sin(lo * rad), q * math.cos(lo * rad) * (-K[5])
    return K[4] - y - K[1], K[4] + x - K[2]


def dikensiz(z):
    """Metreye çevirir; komşularının ortancasından 45 m'den çok ayrılan tek hücrelik hataları ayıklar."""
    z = z.astype(np.float32) * .5
    o = ndi.median_filter(z, 3)
    return np.where(np.abs(z - o) > 45, o, z)


def pencere(la, lo, yari_km, iplik=8):
    """(la, lo) çevresinde en az yari_km'yi içine alan pencere: (dizi, K)."""
    PENCERE.mkdir(parents=True, exist_ok=True)
    yol = PENCERE / f"{la:.3f}_{lo:.3f}_{yari_km:.0f}.npz"
    if yol.exists():
        d = np.load(yol)
        return dikensiz(d["z"]), d["K"]
    s = yari_km * 1000 / R * der
    if abs(la) + s < 60:
        (sun, dosya, bas, en, boy), K = SLDEM, np.array([0, 0, 0, 512.0, 60.0, 0])
    else:
        (sun, dosya, bas, en, boy), K = KUTUP[1 if la > 0 else -1], np.array([1, 0, 0, 60.0, 15519.5, 1 if la > 0 else -1])
    P = [satir_sutun(K, *T._nokta(la * rad, lo * rad, a, yari_km * 1000 / R)) for a in np.radians(np.arange(0, 360, 10))]
    P = np.array(P)
    r0, c0 = np.floor(P.min(0)).astype(int) - 2
    r1, c1 = np.ceil(P.max(0)).astype(int) + 3
    assert r0 >= 0 and c0 >= 0 and r1 <= boy and c1 <= en, (r0, r1, c0, c1)
    with ThreadPoolExecutor(iplik) as h:
        b = list(h.map(lambda i: _baytlar(sun, dosya, bas + 2 * (i * en + c0), bas + 2 * (i * en + c1) - 1), range(r0, r1)))
    z = np.stack([np.frombuffer(q, "<i2") for q in b])
    K[1], K[2] = r0, c0
    np.savez_compressed(yol, z=z, K=K)
    return dikensiz(z), K


@njit(cache=True)
def kot2(F, K, H, la, lo):
    y, x = satir_sutun(K, la, lo)
    if y < 0 or x < 0 or y >= F.shape[0] - 1 or x >= F.shape[1] - 1:
        return T.kot(H, la, lo)
    i, j = int(y), int(x)
    u, v = y - i, x - j
    return (F[i, j] * (1 - u) + F[i + 1, j] * u) * (1 - v) + (F[i, j + 1] * (1 - u) + F[i + 1, j + 1] * u) * v


@njit(cache=True)
def isin2(F, K, H, la, lo, r0, az, W, Z, D, goz=T.GOZ):
    f, l, a, d, n = la * rad, lo * rad, az * rad, 0.0, 0
    e = r0 + goz
    while d < T.UZAK and n < W.shape[0]:
        d += max(60.0, .002 * d)
        t = d / R
        p, q = T._nokta(f, l, a, t)
        z = kot2(F, K, H, p, q)
        W[n], Z[n], D[n] = math.atan2((R + z) * math.cos(t) - e, (R + z) * math.sin(t)) * der, z, d
        n += 1
    return n
