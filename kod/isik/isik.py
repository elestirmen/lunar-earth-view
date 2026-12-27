"""Işıklı puan. Kural: RULES.md
Çekirdek: bir yerden bakınca Dünya'nın altında görünen uzak arazinin, Güneş alan kısmının düşey açısı; 18,6 yılın ortalaması."""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "16")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "olcut"))
import numpy as np
from numba import njit, prange

import tara as T
import yakin as Y

R, rad, der = T.R, T.rad, T.der
YARI, N_ACI = 12, 25                 # Dünya'nın ortalama yönünün iki yanı, 1° aralık
N_P, N_G = int(os.environ.get("ISIK_NP", 12)), int(os.environ.get("ISIK_NG", 72))      # yön başına arazi örneği; örnek başına Güneş ufku yönü (5°)
EL = np.array([60.0, 75.0, 90.0, 105.0, 120.0])
D0 = np.array([2e3, 3e3, 4e3, 5e3, 6e3])
GRY = 0.265                          # Güneş'in yarıçapı (derece)


@njit(cache=True)
def kot3(F, K, H, la, lo):
    return Y.kot2(F, K, H, la, lo) if F.shape[0] > 2 else T.kot(H, la, lo)


@njit(cache=True)
def ufuk_yonu(F, K, H, la, lo, r0, az, adim, buyume):
    """Bir noktanın, bir yöndeki ufuk açısı (derece); adım uzaklaştıkça büyür."""
    f, l, a, d, m = la * rad, lo * rad, az * rad, 0.0, -90.0
    while d < 200e3:
        d += max(adim, buyume * d)
        t = d / R
        p, q = T._nokta(f, l, a, t)
        z = kot3(F, K, H, p, q)
        w = math.atan2((R + z) * math.cos(t) - r0, (R + z) * math.sin(t)) * der
        if w > m:
            m = w
        elif d > 5e3 and math.atan2((R + 11e3) * math.cos(t) - r0, (R + 11e3) * math.sin(t)) * der < m:      # daha uzakta hiçbir dağ bu açıyı geçemez
            break
    return m


@njit(cache=True)
def ac_al(U, az):
    n = U.shape[0]
    k = (az % 360) / 360 * n
    i = int(k)
    w = k - i
    return U[i % n] * (1 - w) + U[(i + 1) % n] * w


@njit(cache=True)
def ara(V, x):
    x = min(max(x + YARI, 0.0), 2 * YARI - .001)
    i = int(x)
    return V[i] * (1 - x + i) + V[i + 1] * (x - i)


@njit(cache=True)
def yer(F, K, H, la, lo, r0, L, adim, buyume, S, esnek):
    """S: (5 E, 6 X (3..8), 5 d0) ışıklı puan ve arkasından ışıksız (X, d0); esnek=False iken yalnız E=90, X=5, d0=4.
    Dönen: ışıksız puan, ışıklı puan, ikisi birden iyi zaman payı (dağın yarısı aydınlık), yakınlık, iyi evrede yakınlık."""
    az0, _, _ = T.dunya(la, lo, r0, 0.0, 0.0, 384400.0)
    U = np.empty(N_ACI)
    M, A = np.zeros((N_ACI, 5)), np.zeros(N_ACI)
    W, Z, D = np.empty(4000), np.empty(4000), np.empty(4000)
    PG, PN, PW, PD, PZ = np.full((N_ACI, N_P, N_G), np.nan), np.zeros((N_ACI, N_P, 3)), np.zeros((N_ACI, N_P)), np.zeros((N_ACI, N_P)), np.zeros((N_ACI, N_P))
    PL = np.zeros((N_ACI, N_P, 2))
    hazir = np.zeros(N_ACI, np.bool_)
    ince = F.shape[0] > 2
    KN = np.zeros(N_ACI, np.int64)
    for j in range(N_ACI):
        n = Y.isin2(F, K, H, la, lo, r0, az0 + j - YARI, W, Z, D) if ince else T.isin(H, la, lo, r0, az0 + j - YARI, W, Z, D, T.UZAK, 240.0, T.GOZ, 240.0)
        k = 0
        for i in range(n):
            if W[i] > W[k]:
                k = i
        U[j], KN[j] = W[k], k
        for q in range(5):
            m = -90.0
            for i in range(k + 1):
                if D[i] <= D0[q]:
                    m = max(m, W[i])
            M[j, q] = m if D[k] > D0[q] else W[k]
        # 2 km'den uzakta görünen arazi, düşey açıda eşit N_P dilime bölünür; dilimin ortasındaki açıya denk gelen ilk nokta alınır
        e = M[j, 0] if esnek else M[j, 2]
        A[j] = W[k] - e
        if A[j] <= 0:
            continue
        i, t = 0, -90.0
        for p in range(N_P):
            h = e + (p + .5) / N_P * A[j]
            while i < k and (W[i] < h or D[i] <= (2e3 if esnek else 4e3)):
                i += 1
            PW[j, p], PD[j, p] = h, D[i]
            PL[j, p, 0], PL[j, p, 1] = T._nokta(la * rad, lo * rad, (az0 + j - YARI) * rad, D[i] / R)
    s_, s0_, iyi, yk, yk9 = 0.0, 0.0, 0.0, 0.0, 0.0
    n = L.shape[0]
    for i in range(n):
        az, al, y = T.dunya(la, lo, r0, L[i, 0], L[i, 1], L[i, 2])
        if al + y < -12:
            continue
        x = (az - az0 + 180) % 360 - 180
        if abs(x) > YARI - .5:
            continue
        c = al - y - ara(U, x)
        if c < 0 or c >= (8 if esnek else 5):
            continue
        tam = True
        for q in (-1.0, -.7, -.35, .35, .7, 1.0):
            if al - y * math.sqrt(1 - q * q) < ara(U, x + q * y):
                tam = False
                break
        if not tam:
            continue
        j = int(round(x)) + YARI
        if esnek:
            for a in range(max(int(c) + 1, 3), 9):
                for q in range(5):
                    S[5, a - 3, q] += (U[j] - M[j, q]) / n
        h0 = U[j] - M[j, 2]
        if c < 5:
            yk += 1.0 / n
            s0_ += h0 / n
        ge, gg = L[i, 4] * rad, L[i, 3] * rad                                         # Güneş'in ve Dünya'nın yönü arasındaki açı (Ay'ın merkezinden)
        be, bg = L[i, 1] * rad, L[i, 0] * rad
        uz = math.acos(min(1.0, max(-1.0, math.sin(ge) * math.sin(be) + math.cos(ge) * math.cos(be) * math.cos(gg - bg)))) * der
        if uz < (EL[0] if esnek else 90.0):
            continue
        if c < 5 and uz >= 90:
            yk9 += 1.0 / n
        if A[j] <= 0:
            continue
        if not hazir[j]:
            hazir[j] = True
            for p in range(N_P):
                pa, po = PL[j, p, 0], PL[j, p, 1]
                z = kot3(F, K, H, pa, po)
                b = adim / R * der
                kx = b / max(math.cos(pa * rad), 1e-3)
                gx = (kot3(F, K, H, pa, po + kx) - kot3(F, K, H, pa, po - kx)) / (2 * adim)
                gy = (kot3(F, K, H, min(pa + b, 90.0), po) - kot3(F, K, H, max(pa - b, -90.0), po)) / (2 * adim)
                u = math.sqrt(1 + gx * gx + gy * gy)
                PN[j, p, 0], PN[j, p, 1], PN[j, p, 2] = -gx / u, -gy / u, 1 / u
                PZ[j, p] = z
        dp = A[j] / N_P
        alt4 = M[j, 2]
        top = 0.0
        for p in range(N_P):
            ga, gy, _ = T.dunya(PL[j, p, 0], PL[j, p, 1], R, L[i, 3], L[i, 4], 149.6e6)
            if gy < -6.5:                                                              # en yüksek zirveden bile ufuk bundan çok alçalmaz
                continue
            cg = math.cos(gy * rad)
            if PN[j, p, 0] * cg * math.sin(ga * rad) + PN[j, p, 1] * cg * math.cos(ga * rad) + PN[j, p, 2] * math.sin(gy * rad) <= 0:
                continue
            g0 = int(ga / 360 * N_G) % N_G                                             # Güneş ufku yalnız gereken yönler için hesaplanır
            for g in (g0, (g0 + 1) % N_G):
                if PG[j, p, g] != PG[j, p, g]:
                    PG[j, p, g] = ufuk_yonu(F, K, H, PL[j, p, 0], PL[j, p, 1], R + PZ[j, p] + .5, g * 360.0 / N_G, adim, buyume)
            w = ga / 360 * N_G - g0
            if gy <= PG[j, p, g0] * (1 - w) + PG[j, p, (g0 + 1) % N_G] * w:
                continue
            ust = PW[j, p] + dp / 2
            if esnek:
                for q in range(5):
                    v = min(dp, max(0.0, ust - M[j, q]))
                    if v > 0:
                        for a in range(max(int(c) + 1, 3), 9):
                            for e in range(5):
                                if uz >= EL[e]:
                                    S[e, a - 3, q] += v / n
            top += min(dp, max(0.0, ust - alt4))
        if c < 5 and uz >= 90:
            s_ += top / n
            if h0 > 0 and top >= h0 / 2:
                iyi += 1.0 / n
    return s0_, s_, iyi, yk, yk9


@njit(cache=True, parallel=True)
def hepsi(F, K, H, la, lo, z0, L, adim, buyume, esnek):
    n = la.shape[0]
    C, S = np.zeros((n, 5)), np.zeros((n, 6, 6, 5))
    for i in prange(n):
        C[i] = np.array(yer(F, K, H, la[i], lo[i], R + z0[i], L, adim, buyume, S[i], esnek))
    return C, S


BOS = np.zeros((1, 1), np.float32), np.zeros(6)


@njit(cache=True, parallel=True)
def ortalama_gorunme(F, K, H, la, lo, L, n_az, adim, buyume):
    """Güneş ve Dünya diskinin herhangi bir parçasının göründüğü zaman payı (yayımlanmış haritayla aynı tanım, yüzeyde duran nokta)."""
    n = la.shape[0]
    C = np.zeros((n, 2))
    for i in prange(n):
        z = kot3(F, K, H, la[i], lo[i])
        U = np.empty(n_az)
        for g in range(n_az):
            U[g] = ufuk_yonu(F, K, H, la[i], lo[i], R + z, g * 360.0 / n_az, adim, buyume)
        for k in range(L.shape[0]):
            a, e, y = T.dunya(la[i], lo[i], R + z, L[k, 0], L[k, 1], L[k, 2])
            C[i, 1] += e + y > ac_al(U, a)
            a, e, _ = T.dunya(la[i], lo[i], R + z, L[k, 3], L[k, 4], 149.6e6)
            C[i, 0] += e + GRY > ac_al(U, a)
    return C / L.shape[0]
