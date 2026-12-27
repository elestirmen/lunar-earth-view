"""Fotoğraflardaki ufuk ile hesaplanan ufkun karşılaştırılması. Kural: RULES.md
  python kod/sinama/karsilastir.py    -> sinama_kareler.csv, sinama_sonuc.json, veri/apollo/fark.npz"""
import csv
import json
import math
import sys
import time
from pathlib import Path

BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU), str(BU.parent), str(BU.parent / "olcut")]
import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi
from scipy.optimize import least_squares

import bakis as B
import kure
import secim
import tara as T
import ufuk_cikar as U
import yakin as Y

R, rad, der = T.R, T.rad, T.der
F_MM, GOZ, ADIM = 61.1, 1.5, .05
DUNYA_AN = {20910: "1972/12/13 02:01", 20911: "1972/12/13 02:01", 20957: "1972/12/13 02:16", 20958: "1972/12/13 02:16", 20959: "1972/12/13 02:16", 20960: "1972/12/13 02:16", 20961: "1972/12/13 02:16"}   # uçuş saati + 7 Aralık 02:53


@njit(cache=True, parallel=True)
def ufuk(F, K, H, la, lo, r0, n, oran, taban):
    """Tam tur ufuk: açı ve uzaklık. F, K: pencere (yoksa boş); adım = max(taban, oran x uzaklık)."""
    A, D = np.empty(n), np.empty(n)
    for i in prange(n):
        a = i * 2 * math.pi / n
        d, e, u = 100.0 - taban, -90.0, 0.0
        while d < T.UZAK:
            d += max(taban, oran * d)
            t = d / R
            p, q = T._nokta(la * rad, lo * rad, a, t)
            z = Y.kot2(F, K, H, p, q)
            w = math.atan2((R + z) * math.cos(t) - r0, (R + z) * math.sin(t)) * der
            if w > e:
                e, u = w, d
        A[i], D[i] = e, u
    return A, D


def isinlar(x, y, f, cx, cy, yon, egim, yatik):
    """Piksel -> azimut ve yükseklik (derece). yatik: artı ise kamera saat yönünde yatık."""
    u, v = (x - cx) / f, (cy - y) / f
    c, s = math.cos(yatik * rad), math.sin(yatik * rad)
    u, v = u * c + v * s, -u * s + v * c
    ce, se = math.cos(egim * rad), math.sin(egim * rad)
    ileri, yukari = ce - v * se, se + v * ce
    return yon + np.degrees(np.arctan2(u, ileri)), np.degrees(np.arctan2(yukari, np.hypot(u, ileri)))


def al(S, az):
    n = len(S)
    k = (az % 360) / 360 * n
    i = np.floor(k).astype(int)
    w = k - i
    return S[i % n] * (1 - w) + S[(i + 1) % n] * w


def uydur(x, y, f, cx, cy, S):
    """Üç açı: bütün yönler taranır, en iyi üçünden incelenir."""
    k = np.linspace(0, len(x) - 1, 120).astype(int)
    en = []
    for a in range(0, 360, 3):
        r = least_squares(lambda p: (lambda q: q[1] - al(S, q[0]))(isinlar(x[k], y[k], f, cx, cy, a, p[0], p[1])), [0.0, 0.0], max_nfev=6)
        en.append((r.cost, a, *r.x))
    en.sort()
    en = min((least_squares(lambda p: (lambda q: q[1] - al(S, q[0]))(isinlar(x, y, f, cx, cy, *p)), e[1:], x_scale=[1, 1, 1]) for e in en[:4]), key=lambda r: r.cost)
    return en.x


def uydur_yerel(x, y, f, cx, cy, S, yon):
    """Yönü önceden bilinen kare: yön en çok ±3° oynar, eğim ve yatıklık serbest."""
    k = np.linspace(0, len(x) - 1, 200).astype(int)
    a = min((least_squares(lambda p: (lambda q: q[1] - al(S, q[0]))(isinlar(x[k], y[k], f, cx, cy, yon, *p)), [e, 0.0]) for e in (-10.0, 0.0, 10.0)), key=lambda r: r.cost).x
    return least_squares(lambda p: (lambda q: q[1] - al(S, q[0]))(isinlar(x, y, f, cx, cy, *p)), [yon, *a], bounds=([yon - 3, -60, -60], [yon + 3, 60, 60])).x


def capalar(P):
    """P[kare][model] = (yön, eğim, yatıklık). Üç modelin 1° içinde aynı yönü verdiği kareler çapadır; fotoğraftan bulunan yön farklarıyla (ciftler.json) çelişen çapa çıkar.
    Öbür karelerin yönü, bağlı olduğu çapaların verdiği yönlerin uyumla ağırlıklı ortancasıdır; gerekirse bir ara kareyle. Dönen: kare -> yön, kaç adımda bağlandığı, tutarlılık."""
    E = json.loads((U.K / "ciftler.json").read_text())
    d = lambda a, b: (a - b + 180) % 360 - 180
    C = {k: v["59 m"][0] % 360 for k, v in P.items() if max(abs(d(v[m][0], v["59 m"][0])) for m in v) <= 1}
    T_ = [(e, abs(d(d(C[e["b"]], C[e["a"]]), e["aci"]))) for e in E if e["a"] in C and e["b"] in C]
    at = {k for k in C for v in [[q for e, q in T_ if k in (e["a"], e["b"])]] if v and np.median(v) > 2}
    kalan = [q for e, q in T_ if e["a"] not in at and e["b"] not in at]
    denetli = {x for e, _ in T_ for x in (e["a"], e["b"])} - at
    G, adim = {k: v for k, v in C.items() if k not in at}, {}
    adim = {k: 0 for k in G}
    for tur in range(1, 6):
        yeni = {}
        for k in P:
            if k in G:
                continue
            v = [((G[e["a"]] + e["aci"]) % 360, e["uyum"]) for e in E if e["b"] == k and e["a"] in G] + [((G[e["b"]] - e["aci"]) % 360, e["uyum"]) for e in E if e["a"] == k and e["b"] in G]
            if v:
                o = max(v, key=lambda q: q[1])[0]
                yeni[k] = (o + float(np.median([d(q[0], o) for q in v]))) % 360
        G.update(yeni)
        adim.update({k: tur for k in yeni})
    bilgi = dict(kare=len(P), capa=len(C), cikan_capa=sorted(at), fotografla_denetlenen_capa=len(denetli), capa_cifti=len(kalan), yon_farki_ortanca=round(float(np.median(kalan)), 2), yon_farki_y95=round(float(np.percentile(kalan, 95)), 2), sonradan_baglanan={k: v for k, v in adim.items() if v})
    return G, adim, bilgi



def temiz(y):
    """Ufku bulunan ve çevresindeki 81 sütunun ortancasından en çok 12 piksel ayrılan sütunlar."""
    v = np.lib.stride_tricks.sliding_window_view(np.pad(y, 40, mode="edge"), 81)
    with np.errstate(all="ignore"):
        o = np.nanmedian(np.where(np.isfinite(v).any(1, keepdims=True), v, 0), 1)
    return np.isfinite(y) & (np.abs(np.nan_to_num(y, nan=-1e9) - o) <= 12)


def ozet(r):
    return float(np.sqrt(np.mean(r ** 2))), float(np.percentile(np.abs(r), 95))


def dunya_bul(ad, f):
    """Dünya'nın merkezi: gökteki parlak leke; aydınlık kenara yarıçapı bilinen daire uydurulur."""
    g = ndi.gaussian_filter(U.oku(ad), 1)
    l, c = ndi.label(g > 90)
    o = ndi.find_objects(l)
    s = ndi.sum(np.ones_like(g), l, range(1, c + 1))
    a = max((s[i], i) for i in range(c) if 1200 < s[i] < 9000 and o[i][0].stop - o[i][0].start < 130 and o[i][1].stop - o[i][1].start < 130 and o[i][0].start > 60)[1]
    m = l == a + 1
    ky, kx = np.nonzero(m & ~ndi.binary_erosion(m))
    r0 = f * math.tan(.956 * rad)
    en = (1e9,)
    for X in np.arange(kx.min() - 12, kx.max() + 13, 1.0):
        for Z in np.arange(ky.min() - 12, ky.max() + 13, 1.0):
            q = np.hypot(kx - X, ky - Z) - r0
            p = -(np.abs(q) < 1.3).sum() + 4 * (q > 2.5).sum()
            if p < en[0]:
                en = (p, X, Z)
    return en[1], en[2], -en[0], r0


def modeller():
    H = kure.uzak()
    bos, k0 = np.zeros((2, 2), np.float32), np.array([0, 1e9, 1e9, 512.0, 60.0, 0])
    F, K = Y.pencere(20.19, 30.75, 45.0)
    M = {"59 m": (F, K, H, 30.0), "237 m": (bos, k0, kure.oku(), 120.0)}
    M["5 m"] = (*nac(F, K, H), H, 5.0)
    return M


@njit(cache=True, parallel=True)
def doldur(b, KK, F, K, H):
    """NAC'ın boş hücreleri 59 m'lik modelden."""
    for i in prange(b.shape[0]):
        for j in range(b.shape[1]):
            if b[i, j] < -8999:
                b[i, j] = Y.kot2(F, K, H, KK[4] - (i + .5) / KK[3], (j + .5 + KK[2]) / KK[3] - 180)


def nac(F, K, H):
    """LROC NAC modeli (5 m, eş dikdörtgen, 20° enlemde gerçek ölçek) -> derecede eşit aralıklı ızgara. Boş yerler 59 m'lik modelle doldurulur."""
    y = U.K / "nac.npy"
    ppd = 6064.0
    x0, y0 = -4276880.0, 645990.0
    bas = 180 + x0 / (R * math.cos(20 * rad)) * der
    n = (int(1.915 * ppd), int(1.74 * ppd))
    ust = y0 / R * der
    KK = np.array([0, 0.0, (bas + 180) * ppd, ppd, ust, 0])
    if not y.exists():
        import rasterio
        with rasterio.open(U.K / "NAC_DTM_APOLLO17.TIF") as g:
            a = g.read(1)
        a = np.where(a < -20000, np.nan, a)
        print("NAC", a.shape, "en alçak / yüksek", np.nanmin(a), np.nanmax(a), "boş", round(float(np.isnan(a).mean()), 3))
        i, j = np.arange(n[0]), np.arange(n[1])
        s, t = (y0 - (ust - (i + .5) / ppd) * rad * R) / 5 - .5, ((bas + (j + .5) / ppd - 180) * rad * R * math.cos(20 * rad) - x0) / 5 - .5
        s, t = np.clip(np.round(s), 0, a.shape[0] - 1).astype(int), np.clip(np.round(t), 0, a.shape[1] - 1).astype(int)
        b = np.where(np.isnan(a), -9000, a)[s][:, t].astype(np.float32)
        doldur(b, KK, F, K, H)
        np.save(y, b)
    return np.load(y), KK


def main(f_mm=F_MM, yalniz_a=False):
    t0 = time.time()
    d = np.load(U.K / "ufuk.npz")
    ar = json.loads((U.K / "arti.json").read_text())
    M, S, son, fark = modeller(), {}, [], {}
    for m, (F, K, H, taban) in M.items():
        for s, (la, lo, r) in secim.YER.items():
            S[m, s] = ufuk(F, K, H, la, lo, r + GOZ, int(360 / ADIM), .0008 if m == "5 m" else .002, taban)
            if m == "5 m":                                                      # NAC penceresinin dışındaki uzak ufuk 59 m modelden
                (a, u), (b, v) = S[m, s], S["59 m", s]
                k = (v > 20000) & (b > a)
                S[m, s] = np.where(k, b, a), np.where(k, v, u)
    print("ufuklar", round(time.time() - t0), "sn", flush=True)
    HZ = {}
    for ad, s, y, (h, w) in zip(d["ad"], d["durak"], d["y"], d["boy"]):
        ad, s = str(ad), str(s)
        A = secim.aralik(ad)
        if not A or (yalniz_a and s != "A"):
            continue
        x = np.arange(w)
        k = np.zeros(w, bool)
        for a, b in A:
            k |= (x >= a / 372 * w) & (x <= b / 372 * w)
        k &= temiz(y[:w])
        q = ar[ad.split("-")[1]]
        HZ[ad] = (s, x[k].astype(float), y[:w][k].astype(float), q["aralik"] / 10 * f_mm, w / 2 + q["cx"], h / 2 + q["cy"], float(k.mean()))
    yon = {}
    if not yalniz_a:
        ilk = {ad: {m: uydur(*v[1:6], S[m, v[0]][0]) for m in M} for ad, v in HZ.items() if v[0] != "A"}
        yon, kaynak, bilgi = capalar(ilk)
        print("çapalar", bilgi, round(time.time() - t0), "sn", flush=True)
    for ad, (s, x, z, f, cx, cy, pay) in HZ.items():
        e = dict(kare=ad, durak=s, sutun=round(pay, 3))
        if s != "A":
            if ad not in yon:
                print("  bağlanamadı, çıktı:", ad)
                continue
            e["zincir"] = kaynak[ad]
        for m in M:
            C, D = S[m, s]
            if s == "A":                                                        # Dünya sabit; yalnız yatıklık serbest
                X, Z, uyum, r0 = dunya_bul(ad, f)
                n = int(ad[-5:])
                b, en, uz = B.an(DUNYA_AN[n])[:3]
                daz, dal, dy = T.dunya(*secim.YER["A"][:2], secim.YER["A"][2] + GOZ, b, en, uz)

                def acilar(yatik):                                              # yatıklığa göre, Dünya'yı yerine oturtan yön ve eğim
                    q = lambda p: isinlar(np.array([X]), np.array([Z]), f, cx, cy, p[0], p[1], yatik)
                    return least_squares(lambda p: [(q(p)[0][0] - daz + 180) % 360 - 180, q(p)[1][0] - dal], [daz, dal - 10]).x
                g = least_squares(lambda p: (lambda t: t[1] - al(C, t[0]))(isinlar(x, z, f, cx, cy, *acilar(p[0]), p[0])), [0.0])
                P = [*acilar(g.x[0]), g.x[0]]
                az, el = isinlar(x, z, f, cx, cy, *P)
                r = el - al(C, az)
                j = np.abs((az - daz + 180) % 360 - 180) < 1.0                   # Dünya'nın tam altındaki ±1°
                gf = dal - dy - (np.median(el[j]) if j.any() else np.nan)
                gh = dal - dy - float(np.median(al(C, az[j]))) if j.any() else np.nan
                e.update({f"dunya_sirt_foto_{m}": round(float(gf), 2), f"dunya_sirt_hesap_{m}": round(float(gh), 2), f"ortanca_fark_{m}": round(float(np.median(r)), 3), "dunya_uyum": int(uyum), "dunya_px": f"{X:.0f},{Z:.0f}"})
            else:
                P = uydur_yerel(x, z, f, cx, cy, C, yon[ad])
                az, el = isinlar(x, z, f, cx, cy, *P)
                r = el - al(C, az)
                e[f"yon_farki_{m}"] = round(float((P[0] - yon[ad] + 180) % 360 - 180), 2)
                e[f"serbest_yon_{m}"] = round(float(ilk[ad][m][0]) % 360, 1)
                if m == "59 m" and pay > .9 and np.ptp(el) > 6 and al(D, az).min() > 3000:             # odak uzaklığı serbest
                    g = least_squares(lambda p: (lambda t: t[1] - al(C, t[0]))(isinlar(x, z, f * p[3], cx, cy, *p[:3])), [*P, 1.0], x_scale=[1, 1, 1, .01])
                    e.update(odak_mm=round(F_MM * float(g.x[3]), 2), odak_kok=round(ozet(g.fun)[0], 3))
            u = al(D, az)
            uz_ = u > 3000
            e.update({f"kok_{m}": round(ozet(r)[0], 3), f"y95_{m}": round(ozet(r)[1], 3), f"uzak_pay_{m}": round(float(uz_.mean()), 2), f"kok_uzak_{m}": round(ozet(r[uz_])[0], 3) if uz_.sum() > 60 else "", f"kok_yakin_{m}": round(ozet(r[~uz_])[0], 3) if (~uz_).sum() > 60 else "",
                      f"yon_{m}": round(float(P[0]) % 360, 1), f"egim_{m}": round(float(P[1]), 2), f"yatik_{m}": round(float(P[2]), 2), f"ufuk_km_{m}": round(float(np.median(u)) / 1000, 1), f"kabartı_{m}": round(float(np.ptp(el)), 1)})
            fark[f"{ad}|{m}"] = np.stack([az % 360, el, al(C, az), u]).astype(np.float32)
        son.append(e)
    print(len(son), "kare", round(time.time() - t0), "sn", flush=True)
    if yalniz_a:
        return son
    (BU / "yon_denetimi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=1), encoding="utf-8")
    alan = list(dict.fromkeys(k for a in son for k in a))
    with open(BU / "sinama_kareler.csv", "w", newline="", encoding="utf-8-sig") as g:
        w = csv.DictWriter(g, alan, restval="")
        w.writeheader()
        w.writerows(son)
    np.savez_compressed(U.K / "fark.npz", **fark)
    np.savez_compressed(U.K / "hesap.npz", **{f"{m}|{s}": np.stack(v).astype(np.float32) for (m, s), v in S.items()})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
    r = {f: [{k: a[k] for k in ("kare", "dunya_sirt_foto_59 m", "dunya_sirt_hesap_59 m", "kok_59 m")} for a in main(f, True)] for f in (60.0, 61.5)}
    (BU / "odak_etkisi.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
