"""Puanın ayrıntılı yükseklik verisiyle (SLDEM2015 / LOLA 60 m) yeniden hesaplanması: puanı en yüksek 30 yer ve rastgele 30 hücre.
  python kod/olcut/ince.py i n     -> listenin i. dilimi (n dilim), veri/olcut_ince_i.json
  python kod/olcut/ince.py ozet    -> karşılaştırma, olcut_ince.csv
Kaba noktanın 1 km çevresinde 200 m aralıkla noktalar denenir; puanı en yüksek olan alınır."""
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "7")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from numba import njit, prange

import kure
import saglamlik as G
import tablo as B
import tara as T
import yakin as Y

R, rad = T.R, T.rad
BU = Path(__file__).resolve().parent


@njit(cache=True, parallel=True)
def noktalar(F, K, H, la, lo, L, r=1000.0, px=200.0):
    k = int(r / px)
    n = (2 * k + 1) ** 2
    S = np.zeros((n, B.N_S + 3))
    for m in prange(n):
        y, x = (m // (2 * k + 1) - k) * px, (m % (2 * k + 1) - k) * px
        d = math.hypot(x, y)
        if d > r:
            continue
        p, q = T._nokta(la * rad, lo * rad, math.atan2(x, y), d / R)
        z = Y.kot2(F, K, H, p, q)
        r0 = R + z
        az, _, _ = T.dunya(p, q, r0, 0.0, 0.0, 384400.0)
        W, Z, D = np.empty(3000), np.empty(3000), np.empty(3000)
        U, UK, A, C2, C = np.empty(B.N_ACI), np.empty(B.N_ACI), np.zeros((B.N_ACI, 5)), np.zeros((B.N_ACI, 5)), np.zeros(B.N_S)
        for j in range(B.N_ACI):
            t = Y.isin2(F, K, H, p, q, r0, az + j - B.YARI, W, Z, D)
            B.kesit(W, Z, D, t, U, UK, A, C2, j)
        B.olculer(U, UK, A, C2, p, q, r0, az, L, C)
        S[m, :B.N_S] = C
        S[m, B.N_S], S[m, B.N_S + 1], S[m, B.N_S + 2] = p, q, z
    return S


def liste():
    oku = lambda ad: list(csv.DictReader(open(BU / ad, encoding="utf-8-sig")))
    ust = [dict(a, kume="üst") for a in oku("olcut_yerler.csv")[:30]]
    var = {a["aday"] for a in ust}
    aday = [a for a in oku("olcut_hucreler.csv") if float(a["puan"]) > 0 and a["aday"] not in var]
    k = np.random.default_rng(7).choice(len(aday), 30, replace=False)
    return ust + [dict(aday[i], sira=0, kume="rastgele") for i in sorted(k)]


def main(i, n):
    H, L, cik = kure.uzak(), T.librasyon(), []
    ix = {k: j for j, k in enumerate(B.AD)}
    for a in liste()[i::n]:
        t0 = time.time()
        la, lo, az, uf = (float(a[k]) for k in ("enlem", "boylam", "azimut", "ufuk_km"))
        yari = min(40.0, max(18.0, .55 * uf + 10))
        m = T._nokta(la * rad, lo * rad, az * rad, min(.5 * uf, 30) * 1000 / R)
        F, K = Y.pencere(round(m[0], 3), round((m[1] + 180) % 360 - 180, 3), yari)
        S = noktalar(F, K, H, la, lo, L)
        S = S[S[:, -1] != 0]
        q, y = G.puan(S), G.yakinlik(S)
        e = int(np.argmax(q))
        cik.append(dict(sira=int(a["sira"]), kume=a["kume"], kaba_puan=float(a["puan"]), ince_puan=float(q[e]), kaba_yakinlik=float(a["yakinlik"]), ince_yakinlik=float(y[e]), kaba_heybet=float(a["heybet"]), ince_heybet=float(q[e] / max(y[e], 1e-9)), enlem=float(S[e, -3]), boylam=float((S[e, -2] + 180) % 360 - 180), kot=float(S[e, -1]),
                        boy=float(S[e, ix["boy_4"]]), gorunme=float(S[e, ix["gorunme"]]), dunya_yuk=float(S[e, ix["dunya_yuk"]]), ufuk_km=float(S[e, ix["ufuk_km"]]), azimut=float(S[e, ix["azimut"]]), kaba_aday=int(a["aday"])))
        c = cik[-1]
        print(c["sira"], c["kume"], "puan kaba", round(c["kaba_puan"], 2), "ince", round(c["ince_puan"], 2), "| yakınlık", round(c["kaba_yakinlik"], 3), round(c["ince_yakinlik"], 3), "| heybet", round(c["kaba_heybet"], 1), round(c["ince_heybet"], 1), round(time.time() - t0), "sn", flush=True)
        (T.VERI / f"olcut_ince_{i}.json").write_text(json.dumps(cik), encoding="utf-8")


def ozet():
    from scipy.stats import spearmanr
    C = [a for f in sorted(T.VERI.glob("olcut_ince_[0-9].json")) for a in json.loads(f.read_text(encoding="utf-8"))]
    al = lambda k: np.array([a[k] for a in C])
    k, i, u = al("kaba_puan"), al("ince_puan"), al("kume") == "üst"
    s = lambda a, b: round(float(spearmanr(a, b)[0]), 3)
    r = dict(yer=len(C), sira_bagintisi=s(k, i), ust=s(k[u], i[u]), rastgele=s(k[~u], i[~u]), yakinlik=s(al("kaba_yakinlik"), al("ince_yakinlik")), heybet=s(al("kaba_heybet"), al("ince_heybet")), ortanca_oran=round(float(np.median(i / np.maximum(k, 1e-6))), 3), ust_ortanca_oran=round(float(np.median(i[u] / k[u])), 3),
             ilk10_ortak=len(set(np.argsort(-k)[:10].tolist()) & set(np.argsort(-i)[:10].tolist())), kosul3=bool(spearmanr(k, i)[0] >= .8))
    print(json.dumps(r, ensure_ascii=False, indent=1))
    G.yaz(BU / "olcut_ince.csv", [{q: (round(v, 4) if isinstance(v, float) else v) for q, v in a.items()} for a in sorted(C, key=lambda a: -a["ince_puan"])])
    son = json.loads((BU / "olcut_sonuc.json").read_text(encoding="utf-8"))
    son["ince"] = r
    (BU / "olcut_sonuc.json").write_text(json.dumps(son, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ozet() if sys.argv[1] == "ozet" else main(int(sys.argv[1]), int(sys.argv[2]))
