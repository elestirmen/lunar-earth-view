"""Denetim 4: ışıklı puan, daha önce ölçülen aynı 60 yerde ayrıntılı yükseklik verisiyle (60 m). Kaba noktanın 1 km çevresinde 200 m aralıkla noktalar denenir, en iyisi alınır.
  python kod/isik/ince_isik.py i n   -> dilim (veri/isik/ince_i.json);   python ... ozet   -> isik_ince.csv"""
import csv
import json
import math
import sys
import time

import numpy as np

import gok
import isik as I
import tara as T
import yakin as Y

BU, V = gok.BU, T.VERI / "isik"


def main(i, n):
    H, L, A = np.asarray(np.load(T.VERI / "kure64.npy", mmap_mode="r")), gok.seri(2), list(csv.DictReader(open(BU.parent / "olcut" / "olcut_ince.csv", encoding="utf-8-sig")))
    H128 = np.load(T.VERI / "kure128.npy", mmap_mode="r")
    a0 = np.load(T.VERI / "olcut_tablo.npz")
    TLA, TLO, TZ = a0["la"], a0["lo"], a0["z"]
    son = []
    for a in A[i::n]:
        t0, k = time.time(), int(a["kaba_aday"])
        la, lo, az, uf = float(TLA[k]), float((TLO[k] + 180) % 360 - 180), float(a["azimut"]), float(a["ufuk_km"])
        aday = sorted((abs(float(f.stem.split("_")[0]) - la) + abs((float(f.stem.split("_")[1]) - lo + 180) % 360 - 180) * math.cos(la * T.rad), f) for f in (T.VERI / "pencere").glob("*.npz"))
        F = K = None
        for _, f in aday[:4]:                                                     # önceki ölçümde indirilen pencereler; gözlemciyi içine alan ilk pencere
            p, q, r = (float(v) for v in f.stem.split("_"))
            F, K = Y.pencere(p, q, r)
            y, x = Y.satir_sutun(K, la, lo)
            if 0 < y < F.shape[0] - 1 and 0 < x < F.shape[1] - 1:
                break
            F = None
        if F is None:
            print("pencere yok", a["enlem"], a["boylam"])
            continue
        P = np.array([T._nokta(la * T.rad, lo * T.rad, math.atan2(x, y), math.hypot(x, y) / T.R) for y in np.arange(-1000, 1001, 200.) for x in np.arange(-1000, 1001, 200.) if math.hypot(x, y) <= 1000])
        z = np.array([Y.kot2(F, K, H, *p) for p in P])
        C, _ = I.hepsi(F, K, H, P[:, 0], P[:, 1], z, L, 60.0, .02, False)
        e = int(C[:, 1].argmax())
        son.append(dict(kume=a["kume"], kaba_aday=k, enlem=P[e, 0], boylam=(P[e, 1] + 180) % 360 - 180, ince_isikli=C[e, 1], ince_isiksiz=C[e, 0], iyi_zaman=C[e, 2], en_iyi_isiksiz=C[:, 0].max()))
        (V / f"ince_{i}.json").write_text(json.dumps([{q: (float(v) if not isinstance(v, (str, int)) else v) for q, v in s.items()} for s in son]))
        print(i, len(son), round(time.time() - t0, 1), "sn", flush=True)


def ozet():
    from scipy.stats import spearmanr
    S = [s for f in sorted(V.glob("ince_*.json")) for s in json.loads(f.read_text())]
    d = np.load(T.VERI / "olcut_tablo.npz")
    k = np.array([s["kaba_aday"] for s in S])
    H = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5
    C, _ = I.hepsi(*I.BOS, H, d["la"][k].astype(float), d["lo"][k].astype(float), d["z"][k].astype(float), gok.seri(2), 240.0, .03, False)
    for s, c in zip(S, C):
        s.update(kaba_isikli=float(c[1]), kaba_isiksiz=float(c[0]))
    x, y = np.array([s["kaba_isikli"] for s in S]), np.array([s["ince_isikli"] for s in S])
    r = dict(yer=len(S), sira_bagintisi=round(float(spearmanr(x, y)[0]), 3), ortanca_oran=round(float(np.median(y[x > .1] / x[x > .1])), 3), gecti=bool(spearmanr(x, y)[0] >= .8), kaba_sifira_yakin=int((x < .1).sum()), bunlarin_ince_en_buyugu=round(float(y[x < .1].max()), 2) if (x < .1).any() else None)
    print(json.dumps(r, ensure_ascii=False))
    (BU / "denetim_ince.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(BU / "isik_ince.csv", "w", newline="", encoding="utf-8-sig") as g:
        w = csv.DictWriter(g, S[0].keys())
        w.writeheader()
        w.writerows([{q: (round(v, 4) if isinstance(v, float) else v) for q, v in s.items()} for s in S])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ozet() if sys.argv[1] == "ozet" else main(int(sys.argv[1]), int(sys.argv[2]))
