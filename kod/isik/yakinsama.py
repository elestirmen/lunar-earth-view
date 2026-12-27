"""Adım boylarının yeterliliği: altı yer ve rastgele 40 hücre. python yakinsama.py etiket buyume zaman_adimi ; sonra python yakinsama.py ozet"""
import csv, json, sys, time
import numpy as np
import gok, isik as I, kure, saglamlik as G, tara as T
sys.stdout.reconfigure(encoding="utf-8")
BU = gok.BU
A = list(csv.DictReader(open(BU.parent / "olcut" / "olcut_yerler.csv", encoding="utf-8-sig")))
Q = list(csv.DictReader(open(BU.parent / "olcut" / "olcut_hucreler.csv", encoding="utf-8-sig")))
Q = [a for a in Q if float(a["puan"]) > .5]
S = [a for a in A if float(a["kabul_ilk50"]) >= .9] + [Q[i] for i in np.random.default_rng(1).choice(len(Q), 40, replace=False)]
if sys.argv[1] != "ozet":
    t0 = time.time()
    H = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5
    la, lo = (np.array([float(a[k]) for a in S]) for k in ("enlem", "boylam"))
    z = np.array([T.kot(H, a, b) for a, b in zip(la, lo)])
    C, _ = I.hepsi(*I.BOS, H, la, lo, z, gok.seri(int(sys.argv[3])), 240.0, float(sys.argv[2]), False)
    np.save(T.VERI / "isik" / f"yak_{sys.argv[1]}.npy", C)
    print(sys.argv[1], round(time.time() - t0), "sn")
else:
    D = {f.stem[4:]: np.load(f) for f in sorted((T.VERI / "isik").glob("yak_*.npy"))}
    b = D["ince"]
    p = np.array([float(a["puan"]) for a in S])
    print("ışıksız puan: eski tabloyla en büyük fark", round(float(abs(b[:, 0] - p).max()), 3), "ortanca", round(float(np.median(abs(b[:, 0] - p))), 3))
    for k, v in D.items():
        d = v[:, 1] - b[:, 1]
        print(k, "ışıklı puan farkı: ortanca", round(float(np.median(abs(d))), 4), "en büyük", round(float(abs(d).max()), 4), "ortanca oran", round(float(np.median(v[:, 1] / np.maximum(b[:, 1], 1e-9))), 3), "bağıntı", round(float(np.corrcoef(v[:, 1], b[:, 1])[0, 1]), 5))
    for a, v in zip(S[:6], b):
        print(a["enlem"], a["boylam"], "ışıksız", round(v[0], 2), "ışıklı", round(v[1], 2), "oran", round(v[1] / v[0], 3), "| iyi zaman %", round(100 * v[2], 1), "yakın %", round(100 * v[3], 1), "yakın + yarı evre %", round(100 * v[4], 1))
    print("40 hücre: oran çeyrekler", np.percentile(b[6:, 1] / b[6:, 0], [0, 25, 50, 75, 100]).round(3))
