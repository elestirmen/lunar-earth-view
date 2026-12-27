"""Ek bakış (önceden konmuş bir koşul değil): sıralama değil, haritanın kendisi tanım ayrıntısına ne kadar bağlı?
  python kod/olcut/harita_saglamlik.py   -> olcut_sonuc.json'a "harita" bölümü"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from scipy.stats import spearmanr

import saglamlik as G
import tara as T

sys.stdout.reconfigure(encoding="utf-8")
d = np.load(T.VERI / "olcut_tablo.npz")
la, lo, S = d["la"].astype(float), d["lo"].astype(float), d["S"]
hc = G.hucre(la, lo)[0]
s = np.argsort(hc, kind="stable")
bas = np.nonzero(np.r_[True, hc[s][1:] != hc[s][:-1]])[0]
C = {(x, k): np.maximum.reduceat(G.puan(S, x, k)[s], bas) for x in range(3, 9) for k in range(2, 7)}
t = C[5, 4]
r = {f"X={x}, d0={k}": float(spearmanr(t, v)[0]) for (x, k), v in C.items()}
ust = lambda v, p: set(np.argsort(-v)[:int(round(p * len(v)))].tolist())
ort = {p: [len(ust(t, p) & ust(v, p)) / len(ust(t, p)) for q, v in C.items() if q != (5, 4)] for p in (.05, .10, .25)}
q = np.sort(t)[::-1]
son = dict(hucre=len(t), sira_bagintisi_en_az=min(r.values()), sira_bagintisi_ortalama=float(np.mean(list(r.values()))), ust_pay_ortak={f"%{int(p * 100)}": [round(float(np.mean(v)), 3), round(float(min(v)), 3)] for p, v in ort.items()},
           puan_1=float(q[0]), puan_10=float(q[9]), puan_50=float(q[49]), birincinin_yuzde80_ustu=int((q > .8 * q[0]).sum()), sifir_hucre=int((t < .05).sum()))
y = json.loads((G.BU / "olcut_sonuc.json").read_text(encoding="utf-8"))
y["harita"] = son
(G.BU / "olcut_sonuc.json").write_text(json.dumps(y, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(son, ensure_ascii=False, indent=1)); print({k: round(v, 3) for k, v in r.items()})
