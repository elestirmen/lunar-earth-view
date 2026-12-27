"""Yerinde manzara, kenar kuşağında: rastgele inilebilir noktalarda (237 m'lik model) puanlar; güney kutbunda aynı kaba ölçümle karşılaştırma.
  python kod/yer/yerinde.py   -> yerinde.json, veri/yer/yerinde.npz"""
import json
import sys

import numpy as np

import kusak as Q
from kusak import I, T, gok

sys.stdout.reconfigure(encoding="utf-8")
H, r = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5, np.random.default_rng(11)


def rastgele(n, kosul):
    la, lo = np.degrees(np.arcsin(r.uniform(-1, 1, 12 * n))), r.uniform(-180, 180, 12 * n)
    c = np.degrees(np.arccos(np.cos(np.radians(la)) * np.cos(np.radians(lo))))
    k = np.nonzero(kosul(la, lo, c))[0]
    k = k[Q.hepsi(*I.BOS, H, la[k], lo[k], 237.0, 100.0) == 0][:n]
    return la[k], lo[k]


o, S = {}, {}
for ad, n, f in (("kenar kuşağı, 60°'den aşağı enlemler", 25000, lambda la, lo, c: (abs(la) < 60) & (c >= 60) & (c <= 100)), ("kenar kuşağı, Dünya ortalama 0-15° yüksekte", 12000, lambda la, lo, c: (abs(la) < 60) & (c >= 75) & (c <= 90)), ("güney kutbu 6° (kaba model)", 6000, lambda la, lo, c: la <= -84)):
    if "kutbu" in ad:
        z = r.uniform(np.sin(np.radians(84)), 1, 4 * n)
        la, lo = -np.degrees(np.arcsin(z)), r.uniform(-180, 180, 4 * n)
        k = Q.hepsi(*I.BOS, H, la, lo, 237.0, 100.0) == 0
        la, lo = la[k][:n], lo[k][:n]
    else:
        la, lo = rastgele(n, f)
    z = np.array([T.kot(H, a, b) for a, b in zip(la, lo)])
    C = I.hepsi(*I.BOS, H, la, lo, z, gok.seri(2), 240.0, .03, False)[0]
    y = lambda v, q: round(float(np.percentile(v, q)), 2)
    o[ad] = dict(nokta=len(la), isiksiz={q: y(C[:, 0], q) for q in (50, 75, 95, 99, 100)}, isikli={q: y(C[:, 1], q) for q in (50, 75, 95, 99, 100)}, iyi_an_yuzde={q: y(100 * C[:, 2], q) for q in (50, 75, 95, 100)}, yakin_ortanca=y(100 * C[:, 3], 50), isiksiz_1_ustu=round(float((C[:, 0] > 1).mean()), 3), isikli_05_ustu=round(float((C[:, 1] > .5).mean()), 3))
    S[ad] = np.c_[la, lo, C]
d = np.load(T.VERI / "yer" / "kutup.npz")["C"]
o["güney kutbu 6° (60 m, asıl hesap)"] = dict(nokta=len(d), isiksiz={q: round(float(np.percentile(d[:, 2], q)), 2) for q in (50, 75, 95, 99, 100)}, isikli={q: round(float(np.percentile(d[:, 3], q)), 2) for q in (50, 75, 95, 99, 100)}, iyi_an_yuzde={q: round(float(np.percentile(100 * d[:, 4], q)), 2) for q in (50, 75, 95, 100)}, isiksiz_1_ustu=round(float((d[:, 2] > 1).mean()), 3), isikli_05_ustu=round(float((d[:, 3] > .5).mean()), 3))
np.savez(T.VERI / "yer" / "yerinde.npz", kusak=S["kenar kuşağı, 60°'den aşağı enlemler"])
for k, v in o.items():
    print(k, v)
(Q.BU / "yerinde.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
