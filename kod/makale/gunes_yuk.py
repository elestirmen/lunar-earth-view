"""Altı yerde, Dünya sırta yakın ve en az yarısı aydınlıkken Güneş'in yüksekliği (neden üç yerde iyi an yok?).
  python kod/makale/gunes_yuk.py   -> gunes_yuk.json"""
import csv, json, sys
from pathlib import Path
BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU.parent), str(BU.parent / "olcut"), str(BU.parent / "isik")]
import numpy as np
import gok, isik as I, tara as T, zaman
sys.stdout.reconfigure(encoding="utf-8")
H, L, S = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5, gok.seri(2), {}
for r in csv.DictReader(open(BU.parent / "isik/isik_yerler.csv", encoding="utf-8-sig")):
    la, lo = float(r["enlem"]), float(r["boylam"])
    C = zaman.cizelge(*I.BOS, H, la, lo, T.R + T.kot(H, la, lo), L, 1)
    g = np.array([T.dunya(la, lo, T.R, q[3], q[4], 149.6e6)[1] for q in L])
    k = C[:, 4] > 0
    S[r["harf"]] = dict(pay=round(float(k.mean()), 3), gunes_ortanca=round(float(np.median(g[k])), 1), gunes_y90=round(float(np.percentile(g[k], 90)), 1), gunes_en_yuksek=round(float(g[k].max()), 1), ufkun_ustunde=round(float((g[k] > 0).mean()), 3))
    print(r["harf"], S[r["harf"]], flush=True)
(BU / "gunes_yuk.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
