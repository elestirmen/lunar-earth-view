"""Güney kutbu özeti, dokuz aday bölge, ikincil ölçüt sınaması ve Orientale.
  python kod/yer/ozet_yer.py   -> bolge_sonuc.csv, yer_sonuc.json"""
import csv
import json
import sys
from pathlib import Path

BU = Path(__file__).resolve().parent
sys.path[:0] = [str(BU), str(BU.parent), str(BU.parent / "olcut")]
import numpy as np
from scipy.stats import spearmanr

import saglamlik as G
import tara as T

sys.stdout.reconfigure(encoding="utf-8")
d, e_ = (dict(np.load(T.VERI / "yer" / f).items()) for f in ("kutup.npz", "kutup_ek.npz"))
kut = np.r_[np.ones(len(d["la"]), bool), np.zeros(len(e_["la"]), bool)]                 # kutba 6°'den yakın olanlar
d = {k: np.concatenate([d[k], e_[k]]) for k in d}
C = d["C"]
gun, dun, p0, p1, iyi, yakin = C[:, 0], C[:, 1], C[:, 2], C[:, 3], C[:, 4], C[:, 5]
assert np.isfinite(C).all()
B = json.loads((BU / "bolgeler.json").read_text(encoding="utf-8"))["bolge"]
nasa = (dun >= .25) & (gun >= .05) & kut
y = lambda v, q: round(float(np.percentile(v, q)), 2)
R = []


def ekle(ad, k, **e):
    if k.sum() == 0:
        R.append(dict(bolge=ad, nokta=0))
        return
    R.append(dict(bolge=ad, nokta=int(k.sum()), disarida_pay=round(float((k & ~kut).sum() / k.sum()), 2), nasa_kosullu=int((k & (dun >= .25) & (gun >= .05)).sum()), dunya_ortanca=y(100 * dun[k], 50), gunes_ortanca=y(100 * gun[k], 50), yakin_ortanca=y(100 * yakin[k], 50), isiksiz_ortanca=y(p0[k], 50), isiksiz_y95=y(p0[k], 95), isiksiz_en_yuksek=y(p0[k], 100), isikli_en_yuksek=y(p1[k], 100), iyi_an_en_yuksek=y(100 * iyi[k], 100), **e))


for ad, b in B.items():
    P = np.array(b["kose_km"])
    ekle(ad, (d["x"] >= P[:, 0].min()) & (d["x"] <= P[:, 0].max()) & (d["y"] >= P[:, 1].min()) & (d["y"] <= P[:, 1].max()), enlem=b["enlem"], boylam=b["boylam"])
ekle("6° içindeki bütün inilebilir noktalar", kut)
ekle("NASA koşullarını sağlayanlar", nasa)
G.yaz(BU / "bolge_sonuc.csv", [{**dict.fromkeys(R[0]), **r} for r in R])
for r in R:
    print(r)
q = nasa.copy()
eg, ed = np.percentile(gun[nasa], 75), np.percentile(dun[nasa], 75)
u = nasa & (gun >= eg) & (dun >= ed)
o = dict(nasa_kosullu=int(nasa.sum()), ust_ceyrek_sinirlari=dict(gunes=round(float(eg), 3), dunya=round(float(ed), 3)), ikisi_de_iyi=int(u.sum()))
for ad, k in (("nasa", nasa), ("ikisi_de_iyi", u)):
    o[ad + "_isiksiz"] = dict(y10=y(p0[k], 10), ortanca=y(p0[k], 50), y90=y(p0[k], 90), en_yuksek=y(p0[k], 100), y90_bolu_ortanca=round(float(np.percentile(p0[k], 90) / max(np.median(p0[k]), 1e-6)), 1))
o["ikincil_olcut_gecti"] = bool(np.percentile(p0[u], 90) >= 2 * np.median(p0[u]))
o["baginti"] = dict(gunes=round(float(spearmanr(p0[nasa], gun[nasa])[0]), 2), dunya=round(float(spearmanr(p0[nasa], dun[nasa])[0]), 2))
K = [a for a in csv.DictReader(open(BU / "kusak_hucreler.csv", encoding="utf-8-sig"))] if (BU / "kusak_hucreler.csv").exists() else []
if K:
    la, lo = np.array([float(a["enlem"]) for a in K]), np.array([float(a["boylam"]) for a in K])
    al = lambda k: np.array([float(a[k]) for a in K])
    f = np.radians
    uz = np.degrees(np.arccos(np.clip(np.sin(f(la)) * np.sin(f(-19.4)) + np.cos(f(la)) * np.cos(f(-19.4)) * np.cos(f(lo + 92.8)), -1, 1))) * T.R * T.rad / 1000
    s = al("isikli_gezi")
    for ad, r in (("Orientale, Cordillera halkasının içi (465 km)", 465),):
        k = uz <= r
        i = np.nonzero(k)[0][s[k].argmax()]
        o["orientale"] = dict(alan=ad, hucre=int(k.sum()), isikli_gezi_ortanca=round(float(np.median(s[k])), 2), en_yuksek=round(float(s[k].max()), 2), en_yuksek_yer=[float(la[i]), float(lo[i])], en_yuksegin_sirasi=int((s > s[i]).sum()) + 1, kusak_ortanca=round(float(np.median(s)), 2))
    m = al("isikli") > .5
    o["kusak"] = {f"{a}-{b}": dict(hucre=int(k.sum()), gezi_en_yuksek=round(float(s[k].max()), 2), en_iyiye_inilen=round(float(al("en_iyiye_inilir")[k & m].mean()), 2) if (k & m).any() else None) for a, b in ((0, 30), (30, 60), (60, 90)) for k in [(abs(la) >= a) & (abs(la) < b)]}
print(json.dumps(o, ensure_ascii=False, indent=1))
(BU / "yer_sonuc.json").write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
