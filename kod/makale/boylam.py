"""60°'den yüksek enlemlerde ışıklı puanın kalan payı, orta meridyene uzaklığa göre.
  python kod/makale/boylam.py   -> boylam.json"""
import csv, json, sys
from pathlib import Path
import numpy as np
BU = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
R = list(csv.DictReader(open(BU.parent / "isik/isik_hucreler.csv", encoding="utf-8-sig")))
la, lo, v, s = (np.array([float(r[k]) for r in R]) for k in ("enlem", "boylam", "isikli", "hucre_isiksiz"))
o = {}
for a, b in ((0, 30), (30, 60), (60, 90), (90, 180)):
    m = (abs(la) > 60) & (s > .5) & (abs(lo) >= a) & (abs(lo) < b)
    o[f"{a}-{b}"] = dict(hucre=int(m.sum()), oran_ortanca=round(float(np.median(v[m] / s[m])), 3), en_yuksek=round(float(v[m].max()), 2))
print(o)
(BU / "boylam.json").write_text(json.dumps(o, indent=1), encoding="utf-8")
