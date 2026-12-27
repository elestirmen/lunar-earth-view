"""Sınamanın özeti -> sinama_sonuc.json"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
BU = Path(__file__).resolve().parent
f = lambda v: float(v) if v not in ("", None, "nan") else np.nan


def oku(yol):
    return list(csv.DictReader(open(yol, encoding="utf-8-sig")))


def main():
    R, I = oku(BU / "sinama_kareler.csv"), oku(BU / "ilk" / "sinama_kareler.csv")
    A, B = [a for a in R if a["durak"] == "A"], [a for a in R if a["durak"] != "A"]
    s = dict(A={}, B={}, ilk={})
    for a in A:
        s["A"][a["kare"]] = {m: dict(foto=f(a[f"dunya_sirt_foto_{m}"]), hesap=f(a[f"dunya_sirt_hesap_{m}"]), hata=round(f(a[f"dunya_sirt_foto_{m}"]) - f(a[f"dunya_sirt_hesap_{m}"]), 2), ufuk_ortanca_fark=f(a[f"ortanca_fark_{m}"]), kok=f(a[f"kok_{m}"])) for m in ("59 m", "237 m", "5 m")}
    for m in ("59 m", "237 m", "5 m"):
        k, u, y, q = (np.array([f(a[f"{p}_{m}"]) for a in B]) for p in ("kok", "kok_uzak", "kok_yakin", "y95"))
        s["B"][m] = dict(kare=len(B), kok_ortanca=round(float(np.median(k)), 3), kok_en_buyuk=round(float(k.max()), 3), uzak_ortanca=round(float(np.nanmedian(u)), 3), uzak_en_buyuk=round(float(np.nanmax(u)), 3), uzak_kare=int(np.isfinite(u).sum()), yakin_ortanca=round(float(np.nanmedian(y)), 3), yakin_en_buyuk=round(float(np.nanmax(y)), 3),
                         yakin_kare=int(np.isfinite(y).sum()), y95_ortanca=round(float(np.median(q)), 3), kok_0_1_altinda=int((k < .1).sum()))
    s["ilk"] = {m: dict(uzak_ortanca=round(float(np.nanmedian([f(a[f"kok_uzak_{m}"]) for a in I if a["durak"] != "A"])), 3), en_buyuk=max(f(a[f"kok_{m}"]) for a in I if a["durak"] != "A")) for m in ("59 m", "237 m")}
    o = np.array([f(a.get("odak_mm")) for a in B])
    s["odak"] = dict(kare=int(np.isfinite(o).sum()), ortanca_mm=round(float(np.nanmedian(o)), 2), ceyrekler=[round(float(v), 2) for v in np.nanpercentile(o, [25, 75])], film={m: [round(float(np.nanmedian([f(a.get("odak_mm")) for a in B if a["kare"].split("-")[1] == m])), 2), int(np.isfinite([f(a.get("odak_mm")) for a in B if a["kare"].split("-")[1] == m]).sum())] for m in ("134", "137", "138", "145", "140", "146")})
    s["odak_etkisi_A"] = json.loads((BU / "odak_etkisi.json").read_text(encoding="utf-8"))
    kosul1 = [abs(v["59 m"]["hata"]) for v in s["A"].values() if np.isfinite(v["59 m"]["hata"])]
    s["kosullar"] = dict(k1=[max(kosul1), max(kosul1) <= .5], k2=[s["B"]["59 m"]["uzak_ortanca"], s["B"]["59 m"]["uzak_ortanca"] <= .3], k3=[s["B"]["237 m"]["uzak_ortanca"], s["B"]["237 m"]["uzak_ortanca"] <= .5])
    (BU / "sinama_sonuc.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=0))
    print("en büyük 8:", [(a["kare"], a["durak"], a["kok_59 m"], a["kok_237 m"], a["kok_5 m"], a["ufuk_km_59 m"]) for a in sorted(B, key=lambda a: -f(a["kok_59 m"]))[:8]])
    for d in "123456789":
        b = [a for a in B if a["durak"] == d]
        print("durak", d, len(b), {m: round(float(np.median([f(a[f"kok_{m}"]) for a in b])), 3) for m in ("59 m", "237 m", "5 m")}, "kabartı", round(float(np.median([f(a["kabartı_59 m"]) for a in b])), 1), "yönler", sorted(round(f(a["yon_59 m"])) for a in b)[::4])


if __name__ == "__main__":
    main()
