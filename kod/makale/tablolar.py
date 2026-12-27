"""Makalenin tabloları sonuç dosyalarından -> tables/Table_1..4.csv. Betikte T[2]..T[5], metinde Table 1..4.
  python kod/makale/tablolar.py"""
import csv, json, sys
from pathlib import Path
BU = Path(__file__).resolve().parent
A = BU.parent
CIK = A.parent / "tables"
sys.stdout.reconfigure(encoding="utf-8")
J = lambda ad: json.loads((A / ad).read_text(encoding="utf-8"))
C = lambda ad: list(csv.DictReader(open(A / ad, encoding="utf-8-sig")))
T = {}
ol, isk, duy, hrt, inc, gk, sn, yr, eg, yer = J("olcut/olcut_sonuc.json"), J("isik/isik_sonuc.json"), J("isik/duyarlilik.json"), J("isik/denetim_harita.json"), J("isik/denetim_ince.json"), J("isik/gok_denetim.json"), J("sinama/sinama_sonuc.json"), J("sinama/yarim.json"), J("yer/denetim_egim.json"), J("yer/yer_sonuc.json")
kb = J("yer/denetim_kaba.json")
h = [v["59 m"]["hata"] for v in sn["A"].values() if v["59 m"]["hata"] == v["59 m"]["hata"]]
gol = J("isik/denetim_foto.json")
T[2] = [["Test", "Limit set beforehand", "Result", "Outcome"],
 ["Earth-to-ridge angle in Apollo 17 photographs, 59 m model", "≤0.5° in every frame", f"{min(h):.2f}-{max(h):.2f}° (4 frames)", "met"],
 ["Skyline beyond 3 km, 59 m model, median of frames", "≤0.3°", f"{sn['B']['59 m']['uzak_ortanca']:.3f}° ({sn['B']['59 m']['uzak_kare']} frames)", "met"],
 ["Skyline beyond 3 km, 237 m model, median of frames", "≤0.5°", f"{sn['B']['237 m']['uzak_ortanca']:.3f}° ({sn['B']['237 m']['uzak_kare']} frames)", "met"],
 ["Places kept in the top ten when X and d₀ vary", "≥7 of 10", f"{ol['agirlik_sabit']['temel_ilk10_ile_ortak']:.1f}", "not met"],
 ["Places in the top ten in over half of 2000 trials", "≥5", f"{ol['agirlik_serbest']['kabul50']}", "met"],
 ["S at 60 places, 237 m against 60 m models, rank correlation", "≥0.8", f"{ol['ince']['sira_bagintisi']:.2f}", "met"],
 ["Sub-Earth and subsolar points against Horizons", "≤0.1°", f"{gk['Dünya']['en_buyuk']:.3f}° and {gk['Güneş']['en_buyuk']:.2f}°", "not met for the Sun"],
 ["Sun visibility against published LOLA maps, 1000 points", "r ≥0.95, median difference ≤0.03", f"{hrt['Güneş']['baginti']:.3f}, {hrt['Güneş']['ortanca_mutlak_fark']:.3f}", "met"],
 ["Earth visibility against published LOLA maps, 1000 points", "r ≥0.95, median difference ≤0.03", f"{hrt['Dünya']['baginti']:.3f}, {hrt['Dünya']['ortanca_mutlak_fark']:.3f}", "met"],
 ["Ssun under 150 definitions, rank correlation of cells", "≥0.90", f"{duy['en_az']:.2f} (lowest)", "met"],
 ["Ssun at 60 places, 237 m against 60 m models, rank correlation", "≥0.8", f"{inc['sira_bagintisi']:.2f}", "met"],
 ["Shadows in Apollo 17 photographs", "at least 2% of the strip in shadow", "0.1% in shadow", "inconclusive"],
 ["Position of the candidate-region map", "≤1 km", "<0.3 km", "met"],
 ["Landable points that also pass on 5 m models", "≥90%", f"{100 * eg['hepsi']['uygun_pay']:.2f}% of {eg['hepsi']['inilebilir']:,}", "met"],
 ["Access to a landable point, 237 m against 60 m models, 60 places", "≥80% agreement", f"{100 * kb['uyusma']:.0f}%", "met"],
 ["90th percentile of S over its median, well-lit points with good Earth visibility", "≥2", f"{yer['ikisi_de_iyi_isiksiz']['y90_bolu_ortanca']:.1f}", "met"]]
# Tablo 3: ufuk farkının uzaklığa göre değişimi
import numpy as np
D = np.load(A.parent / "veri" / "apollo" / "fark.npz")
ku = {r["kare"] for r in C("sinama/sinama_kareler.csv") if r["durak"] != "A"}
T[3] = [["Skyline distance", "237 m model", "59 m model", "5 m model"]]
X = {m: np.hstack([D[k] for k in D.files if k.endswith("|" + m) and k.split("|")[0] in ku]) for m in ("237 m", "59 m", "5 m")}      # azimut, fotoğraf, hesap, ufuk uzaklığı (m)
for a, b in ((.1, 1), (1, 3), (3, 10), (10, 20), (20, 60)):
    s = [f"{a:g}-{b:g} km"]
    for m, x in X.items():
        d = (x[1] - x[2])[(x[3] >= 1e3 * a) & (x[3] < 1e3 * b)]
        s.append(f"{np.sqrt(np.mean(d ** 2)):.2f}° ({np.percentile(abs(d), 95):.2f}°)")
    T[3].append(s)
Y, E6 = {r["harf"]: r for r in C("isik/isik_yerler.csv")}, J("makale/ek_hesap.json")["altida"]
Z, K6 = {r["harf"]: r for r in C("isik/isik_zaman.csv")}, J("makale/kesit6.json")
ad = {"a": "Main, 65 km", "b": "Banachiewicz, 22 km", "c": "Harlan, 86 km", "d": "Schomberger, 118 km", "e": "Vallis Inghirami, 52 km", "f": "Sylvester, 43 km"}
yn = lambda v, p, n: f"{abs(v):.1f}° {p if v > 0 else n}"
T[4] = [["Site", "Position", "Nearest named feature", "S", "Ridge distance and elevation", "Whole disc visible", "Ssun", "Favourable instants", "Length: median, longest", "Local time"]]
for q in "abcdef":
    y, e, z = Y[q], E6[q], Z[q]
    iyi = z["yilda_gun"] != ""
    T[4].append([q, f"{yn(float(y['enlem']), 'N', 'S')}, {yn(float(y['boylam']), 'E', 'W')}", ad[q], f"{e['puan']:.1f}°", f"{e['ufuk_km']:.0f} km, {e['ufuk']:.1f}°", f"{100 * e['gorunme']:.0f}%", f"{float(y['isikli']):.1f}°" if float(y["isikli"]) >= .05 else "<0.1°",
                 f"{float(z['iyi_yuzde']):.1f}%, {float(z['yilda_gun']):.0f} days a year" if iyi else "none", f"{float(z['sure_ortanca_gun']):.1f}, {float(z['sure_en_uzun_gun']):.1f} days" if iyi else "", {"b": "morning", "c": "morning", "e": "afternoon"}.get(q, "")])
G, S = {r["bolge"]: r for r in C("yer/bolge_gezi.csv")}, {r["bolge"]: r for r in C("yer/bolge_sonuc.csv")}
kr = J("yer/kare20.json")
T[5] = [["Region", "S within a walk", "Ssun within a walk", "S at landable points", "Earth visible", "Earth within 5° of the skyline", "Sun visible"]]
for q in sorted(G, key=lambda q: -float(G[q]["isiksiz_gezi"])):
    g, s = G[q], S[q]
    T[5].append([q, f"{float(g['isiksiz_gezi']):.1f}°", f"{float(g['isikli_gezi']):.1f}°", f"{float(s['isiksiz_y95']):.1f}°", f"{float(s['dunya_ortanca']):.0f}%", f"{float(s['yakin_ortanca']):.0f}%", f"{float(s['gunes_ortanca']):.0f}%"])
T[5].append(["Limb squares, median", f"{kr['isiksiz']['50']:.1f}°", f"{kr['isikli']['50']:.1f}°", "", "", "", ""])
T[5].append(["Limb squares, 90th percentile", f"{kr['isiksiz']['90']:.1f}°", f"{kr['isikli']['90']:.1f}°", "", "", "", ""])

if __name__ == "__main__":
    CIK.mkdir(parents=True, exist_ok=True)
    md = []
    for n, t in T.items():
        if len(t) < 2:
            continue
        with open(CIK / f"Table_{n - 1}.csv", "w", newline="", encoding="utf-8-sig") as g:
            csv.writer(g).writerows(t)
        md.append(f"<{n}>\n" + "\n".join("| " + " | ".join(r) + " |" + ("\n|" + "---|" * len(r) if i == 0 else "") for i, r in enumerate(t)))
    print("\n\n".join(md))
