"""Ham verileri indirir (yaklaşık 5 GB) ve veri/ altındaki yerlerine koyar. Boyutu tutan dosya yeniden indirilmez.
  python kod/veri_indir.py            -> hepsi
  python kod/veri_indir.py --liste    -> yalnız dosyaları ve durumlarını yazar
60 m'lik modellerin gereken parçalarını yakin.py kendisi indirir. LPSC bildirisindeki bölge haritası elle konur (README)."""
import shutil, sys, urllib.request
from pathlib import Path
V = Path(__file__).resolve().parent.parent / "veri"
MIT, PGDA = "https://imbrium.mit.edu/", "https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/"
D = {"SLDEM2015_128_FLOAT.IMG": (MIT + "DATA/SLDEM2015/GLOBAL/FLOAT_IMG/SLDEM2015_128_60S_60N_000_360_FLOAT.IMG", 2831155200),
     "LDEM_60S_240M.IMG": (MIT + "DATA/LOLA_GDR/POLAR/IMG/LDEM_60S_240M.IMG", 120435200),
     "LDEM_60N_240M.IMG": (MIT + "DATA/LOLA_GDR/POLAR/IMG/LDEM_60N_240M.IMG", 120435200),
     "ldem_64.img": (MIT + "DATA/LOLA_GDR/CYLINDRICAL/IMG/LDEM_64.IMG", 530841600),
     "iau/ay.zip": ("https://asc-planetarynames-data.s3.us-west-2.amazonaws.com/MOON_nomenclature_center_pts.zip", None),
     "apollo/NAC_DTM_APOLLO17.TIF": ("https://pds.lroc.asu.edu/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/APOLLO17/NAC_DTM_APOLLO17.TIF", 463397471)}
for a in ("65N_240M_201608", "65S_240M_201608", "65N_240M_201608_EARTH", "65S_240M_201608_EARTH"):
    D[f"isik/AVGVISIB_{a}.IMG"] = (MIT + f"EXTRAS/ILLUMINATION/IMG/AVGVISIB_{a}.IMG", 82432800)
for s in ("Site01", "Site06", "Site23", "Haworth"):
    D[f"yer/kaynak/dem_{s}.tif"] = (PGDA + f"{s}/{s}_final_adj_5mpp_surf.tif", None)
for r in (V / "apollo" / "kareler.txt").read_text().splitlines():
    if r.strip():
        _, m, a, b = r.split()
        for n in range(int(a), int(b) + 1):
            D[f"apollo/kare/AS17-{m}-{n}.jpg"] = (f"https://apollojournals.org/alsj/a17/AS17-{m}-{n}HR.jpg", None)


def main():
    for ad, (u, boy) in D.items():
        y = V / ad
        var = y.exists() and (boy is None or y.stat().st_size == boy)
        if "--liste" in sys.argv or var:
            print("var  " if var else "yok  ", ad, u)
            continue
        y.parent.mkdir(parents=True, exist_ok=True)
        g = y.with_name(y.name + ".indiriliyor")
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r, open(g, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if boy is not None and g.stat().st_size != boy:
            raise SystemExit(f"{ad}: boyut tutmadı ({g.stat().st_size}, beklenen {boy})")
        g.replace(y)
        print("indi ", ad, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
