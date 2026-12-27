"""18,6 yıl boyunca Dünya'nın ve Güneş'in Ay üstündeki alt noktaları; JPL Horizons ile karşılaştırma.
  python kod/isik/gok.py   -> veri/isik/horizons.txt, gok_denetim.json
ephem kütüphanesi Güneş'in boylamında 0,37°'ye kadar sapıyor; bu yüzden hesapta Horizons'un konumları kullanılır (gok.npy)."""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ephem
import numpy as np

import bakis as B
import tara as T

BU, V = Path(__file__).resolve().parent, T.VERI / "isik"


def seri(adim=1):
    """(n, 5): Dünya'nın alt noktası (boylam, enlem; derece), uzaklığı (km), Güneş'in alt noktası (boylam, enlem). JPL Horizons, 12 saat 10 dakika arayla 18,6 yıl."""
    y = V / "gok.npy"
    if not y.exists():
        H = oku("horizons_ince.txt", "'730 min'", "'14,15,20'")
        np.save(y, np.c_[H[:, 1:3], H[:, 5] * 149597870.7, H[:, 3:5]])
    return np.load(y)[::adim]


def oku(ad, adim, nicelik):
    y = V / ad
    if not y.exists():
        p = dict(format="json", COMMAND="'301'", OBJ_DATA="NO", MAKE_EPHEM="YES", EPHEM_TYPE="OBSERVER", CENTER="'500@399'", START_TIME="'2026-Jan-01 00:00'", STOP_TIME="'2044-Aug-12 00:00'", STEP_SIZE=adim, QUANTITIES=nicelik, CSV_FORMAT="YES", CAL_FORMAT="JD", ANG_FORMAT="DEG")
        y.write_text(json.load(urllib.request.urlopen("https://ssd.jpl.nasa.gov/api/horizons.api?" + urllib.parse.urlencode(p), timeout=100))["result"], encoding="utf-8")
    s = y.read_text(encoding="utf-8")
    r = [[c.strip() for c in a.split(",")] for a in s.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()]
    return np.array([[float(c) for c in a if c and c.replace(".", "", 1).replace("-", "", 1).isdigit()] for a in r])      # JD, Dünya boylam, enlem, Güneş boylam, enlem, [uzaklık, hız]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    H = oku("horizons.txt", "'241 h'", "'14,15'")
    print(H.shape, H[0])
    A = np.array([B.an(ephem.Date(j - 2415020.0)) for j in H[:, 0]])
    f = lambda a, b: (a - b + 180) % 360 - 180
    r = {}
    for ad, i, k in (("Dünya", (0, 1), (1, 2)), ("Güneş", (3, 4), (3, 4))):
        x, y = f(A[:, i[0]], H[:, k[0]]) * np.cos(np.radians(H[:, k[1]])), A[:, i[1]] - H[:, k[1]]
        q = np.hypot(x, y)
        r[ad] = dict(an=len(q), en_buyuk=round(float(q.max()), 3), ortanca=round(float(np.median(q)), 3), boylam_en_buyuk=round(float(abs(x).max()), 3), enlem_en_buyuk=round(float(abs(y).max()), 3), boylam_ort=round(float(x.mean()), 3), enlem_ort=round(float(y.mean()), 3))
    print(json.dumps(r, ensure_ascii=False, indent=1))
    (BU / "gok_denetim.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
