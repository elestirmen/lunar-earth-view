"""NASA'nın dokuz aday bölgesinin sınırları: LPSC 2026 bildirisindeki ölçekli haritadan (George ve ark. 2026, https://ntrs.nasa.gov/citations/20250011660).
Sarı kutular renkten bulunur; harita, yayımlanmış ortalama Güneş görünürlüğü haritasıyla (kutup, 240 m) çakıştırılarak ölçek, dönme ve kutup yeri bulunur.
  python kod/yer/bolgeler.py   -> bolgeler.json"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import minimize

BU = Path(__file__).resolve().parent
sys.path.insert(0, str(BU.parent))
import tara as T

sys.stdout.reconfigure(encoding="utf-8")
A = np.asarray(Image.open(T.VERI / "yer" / "kaynak" / "lpsc" / "word" / "media" / "image1.png").convert("RGB"), np.float32)
S = np.memmap(T.VERI / "isik" / "AVGVISIB_65S_240M_201608.IMG", "<i2", "r", shape=(6420, 6420)).astype(np.float32) * 4e-5
sari = (A[..., 0] > 190) & (A[..., 1] > 190) & (A[..., 2] < 110)
h, w = sari.shape
g = A.mean(2)
kapali = ndi.binary_dilation(sari, iterations=2)
kapali[495:, :145] = True                                     # ölçek çubuğu
kapali[535:, 555:] = True
yazi = ndi.binary_dilation(ndi.uniform_filter((g > 245).astype(np.float32), 9) > .45, iterations=5)     # beyaz yazılar
k = ~(kapali | yazi)
k[:4], k[-4:], k[:, :4], k[:, -4:] = False, False, False, False
yy, xx = np.nonzero(k)
z = ndi.gaussian_filter(g, 1.0)[yy, xx]
SS = {}


def uyum(p, ayr=False):
    """p: kutbun x, y pikseli; km başına piksel; dönme (derece)."""
    c, s = np.cos(np.radians(p[3])), np.sin(np.radians(p[3]))
    u, v = (xx - p[0]) / p[2], (p[1] - yy) / p[2]                # km; yukarı 0° boylam, sağ doğu
    X, Y_ = u * c - v * s, u * s + v * c
    sg = round(1000 / 240 / p[2] / 2, 1)
    if sg not in SS:
        SS[sg] = ndi.gaussian_filter(S, sg)
    b = ndi.map_coordinates(SS[sg], [3209.5 - Y_ / .24, 3209.5 + X / .24], order=1)
    return float(np.corrcoef(np.minimum(z, 160), np.minimum(b, .35))[0, 1])


p0 = np.array([371.0, 378.0, 89 / 50, 0.0])
print("başlangıç bağıntısı", round(uyum(p0), 3))
en = max(((uyum([p0[0] + a, p0[1] + b, p0[2] * o, 0.0]), a, b, o) for a in range(-6, 7, 2) for b in range(-6, 7, 2) for o in (.98, .99, 1.0, 1.01, 1.02)))
r = minimize(lambda q: -uyum(q), [p0[0] + en[1], p0[1] + en[2], p0[2] * en[3], 0.0], method="Nelder-Mead", options=dict(initial_simplex=np.array([[p0[0] + en[1] + a, p0[1] + en[2] + b, p0[2] * en[3] + c, d] for a, b, c, d in ((0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, .01, 0), (0, 0, 0, .5))]), xatol=.005, fatol=1e-6, maxiter=300))
p = r.x
print("çakıştırma", p.round(3), "bağıntı", round(-r.fun, 3))
# konum hatası: dört çeyrek ayrı ayrı çakıştırılır, kaymaları karşılaştırılır
tum = (xx, yy, z)
kay = []
for a in (0, 1):
    for b in (0, 1):
        m = (tum[0] > w / 2) == bool(a)
        m &= (tum[1] > h / 2) == bool(b)
        xx, yy, z = (t[m] for t in tum)
        q = max((uyum([p[0] + i / 2, p[1] + j / 2, p[2], p[3]]), i / 2, j / 2) for i in range(-8, 9) for j in range(-8, 9))
        kay.append((round(q[1] / p[2], 2), round(q[2] / p[2], 2), round(q[0], 3)))
xx, yy, z = tum
hata = max(np.hypot(a[0], a[1]) for a in kay)
print("çeyreklerin kayması (km) ve bağıntısı", kay, "en büyük", round(float(hata), 2))
# kutular
sat, sut = [], []
AD = {"Peak near Cabeus B": (50, 253), "Haworth": (303, 217), "Malapert Massif": (370, 161), "Mons Mouton Plateau": (527, 115), "Mons Mouton": (501, 167), "Nobile Rim 1": (521, 182), "Nobile Rim 2": (651, 209), "de Gerlache Rim 2": (285, 337), "Slater Plain": (496, 467)}
KUTU = {"Peak near Cabeus B": (32, 68, 235, 271), "Haworth": (276, 330, 190, 244), "Malapert Massif": (351, 389, 142, 180), "Mons Mouton Plateau": (458, 597, 62, 166), "Mons Mouton": (487, 516, 153, 182), "Nobile Rim 1": (503, 539, 164, 200), "Nobile Rim 2": (633, 669, 191, 227), "de Gerlache Rim 2": (267, 303, 319, 355), "Slater Plain": (478, 514, 449, 485)}
son = {}
for ad, (x0, x1, y0, y1) in KUTU.items():
    def kenar(eksen, c, a, b):
        """Kabaca bilinen kenarın yakınında en sarı satır / sütun."""
        q = [(sari[max(a, 0):b, c + i].mean() if eksen == "x" else sari[c + i, max(a, 0):b].mean(), -abs(i), c + i) for i in range(-6, 7) if 0 <= c + i < (w if eksen == "x" else h)]
        return max(q)
    X0, X1, Y0, Y1 = kenar("x", x0, y0, y1), kenar("x", x1, y0, y1), kenar("y", y0, x0, x1), kenar("y", y1, x0, x1)
    c, s = np.cos(np.radians(p[3])), np.sin(np.radians(p[3]))
    P = []
    for a, b in ((X0[2], Y0[2]), (X1[2], Y0[2]), (X1[2], Y1[2]), (X0[2], Y1[2])):
        u, v = (a - p[0]) / p[2], (p[1] - b) / p[2]
        P.append((float(u * c - v * s), float(u * s + v * c)))
    m = np.mean(P, 0)
    rr = np.hypot(*m) * 1000
    son[ad] = dict(kose_km=[[round(v, 2) for v in q] for q in P], en_km=round((X1[2] - X0[2]) / p[2], 1), boy_km=round((Y1[2] - Y0[2]) / p[2], 1), enlem=round(float(-(90 - 2 * np.degrees(np.arctan(rr / 2 / T.R)))), 2), boylam=round(float(np.degrees(np.arctan2(m[0], m[1]))), 1), sari=[round(float(q[0]), 2) for q in (X0, X1, Y0, Y1)])
    print(ad, son[ad]["enlem"], son[ad]["boylam"], son[ad]["en_km"], "x", son[ad]["boy_km"], "km", son[ad]["sari"])
(BU / "bolgeler.json").write_text(json.dumps(dict(cakistirma=[round(float(v), 4) for v in p], baginti=round(-r.fun, 3), konum_hatasi_km=round(float(hata), 2), bolge=son), ensure_ascii=False, indent=1), encoding="utf-8")
