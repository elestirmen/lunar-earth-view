"""Makalenin şekilleri (İngilizce etiketli, 180 mm, 450 dpi) -> figures/
  python kod/makale/sekiller.py 1 3 5   (numara verilmezse hepsi)"""
import csv, json, math, os, sys
from pathlib import Path
os.environ.setdefault("NUMBA_NUM_THREADS", "6")
BU = Path(__file__).resolve().parent
A = BU.parent
sys.path[:0] = [str(A), str(A / "olcut"), str(A / "isik"), str(A / "yer"), str(A / "sinama")]
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from matplotlib.patches import Circle, Rectangle
from scipy import ndimage as ndi

import harita as Q
import saglamlik as G
import tara as T

CIK = A.parent / "figures"
MUR, SOL, MAV, TUR = "#1f1f1f", "#5c5c5c", "#2370cd", "#eb6834"
EN = 180 / 25.4
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "text.color": MUR, "axes.labelcolor": MUR, "xtick.color": SOL, "ytick.color": SOL, "axes.linewidth": .6, "xtick.labelsize": 7, "ytick.labelsize": 7, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
oku = lambda ad: list(csv.DictReader(open(A / ad, encoding="utf-8-sig")))
HALE = [pe.withStroke(linewidth=1.6, foreground="#1f1f1f")]


def kaydet(f, no):
    f.savefig(CIK / f"Figure_{no}.png", dpi=450, facecolor="white")
    print("Figure", no, flush=True)


def harf(a, s, x=0, y=1.02, **k):
    a.text(x, y, s, transform=a.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left", **k)


def sade(b):
    b.set_axisbelow(True), b.tick_params(length=0)
    [b.spines[e].set_visible(False) for e in ("top", "right", "left")], b.spines["bottom"].set_color("#c9c9c9")


# ---- 1: geometri, gerçek kesitler
def s1():
    import kure
    H = kure.oku()
    f = plt.figure(figsize=(EN, 4.75))
    for n, (la, lo, bas, x1, y0, y1) in enumerate(((-44.1211, -74.9414, "Looking across a depression (site e)", 25.5, -3.3, 4.1), (-24.5664, -63.8789, "Looking up at a mountain (site g)", 25.5, -1.3, 6.1))):
        a = f.add_axes([.055, .565 - .485 * n, .94, .405])
        W, Z, D = np.empty(900), np.empty(900), np.empty(900)
        z0 = T.kot(H, la, lo)
        r0 = T.R + z0
        az = T.dunya(la, lo, r0, 0., 0., 384400.)[0]
        m = T.isin(H, la, lo, r0, az, W, Z, D, T.UZAK, 240., T.GOZ, 240.)
        d, z, w = np.r_[0, D[:m]], np.r_[0, Z[:m] - z0], np.r_[-90, W[:m]]
        x = (T.R + z0 + z) * np.sin(d / T.R) / 1000                                    # gözlemcinin yatay düzleminde (eğrilik dahil)
        y = ((T.R + z0 + z) * np.cos(d / T.R) - T.R - z0) / 1000
        k = d < 60e3
        x, y, d, w = x[k], y[k], d[k], w[k]
        s = int(w.argmax())
        U, M = w[s], w[d <= 4e3].max()
        a.fill_between(x, y, y0 - 1, color="#d9d9d9", lw=0)
        a.plot(x, y, color="#8a8a8a", lw=.9)
        g = (w > np.maximum.accumulate(np.r_[-90, w])[:-1]) & (d > 4e3) & (np.arange(len(d)) <= s)
        i0 = int(np.nonzero(g)[0][0])
        gx, gy = x[i0:s + 1].copy(), y[i0:s + 1].copy()
        gy[~g[i0:s + 1]] = np.nan
        a.plot(gx, gy, color=TUR, lw=2.4, solid_capstyle="round")
        e = lambda aci, R_: (R_ * math.cos(math.radians(aci)), R_ * math.sin(math.radians(aci)))
        ry = min(23.6, 23.6)
        al = U + 2.2 + .95                                                              # Dünya'nın merkezi, alt kenar sırttan 2,2° yukarıda
        for aci, st in ((U, "-"), (M, "-")):
            R_ = min(ry / math.cos(math.radians(aci)), abs((y1 - .15) / math.sin(math.radians(aci))) if aci > 2 else 99, abs((y0 + .1) / math.sin(math.radians(aci))) if aci < -2 else 99)
            if aci == M and n == 0:
                R_ = math.hypot(x[i0], y[i0])
            a.plot([0, e(aci, R_)[0]], [0, e(aci, R_)[1]], color=MUR, lw=.7)
        a.plot([0, x1], [0, 0], color=SOL, lw=.6, ls=(0, (4, 3)))
        a.text(x1 - .1, -.08, "eye level", ha="right", va="top", fontsize=7, color=SOL)
        R_ = 20.5 if n == 0 else min(12.9, (y1 - .55) / math.sin(math.radians(al)))
        c = e(al, R_)
        ro = R_ * math.tan(math.radians(.95))
        a.add_patch(Circle(c, ro, fc=MAV, ec="none", zorder=5))
        a.text(c[0] + ro + .2, c[1], "Earth", va="center", fontsize=7.5, color=MUR)
        b = e(U + 2.2, R_)
        q = np.radians(np.linspace(U, U + 2.2, 20))
        Rk = R_ * .86
        a.plot(Rk * np.cos(q), Rk * np.sin(q), color=MUR, lw=.7)
        a.plot([0, b[0]], [0, b[1]], color=SOL, lw=.5, ls=(0, (2, 2)))
        a.annotate("gap < 5°", (Rk * math.cos(q[10]), Rk * math.sin(q[10])), ((13.2, 3.35) if n == 0 else (7.2, 5.45)), fontsize=7.5, ha="right" if n else "center", va="center", arrowprops=dict(arrowstyle="-", lw=.5, color=SOL, shrinkA=1, shrinkB=1))
        q = np.radians(np.linspace(M, U, 60))
        Ry = 1.75 if n == 0 else 2.2
        a.plot(Ry * np.cos(q), Ry * np.sin(q), color=TUR, lw=1.3)
        o = math.radians((M + U) / 2)
        yz = f"h = {U - M:.0f}°"
        a.text(Ry * math.cos(o) + (.18 if n == 0 else .12), Ry * math.sin(o) - (.0 if n == 0 else -.02), yz, color=TUR, fontsize=8.5, fontweight="bold", va="center")
        a.axvline(4, ymax=1, color=SOL, lw=.5, ls=(0, (1, 2)), zorder=0)
        a.text(4.08, y1 - .05, "4 km", fontsize=7, color=SOL, va="top")
        a.plot(0, 0, "o", ms=3.4, color=MUR, zorder=6, clip_on=False)
        a.annotate("observer", (0, 0), (.35, 1.0), fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=.5, color=SOL, shrinkB=2))
        a.annotate("skyline", (x[s], y[s]), (x[s] + (4.3 if n == 0 else 3.2), y[s] - (.32 if n == 0 else -.25)), fontsize=7.5, va="center", arrowprops=dict(arrowstyle="-", lw=.5, color=SOL, shrinkB=2))
        a.set_xlim(-.25, x1), a.set_ylim(y0, y1), a.set_aspect("equal")
        a.set_xticks(range(0, 26, 5), [f"{v}" for v in range(0, 26, 5)]), a.set_yticks(range(math.ceil(y0), int(y1) + 1, 2))
        a.tick_params(length=2)
        [a.spines[v].set_visible(False) for v in ("top", "right")]
        a.set_ylabel("Height (km)", labelpad=2)
        if n:
            a.set_xlabel("Horizontal distance towards Earth (km)", labelpad=2)
        a.set_title(f"({'ab'[n]}) {bas}", loc="left", fontsize=8.5, pad=3)
        print(n, "U", U, "M", M, "sırt km", d[s] / 1000)
    kaydet(f, 1)


# ---- 2: Apollo 17
def s2():
    import karsilastir as C
    import sekil as SK
    import ufuk_cikar as Uf
    M = "237 m"
    R = list(csv.DictReader(open(SK.BU / "sinama_kareler.csv", encoding="utf-8-sig")))
    ar, S = json.loads((Uf.K / "arti.json").read_text()), np.load(Uf.K / "hesap.npz")
    f = plt.figure(figsize=(EN, 5.35))
    P, _ = S[f"{M}|7"]
    az = np.arange(len(P)) * 360 / len(P)
    alt, ust = -7, 24
    for i, (b, s) in enumerate(((0, 180), (180, 360))):
        I, _ = SK.panorama("7", R, ar, b, s, alt, ust, 18)
        x = f.add_axes([.045, .757 - .245 * i, .943, .213])
        x.imshow(I, extent=[b, s, alt, ust], aspect="auto", interpolation="lanczos")
        k = (az >= b) & (az <= s)
        x.plot(az[k], P[k], color=TUR, lw=.8)
        x.set_xlim(b, s), x.set_ylim(alt, ust)
        x.set_xticks(range(b, s + 1, 30), [{0: "N", 90: "E", 180: "S", 270: "W", 360: "N"}.get(v, f"{v}°") for v in range(b, s + 1, 30)])
        x.set_yticks([0, 10, 20], ["0°", "10°", "20°"]), x.tick_params(length=2, pad=1.5)
        [q.set_visible(False) for q in x.spines.values()]
        if i == 0:
            x.set_title("(a) Station 7: photographs and computed skyline (orange, 237 m model)", loc="left", fontsize=8.5, pad=3)
    a = next(a for a in R if a["kare"] == "AS17-137-20958")
    im, (fo, cx, cy) = SK.ic(a["kare"], ar)
    C_, _ = S[f"{M}|A"]
    x = f.add_axes([.01, .06, .36, .345])
    x.imshow(np.clip(im * 1.1, 0, 255).astype(np.uint8), interpolation="lanczos")
    q = np.arange(200, 280, .05)
    X, Y = SK.ters(q, C.al(C_, q), fo, cx, cy, *(float(a[f"{p}_{M}"]) for p in ("yon", "egim", "yatik")))
    k = (X > 0) & (X < im.shape[1]) & (Y > 0) & (Y < im.shape[0])
    x.plot(X[k], Y[k], color=TUR, lw=.9)
    x.set_xlim(0, im.shape[1]), x.set_ylim(2330, 930), x.axis("off")
    x.set_title("(b) Station 2, AS17-137-20958", loc="left", fontsize=8.5, pad=3)
    x.text(.02, .045, f"Earth to ridge: photograph {float(a[f'dunya_sirt_foto_{M}']):.1f}°, model {float(a[f'dunya_sirt_hesap_{M}']):.1f}°", transform=x.transAxes, fontsize=7, color="white", bbox=dict(fc="black", ec="none", alpha=.6, pad=2))
    x = f.add_axes([.45, .085, .545, .33])
    rng = np.random.default_rng(3)
    for j, (m, c, ad) in enumerate((("237 m", TUR, "237 m (maps)"), ("59 m", MAV, "59 m"), ("5 m", "#8a8a8a", "5 m"))):
        for d in range(1, 10):
            v = np.array([float(a[f"kok_{m}"]) for a in R if a["durak"] == str(d)])
            x.plot(d + (j - 1) * .24 + rng.uniform(-.06, .06, len(v)), v, "o", ms=2.6, mfc=c, mec="white", mew=.25, alpha=.85, label=ad if d == 1 else None)
            x.plot([d + (j - 1) * .24 - .1, d + (j - 1) * .24 + .1], [np.median(v)] * 2, color=MUR, lw=1.1, zorder=5)
    x.set_xlim(.4, 9.65), x.set_ylim(0, .8), x.set_xticks(range(1, 10)), x.set_xlabel("Apollo 17 station", labelpad=2)
    x.set_yticks([0, .2, .4, .6, .8], ["0°", "0.2°", "0.4°", "0.6°", "0.8°"]), x.grid(axis="y", color="#ececec", lw=.6), sade(x)
    x.legend(frameon=False, loc="upper left", ncol=3, fontsize=7, handletextpad=.1, borderaxespad=0, columnspacing=1.2, title=None)
    x.set_title("(c) RMS skyline difference per photograph, by terrain model", loc="left", fontsize=8.5, pad=3)
    kaydet(f, 2)


# ---- haritalar
class Harita:
    def __init__(self, n=1100):
        self.la, self.lo, self.c = Q.izgara(n)
        H = T.kabartma()
        zi = H[np.clip(((90 - self.la) * 8).astype(int), 0, H.shape[0] - 1), ((self.lo % 360) * 8).astype(int) % H.shape[1]]
        self.kab = LightSource(315, 40).hillshade(ndi.gaussian_filter(zi, .8), vert_exag=1, dx=204 / n * 30320, dy=204 / n * 30320)
        self.hc = G.hucre(self.la, self.lo)[0]
        self.m = (self.c >= 60) & (self.c <= 100)

    def resim(self, no, deger, ust):
        D = np.full(int(self.hc.max()) + 1, np.nan)
        D[np.asarray(no, int)] = deger
        v = np.where(self.m, D[self.hc], np.nan)
        im = np.repeat(np.clip(.35 + .65 * self.kab, 0, 1)[..., None], 3, 2) * .92
        k = np.isfinite(v)
        im[k] = Q.MAVI(np.clip(v[k] / ust, 0, 1))[:, :3] * (.62 + .45 * self.kab[k])[:, None]
        im[self.c > 101] = 1
        return np.clip(im, 0, 1)


def daire(a, yazi=True):
    t = np.linspace(0, 2 * np.pi, 400)
    for r_ in (60, 90):
        a.plot(r_ * np.cos(t), r_ * np.sin(t), color="white", lw=.45, alpha=.75)
        if yazi:
            a.text(0, r_ - 2.5, f"{r_}°", color="white", ha="center", va="top", fontsize=6.5)
    if yazi:
        for s, x, y in (("N", 0, 106), ("S", 0, -106), ("E", 106, 0), ("W", -106, 0)):
            a.text(x, y, s, ha="center", va="center", fontsize=7.5, color=SOL)
    a.set_xlim(-111, 111) if yazi else a.set_xlim(-103, 103)
    a.set_ylim(-111, 111) if yazi else a.set_ylim(-103, 103)
    a.axis("off")


def olcekc(f, yer, ust, yazi, ek=None):
    x = f.add_axes(yer)
    cb = f.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, ust), Q.MAVI), cax=x, orientation="horizontal")
    cb.set_ticks(yazi[0], labels=yazi[1]), cb.outline.set_visible(False), x.tick_params(length=0, labelsize=6.8, colors=SOL, pad=1.5)


def isaret(a, h, la, lo, bos=False):
    x, y = Q.xy(la, lo)
    k = math.hypot(x, y)
    a.plot(x, y, "o", ms=4.2, mfc="white" if bos else TUR, mec=TUR if bos else "white", mew=1.1 if bos else .6)
    a.annotate(h, (x, y), (x * (1 - 9.5 / k), y * (1 - 9.5 / k)), ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", bbox=dict(boxstyle="circle,pad=.16", fc="#1f1f1f", ec="none", alpha=.8))


E_ = [-102, 102, -102, 102]


def s3():
    h, R, Z, Y = Harita(), oku("olcut/olcut_hucreler.csv"), oku("makale/goz_hucreler.csv"), oku("isik/isik_yerler.csv")
    al = lambda k: np.array([float(r[k]) for r in R])
    f = plt.figure(figsize=(EN, 4.3))
    a = f.add_axes([.0, .06, .555, .9])
    a.imshow(h.resim(al("hucre"), al("puan"), 11), extent=E_, interpolation="lanczos")
    daire(a)
    for s in Y:
        isaret(a, s["harf"], float(s["enlem"]), float(s["boylam"]))
    a.set_title("(a) Terrain-view score, S", loc="left", fontsize=8.5, pad=1)
    olcekc(f, [.17, .05, .21, .014], 11, ([0, 5, 11], ["0°", "5°", "≥11°"]))
    for j, (no, v, bas, ust, yz) in enumerate(((al("hucre"), al("yakinlik"), "(b) Time with Earth within 5°\n     of the skyline", .4, ([0, .4], ["0%", "≥40%"])), (al("hucre"), al("heybet"), "(c) Mean extent of distant\n     terrain in that time", 25, ([0, 25], ["0°", "≥25°"])),
                                               (al("hucre"), al("gorunme"), "(d) Time with the whole\n     Earth disc visible", 1, ([0, 1], ["0%", "100%"])), ([float(r["hucre"]) for r in Z], [float(r["goz_ustu"]) for r in Z], "(e) Score from terrain above\n     eye level only", 5, ([0, 5], ["0°", "≥5°"])))):
        x0, y0 = .565 + .22 * (j % 2), .56 - .49 * (j // 2)
        b = f.add_axes([x0, y0, .212, .352])
        b.imshow(h.resim(no, v, ust), extent=E_, interpolation="lanczos")
        daire(b, False)
        b.set_title(bas, fontsize=7.5, loc="left", pad=2, linespacing=1.1)
        if j == 3:
            x, y = Q.xy(-24.5664, -63.8789)
            b.plot(x, y, "o", ms=3.2, mfc=TUR, mec="white", mew=.5)
            b.annotate("g", (x, y), (x * .72, y * .72), ha="center", va="center", fontsize=6.5, fontweight="bold", color="white", bbox=dict(boxstyle="circle,pad=.14", fc="#1f1f1f", ec="none", alpha=.8))
        olcekc(f, [x0 + .051, y0 - .012, .11, .011], ust, yz)
    kaydet(f, 3)


# ---- 4: görünüşler
def s4():
    f = plt.figure(figsize=(EN, 2.72))
    BAS = {"e": "(a) Site e, 44.1° S, 74.9° W", "g": "(b) Site g, 24.6° S, 63.9° W", "d": "(c) Site d, 77.2° S, 7.6° E"}
    for n, ad in enumerate("egd"):
        d = np.load(T.VERI / "makale" / f"sahne_{ad}.npz")
        o, G_, m, K = json.loads(str(d["o"])), d["G"], d["m"], d["K"]
        ol = o["olcek"]
        im = np.clip(G_ / max(float(np.percentile(G_, 99.7)), .2), 0, 1) ** 2.4 * .95
        I = np.repeat((im * 255)[..., None], 3, 2)
        x = I.shape[1] / 2 + o["sapma"] * ol
        mer = lambda w: math.log(math.tan(math.pi / 4 + math.radians(w) / 2)) * T.der
        y = (o["merc_ust"] - mer(o["dunya_yuk"])) * ol
        k = K.shape[0]
        r0, c0 = int(round(y - k / 2)), int(round(x - k / 2))
        al = K[..., 3:4] * (1 - m[r0:r0 + k, c0:c0 + k, None])
        I[r0:r0 + k, c0:c0 + k] = I[r0:r0 + k, c0:c0 + k] * (1 - al) + K[..., :3] * al
        a = f.add_axes([.036 + .336 * n, .02, .29, .9])
        a.imshow(np.clip(I, 0, 255).astype(np.uint8), interpolation="lanczos")
        if ad == "d":                                                                  # karanlık arazinin sınırı
            s = np.argmax(m > .5, 0)
            a.plot(np.arange(len(s)), s, color="#8a8a8a", lw=.6)
        e0 = o["merc_ust"] * ol
        a.plot([0, I.shape[1]], [e0, e0], color="white", lw=.55, ls=(0, (4, 3)), alpha=.8)
        yt = [v for v in (-30, -20, -10, 0, 10, 20) if 0 <= (o["merc_ust"] - mer(v)) * ol <= I.shape[0]]
        a.set_yticks([(o["merc_ust"] - mer(v)) * ol for v in yt], [f"{v}°".replace("-", "−") for v in yt]), a.set_xticks([])
        a.tick_params(length=2, pad=1.5), a.set_xlim(0, I.shape[1]), a.set_ylim(I.shape[0], 0)
        [q.set_visible(False) for q in a.spines.values()]
        a.set_title(BAS[ad], loc="left", fontsize=8.5, pad=3)
        t = o["tarih"].split()[0].split("/")
        ay = "January February March April May June July August September October November December".split()[int(t[1]) - 1]
        g = o["gunes_yuk"]
        a.text(.03, .025, f"{int(t[2])} {ay} {t[0]}\nSun {abs(g):.0f}° {'above' if g > 0 else 'below'} the horizon\nEarth {100 * o['evre']:.0f}% illuminated", transform=a.transAxes, fontsize=7, color="white", va="bottom", linespacing=1.25, path_effects=[pe.withStroke(linewidth=1.4, foreground="#1f1f1f", alpha=.6)])
        print(ad, o)
    kaydet(f, 4)


# ---- 5: ışık
def s5():
    h, R, Y = Harita(), oku("isik/isik_hucreler.csv"), oku("isik/isik_yerler.csv")
    f = plt.figure(figsize=(EN, 4.3))
    a = f.add_axes([.0, .06, .555, .9])
    a.imshow(h.resim([float(r["hucre"]) for r in R], [float(r["isikli"]) for r in R], 2), extent=E_, interpolation="lanczos")
    daire(a)
    for s in Y:
        isaret(a, s["harf"], float(s["enlem"]), float(s["boylam"]), float(s["isikli"]) < .5)
    a.set_title("(a) Sunlit score, S$_{\\rm sun}$", loc="left", fontsize=8.5, pad=1)
    olcekc(f, [.17, .05, .21, .014], 2, ([0, 1, 2], ["0°", "1°", "≥2°"]))
    m = [r for r in R if float(r["hucre_isiksiz"]) > .5]
    E, O = np.abs([float(r["enlem"]) for r in m]), np.array([float(r["isikli"]) / float(r["hucre_isiksiz"]) for r in m]) * 100
    b = f.add_axes([.625, .585, .355, .345])
    b.scatter(E, O, s=3.5, color=MAV, alpha=.35, lw=0)
    s = np.arange(0, 90, 10)
    y = [np.median(O[(E >= i) & (E < i + 10)]) for i in s]
    b.plot(np.repeat(np.r_[s, 90], 2)[1:-1], np.repeat(y, 2), color=MUR, lw=1.3)
    b.set_xlim(0, 90), b.set_ylim(0, 35), b.set_xticks(range(0, 91, 15), [f"{i}°" for i in range(0, 91, 15)]), b.set_yticks([0, 10, 20, 30], ["0%", "10%", "20%", "30%"])
    b.set_title("(b) Share of the score left, S$_{\\rm sun}$ / S", fontsize=8.5, loc="left", pad=4), b.set_xlabel("Latitude (north and south)", labelpad=2)
    b.grid(axis="y", color="#e6e6e6", lw=.6), sade(b)
    S = np.load(T.VERI / "isik" / "saat.npz")
    for i, q in enumerate("bce"):
        b2 = f.add_axes([.625, .335 - .128 * i, .355, .095])
        b2.bar(np.arange(24) + .5, S[q] * 100, .86, color=MAV)
        b2.set_xlim(0, 24), b2.set_ylim(0, 52), b2.set_yticks([0, 50], ["0%", "50%"])
        b2.set_xticks([0, 6, 12, 18, 24], ["midnight", "sunrise", "noon", "sunset", "midnight"] if i == 2 else [""] * 5)
        if i == 2:
            b2.get_xticklabels()[-1].set_ha("right"), b2.get_xticklabels()[0].set_ha("left")
        r = [s for s in Y if s["harf"] == q][0]
        b2.text(.995 if float(r['boylam']) > 0 else .005, .93, f"{q}, {'eastern' if float(r['boylam']) > 0 else 'western'} limb", transform=b2.transAxes, va="top", ha="right" if float(r['boylam']) > 0 else "left", fontsize=7.5, fontweight="bold")
        if i == 0:
            b2.set_title("(c) Favourable instants by local time of day", fontsize=8.5, loc="left", pad=4)
        b2.grid(axis="y", color="#e6e6e6", lw=.6), sade(b2)
    kaydet(f, 5)


# ---- 6: güney kutbu ve aday bölgeler
def s6():
    oy = lambda ad: oku("yer/" + ad)
    B = json.loads((A / "yer" / "bolgeler.json").read_text(encoding="utf-8"))["bolge"]
    Z = {r["bolge"]: r for r in oy("bolge_gezi.csv")}
    q = np.load(T.VERI / "yer" / "kutup_kabartma.npz")                                  # kutup.pencere(222, 225), dörtte bir seyreltilmiş
    F, K = q["F"].astype(np.float32) * .5, q["K"]
    kab = LightSource(315, 35).hillshade(F, vert_exag=1.2, dx=240, dy=240)
    x0, x1, y1, y0 = (K[2] - K[4]) * .06, (K[2] - K[4]) * .06 + F.shape[1] * .24, (K[4] - K[1]) * .06, (K[4] - K[1]) * .06 - F.shape[0] * .24
    f = plt.figure(figsize=(EN, 4.35))
    a = f.add_axes([.0, .075, .53, .53 * EN / 4.35])
    a.imshow(.42 + .5 * kab, extent=[x0, x1, y0, y1], cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
    d, e = np.load(T.VERI / "yer" / "kutup.npz"), np.load(T.VERI / "yer" / "kutup_ek.npz")
    x, y, p = (np.r_[d[k], e[k]] if k != "C" else np.r_[d["C"][:, 2], e["C"][:, 2]] for k in ("x", "y", "C"))
    s = np.argsort(p)
    s = s[p[s] > .3]
    a.scatter(x[s], y[s], c=p[s], s=.42, marker="s", lw=0, cmap=Q.MAVI, vmin=0, vmax=3)
    for ad, b in B.items():
        P = np.array(b["kose_km"])
        l, r, u, t = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
        a.add_patch(Rectangle((l, u), r - l, t - u, fill=False, ec=TUR, lw=1.0))
        ust = ad not in ("Mons Mouton", "Nobile Rim 1", "Nobile Rim 2")
        tx, ha = {"Mons Mouton": (r - 8, "right"), "Nobile Rim 1": (l + 2, "left"), "Nobile Rim 2": (r, "right"), "Peak near Cabeus B": (l - 6, "left")}.get(ad, ((l + r) / 2, "center"))
        a.text(tx, t + 3 if ust else u - 3, ad.replace("Peak near ", "Peak near\n"), ha=ha, va="bottom" if ust else "top", fontsize=6.6, color="white", fontweight="bold", linespacing=1.0, path_effects=HALE)
    a.plot(0, 0, "+", color="white", ms=6, mew=1.1)
    a.text(4, -4, "South pole", color="white", fontsize=6.6, va="top", path_effects=HALE)
    t = np.linspace(0, 2 * np.pi, 400)
    rr = 2 * T.R / 1000 * np.tan(np.radians(3))
    a.plot(rr * np.cos(t), rr * np.sin(t), color="white", lw=.6, ls=(0, (5, 4)), alpha=.8)
    a.text(148, -118, "84° S", color="white", fontsize=6.6, ha="left", va="top", path_effects=HALE)
    a.set_xlim(-205, 175), a.set_ylim(-190, 190), a.axis("off")
    a.annotate("", (-190, 183), (-190, 150), arrowprops=dict(arrowstyle="-|>", color="white", lw=1.1, mutation_scale=8))
    a.text(-182, 166, "to Earth", color="white", fontsize=6.8, va="center", path_effects=HALE)
    a.plot([-190, -140], [-180, -180], color="white", lw=1.5), a.text(-165, -176, "50 km", color="white", ha="center", va="bottom", fontsize=6.8, path_effects=HALE)
    f.text(.0, .988, "(a) Score S at landable points", fontsize=8.5, va="top")
    olcekc(f, [.16, .052, .21, .0135], 3, ([0, 1, 2, 3], ["0°", "1°", "2°", "≥3°"]))
    H = oy("kare20.csv")
    AD = sorted(B, key=lambda k: float(Z[k]["isiksiz_gezi"]))
    for j, (gez, yrd, bas, ust) in enumerate((("isiksiz_gezi", 2, "(b) Score S", 7), ("isikli_gezi", 3, "(c) Score S$_{\\rm sun}$", 1.15))):
        b = f.add_axes([.695 + .152 * j, .225, .138, .70])
        for i, k in enumerate(AD):
            P = np.array(B[k]["kose_km"])
            m = (x >= P[:, 0].min()) & (x <= P[:, 0].max()) & (y >= P[:, 1].min()) & (y <= P[:, 1].max())
            v = np.percentile(np.r_[d["C"][:, yrd], e["C"][:, yrd]][m], 95)
            g = float(Z[k][gez])
            b.plot([v, g], [i + 1.6] * 2, color="#c9d6e6", lw=1.8, zorder=1, solid_capstyle="round")
            b.plot(v, i + 1.6, "o", ms=4.6, mfc="white", mec=MAV, mew=1.1, label="at landable points (95th percentile)" if i == 0 else None)
            b.plot(g, i + 1.6, "o", ms=5.2, color=MAV, mec="white", mew=.5, label="best point within a 2 km walk" if i == 0 else None)
        v = np.array([float(h[gez]) for h in H])
        o50, o90 = np.percentile(v, [50, 90])
        b.plot([o50, o90], [0, 0], color=TUR, lw=4, solid_capstyle="round", alpha=.85, label="the same in 400 random limb squares\n(median to 90th percentile)")
        b.set_ylim(-.7, len(AD) + 1.1), b.set_xlim(-.05 * ust, ust)
        b.set_yticks([0] + [i + 1.6 for i in range(len(AD))], ["Limb belt below\n60° latitude"] + AD if j == 0 else [""] * (len(AD) + 1))
        b.set_xticks([0, 2, 4, 6] if j == 0 else [0, .5, 1], ["0°", "2°", "4°", "6°"] if j == 0 else ["0°", "0.5°", "1°"])
        b.set_title(bas, fontsize=8.5, loc="left", pad=4, x=-.02)
        b.grid(axis="x", color="#e6e6e6", lw=.6), b.set_axisbelow(True), b.tick_params(length=0)
        [w.set_visible(False) for w in b.spines.values()]
        [w.set_color(MUR) for w in b.get_yticklabels()]
        if j == 0:
            f.legend(*b.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.60, .0), frameon=False, fontsize=7, labelcolor=MUR, handlelength=1.3, labelspacing=.4)
    kaydet(f, 6)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    CIK.mkdir(parents=True, exist_ok=True)
    for n in sys.argv[1:] or "123456":
        globals()[f"s{n}"]()
