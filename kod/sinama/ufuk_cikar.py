"""Apollo 17 karelerinden ufuk çizgisi. Kural: RULES.md
  python kod/sinama/ufuk_cikar.py      -> veri/apollo/ufuk.npz ve inceleme sayfaları (sayfa_*.png)
Her sütunda yukarıdan aşağı, siyah gökten en az 120 piksel süren aydınlık araziye geçilen ilk yer (yarı değerde, kesirli piksel)."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

import tara as T

K = T.VERI / "apollo"
PAY = 70                                              # film kenarı


def kareler():
    r = []
    for s in (K / "kareler.txt").read_text().split("\n"):
        if s.strip():
            d, m, a, b = s.split()
            r += [(d, f"AS17-{m}-{n}") for n in range(int(a), int(b) + 1)]
    return r


def oku(ad):
    return np.asarray(Image.open(K / "kare" / f"{ad}.jpg").convert("L"), np.float32)


def cikar(ad):
    g = ndi.gaussian_filter(oku(ad), 1.2)
    H, W = g.shape
    ic = g[PAY:H - PAY, PAY:W - PAY]
    gok, yer = np.percentile(ic, 3), np.percentile(ic, 70)
    esik = gok + max(.30 * (yer - gok), 14)
    b = (g > esik).astype(np.float32)
    n = 120
    c = np.cumsum(b, 0)
    y = np.full(W, np.nan, np.float32)
    dolu = np.zeros_like(b, bool)
    dolu[:-n] = (c[n:] - c[:-n]) >= .85 * n
    dolu &= b > 0
    dolu[:PAY] = False
    for x in range(PAY, W - PAY):
        k = np.nonzero(dolu[:H - PAY - n, x])[0]
        if len(k) and k[0] > PAY + 8:
            i = k[0]
            u, v = g[i - 1, x], g[i, x]
            y[x] = i - (v - esik) / (v - u) if v > u else i
    return y, (H, W)


def main():
    L = kareler()
    with ThreadPoolExecutor(8) as h:
        R = list(h.map(lambda a: cikar(a[1]), L))
    np.savez(K / "ufuk.npz", ad=np.array([a for _, a in L]), durak=np.array([d for d, _ in L]), y=np.array([np.pad(r[0], (0, 2400 - len(r[0])), constant_values=np.nan) for r in R]), boy=np.array([r[1] for r in R]))
    f = ImageFont.truetype("arialbd.ttf", 15)
    for d in dict.fromkeys(d for d, _ in L):
        J = [i for i, a in enumerate(L) if a[0] == d]
        n = 5
        S = Image.new("RGB", (n * 376, -(-len(J) // n) * 300), (60, 0, 60))
        for q, i in enumerate(J):
            im = Image.open(K / "kare" / f"{L[i][1]}.jpg").convert("RGB")
            o = im.size[0] / 372
            im = im.resize((372, round(im.size[1] / o)))
            c = ImageDraw.Draw(im)
            y = R[i][0]
            for x in range(372):
                v = np.nanmedian(y[int(x * o):int((x + 1) * o)]) if np.isfinite(y[int(x * o):int((x + 1) * o)]).any() else np.nan
                if np.isfinite(v):
                    c.point([(x, v / o), (x, v / o - 1)], fill=(255, 40, 40))
            t = int(max(0, min((np.nanmedian(y) if np.isfinite(y).any() else 600) / o - 130, im.size[1] - 296)))
            im = im.crop((0, t, 372, t + 296))
            c = ImageDraw.Draw(im)
            for x in range(0, 24, 2):
                c.line([(x * 100 / o, 288), (x * 100 / o, 296)], fill=(90, 200, 255))
            c.text((4, 4), L[i][1][-5:], font=f, fill=(255, 210, 60))
            S.paste(im, ((q % n) * 376, (q // n) * 300))
        S.save(K / f"sayfa_{d}.png")
        print(d, len(J), "kare", S.size)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
