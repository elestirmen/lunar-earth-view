"""Bütün hücreler için ışıklı puan. Her hücrede adaylar ışıksız puana göre büyükten küçüğe hesaplanır; kalanların ışıklı puanı eldeki en iyiyi geçemeyecekse durulur.
Sınır: ışıklı puan, ışıksız puanın en çok SINIR katı olabilir (Dünya zamanın yarısında yarıdan dolu; oran hesaplananlarda denetlenir).
  python kod/isik/tarama.py [saniye]   -> veri/isik/tarama.npz (yarıda kalırsa aynı komut sürdürür)"""
import sys
import time

import numpy as np

import gok
import isik as I
import saglamlik as G
import tablo as B
import tara as T

SINIR = .60


def main(sure):
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    y = T.VERI / "isik" / "aday.npz"
    if not y.exists():
        d = np.load(T.VERI / "olcut_tablo.npz")
        p = G.puan(d["S"])
        h = G.hucre(d["la"], d["lo"])[0]
        s = np.lexsort((-p, h))
        np.savez(y, la=d["la"][s], lo=d["lo"][s], z=d["z"][s], p=p[s].astype(np.float32), h=h[s], no=s)
        print("aday dosyası", round(time.time() - t0), "sn", flush=True)
    d = {k: v for k, v in np.load(y).items()}
    la, lo, z, p, h = (d[k] for k in ("la", "lo", "z", "p", "h"))
    f = T.VERI / "isik" / "tarama.npz"
    C = np.load(f)["C"] if f.exists() else np.full((len(la), 5), np.nan, np.float32)
    bas = np.nonzero(np.r_[True, h[1:] != h[:-1]])[0]
    son = np.r_[bas[1:], len(h)]
    H = np.load(T.VERI / "kure128.npy").astype(np.float32) * .5
    L = gok.seri(2)
    print(len(bas), "hücre, hazır", round(time.time() - t0), "sn", flush=True)
    parca = 10
    while time.time() - t0 < sure:
        sec = []
        for a, b in zip(bas, son):
            v = C[a:b, 1]
            k = int(np.isfinite(v).sum())                                   # adaylar sırayla hesaplandığı için ilk k tanesi hazır
            en = np.nanmax(v) if k else 0.0
            if k < b - a and p[a + k] * SINIR > max(en, .02):
                e = min(b, a + k + parca)
                e = a + k + int((p[a + k:e] * SINIR > max(en, .02)).sum())
                sec.append(np.arange(a + k, e))
        if not sec:
            print("bitti")
            break
        q = np.concatenate(sec)
        t = time.time()
        for i in range(0, len(q), 20000):
            r = q[i:i + 20000]
            C[r] = I.hepsi(*I.BOS, H, la[r].astype(float), lo[r].astype(float), z[r].astype(float), L, 240.0, .03, False)[0]
        print(len(sec), "hücre", len(q), "aday", round(time.time() - t), "sn | toplam", int(np.isfinite(C[:, 1]).sum()), flush=True)
        parca = min(parca * 2, 1000)
        np.savez(f, C=C)
    m = np.isfinite(C[:, 1]) & (C[:, 0] > .5)
    print("ışıklı / ışıksız: en büyük", round(float((C[m, 1] / C[m, 0]).max()), 3), "| yarı evre payı en büyük", round(float((C[m, 4] / C[m, 3]).max()), 3), "| eski ve yeni ışıksız puan oranı %99,9", round(float(np.percentile(C[m, 0] / p[m], 99.9)), 3))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1e9)
