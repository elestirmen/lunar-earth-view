"""Sıralamanın sağlamlığı (son ölçüt). Tanım: RULES.md
  python kod/olcut/saglamlik.py   -> olcut_yerler.csv, olcut_hucreler.csv, olcut_sonuc.json
Puan (derece): Dünya'nın tam göründüğü ve alt kenarının ufuktan en çok X derece yukarıda olduğu zamanlarda altındaki uzak arazinin heybeti, öbür zamanlarda sıfır; 18,6 yılın ortalaması."""
import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

import adlar
import tara as T
from tablo import AD

BU = Path(__file__).resolve().parent
X0, D0, AYNI_KM = 5, 4, 50.0


def hucre(la, lo, km=100.0):
    """Eşit alanlı hücre numarası ve hücre merkezleri."""
    n = round(math.pi * T.R / 1000 / km)
    d = 180 / n
    i = np.minimum((np.asarray(la, float) + 90) // d, n - 1).astype(int)
    k = np.maximum(1, np.round(2 * math.pi * T.R / 1000 * np.cos(np.radians(-90 + (np.arange(n) + .5) * d)) / km)).astype(int)
    b = np.concatenate([[0], np.cumsum(k)])
    j = np.minimum(((np.asarray(lo, float) % 360) / 360 * k[i]).astype(int), k[i] - 1)
    mla = np.repeat(-90 + (np.arange(n) + .5) * d, k)
    mlo = np.concatenate([(np.arange(q) + .5) * 360 / q for q in k])
    return b[i] + j, mla, (mlo + 180) % 360 - 180


def yakinlik(S, x=X0):
    return S[:, :x].sum(1)


def puan(S, x=X0, d=D0):
    i = 12 + 12 * (d - 2)
    return S[:, i:i + x].sum(1)


def genel(y, q, a):
    """yakınlık^a x ortalama heybet^(1 - a); a = 0,5 puanla aynı sıralamayı verir."""
    y = np.maximum(y, 1e-9)
    return y ** a * np.maximum(q / y, 1e-9) ** (1 - a)


def birim(la, lo):
    la, lo = np.radians(la), np.radians(lo)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


class Secici:
    def __init__(self, la, lo, S):
        p = [genel(yakinlik(S), puan(S), a) for a in (.2, .5, .8)]
        k = np.any([v >= np.quantile(v, .86) for v in p], 0)                      # ilk 50'ye giremeyecek adaylar yalnız hız için ayrılır
        self.no = np.nonzero(k)[0]
        h = hucre(la, lo)[0][self.no]
        s = np.argsort(h, kind="stable")
        self.no, h = self.no[s], h[s]
        self.bas = np.nonzero(np.r_[True, h[1:] != h[:-1]])[0]
        self.g = np.repeat(np.arange(len(self.bas)), np.diff(np.r_[self.bas, len(h)]))
        self.Y = {x: yakinlik(S, x)[self.no] for x in range(3, 9)}
        self.Q = {(x, d): puan(S, x, d)[self.no] for x in range(3, 9) for d in range(2, 7)}
        self.P = birim(la[self.no], lo[self.no])

    def ilk(self, a, x, d, n=50):
        """İlk n yerin aday satırları; aynı dağ (50 km) bir kez."""
        v = genel(self.Y[x], self.Q[x, d], a)
        m = np.maximum.reduceat(v, self.bas)
        c = np.argsort(-m)[:4 * n]
        e = np.array([self.bas[i] + int(np.argmax(v[self.bas[i]:(self.bas[i + 1] if i + 1 < len(self.bas) else len(v))])) for i in c])
        sec, esik = [], math.cos(AYNI_KM * 1000 / T.R)
        for i in e:
            if not sec or (self.P[sec] @ self.P[i]).max() < esik:
                sec.append(i)
                if len(sec) == n:
                    break
        return np.array(sec)


def main():
    t0 = time.time()
    d = np.load(T.VERI / "olcut_tablo.npz")
    la, lo, S = d["la"].astype(float), (d["lo"].astype(float) + 180) % 360 - 180, d["S"]
    G = Secici(la, lo, S)
    esik = math.cos(AYNI_KM * 1000 / T.R)
    temel = G.ilk(.5, X0, D0, 100)
    print("seçici", len(G.no), "aday", len(G.bas), "hücre", round(time.time() - t0), "sn", flush=True)
    rng, son = np.random.default_rng(1), {}

    def dene(n, serbest):
        s10, s50, ortak, ilkler, disari = np.zeros(len(temel)), np.zeros(len(temel)), [], [], 0
        for _ in range(n):
            e = G.ilk(rng.uniform(.2, .8) if serbest else .5, int(rng.integers(3, 9)), int(rng.integers(2, 7)))
            b = (G.P[temel] @ G.P[e].T) > esik
            s10 += b[:, :10].any(1)
            s50 += b.any(1)
            ortak.append(int(b[:10, :10].any(1).sum()))
            ilkler.append(e[:10])
            disari += int((~b[:, :10].any(0)).sum())
        i, j = rng.integers(0, n, (2, 3000))
        iki = [((G.P[ilkler[a]] @ G.P[ilkler[c]].T) > esik).any(1).sum() for a, c in zip(i, j) if a != c]
        return s10 / n, s50 / n, dict(temel_ilk10_ile_ortak=float(np.mean(ortak)), en_az=int(min(ortak)), ikili_ortak=float(np.mean(iki)), ilk100_disindan=disari)

    a10, a50, son["agirlik_sabit"] = dene(1000, False)
    print("a sabit", son["agirlik_sabit"], round(time.time() - t0), "sn", flush=True)
    b10, b50, son["agirlik_serbest"] = dene(2000, True)
    son["agirlik_serbest"].update(kabul50=int((b10 > .5).sum()), kabul25=int((b10 > .25).sum()), kabul10=int((b10 > .1).sum()), ilk50_kabul50=int((b50 > .5).sum()), ilk50_kabul90=int((b50 > .9).sum()))
    print("a serbest", son["agirlik_serbest"], round(time.time() - t0), "sn", flush=True)
    son["kosul1"], son["kosul2"] = son["agirlik_sabit"]["temel_ilk10_ile_ortak"] >= 7, son["agirlik_serbest"]["kabul50"] >= 5
    y, q, ix = yakinlik(S), puan(S), {k: i for i, k in enumerate(AD)}
    satir = lambda e: dict(enlem=round(la[e], 4), boylam=round(lo[e], 4), puan=round(float(q[e]), 2), yakinlik=round(float(y[e]), 3), heybet=round(float(q[e] / max(y[e], 1e-9)), 1), boy=round(float(S[e, ix["boy_4"]])), bicim=round(float(S[e, ix["bicim_10"]]), 2),
                           gorunme=round(float(S[e, ix["gorunme"]]), 3), dunya_yuk=round(float(S[e, ix["dunya_yuk"]]), 1), ufuk_km=round(float(S[e, ix["ufuk_km"]]), 1), azimut=round(float(S[e, ix["azimut"]]), 1), aday=int(e))
    R = []
    for i, k in enumerate(temel):
        e = G.no[k]
        R.append(dict(sira=i + 1, **satir(e), kabul_ilk10=round(float(b10[i]), 3), kabul_ilk50=round(float(b50[i]), 3), yakin_ad="; ".join(f"{a[1]} {a[0]} km" for a in adlar.yakinlar(la[e], lo[e], 160)[:2])))
    yaz(BU / "olcut_yerler.csv", R)
    hc, mla, mlo = hucre(la, lo)
    s = np.lexsort((-q, hc))
    ilk = s[np.r_[True, hc[s][1:] != hc[s][:-1]]]
    yaz(BU / "olcut_hucreler.csv", [dict(hucre=int(hc[e]), h_enlem=round(float(mla[hc[e]]), 2), h_boylam=round(float(mlo[hc[e]]), 2), **satir(e)) for e in ilk])
    for a in R[:24]:
        print(a["sira"], a["enlem"], a["boylam"], "| puan", a["puan"], "kabul", a["kabul_ilk10"], a["kabul_ilk50"], "| yakınlık", a["yakinlik"], "heybet", a["heybet"], "boy", a["boy"], "biçim", a["bicim"], "| görünme", a["gorunme"], "yük", a["dunya_yuk"], "ufuk", a["ufuk_km"], "|", a["yakin_ad"])
    son["aday"], son["hucre"] = len(la), len(ilk)
    (BU / "olcut_sonuc.json").write_text(json.dumps(son, ensure_ascii=False, indent=1), encoding="utf-8")
    print(son["kosul1"], son["kosul2"], round(time.time() - t0), "sn")


def yaz(yol, R):
    with open(yol, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, R[0])
        w.writeheader()
        w.writerows(R)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
