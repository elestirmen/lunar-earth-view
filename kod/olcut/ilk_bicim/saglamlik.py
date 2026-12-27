"""Sıralamanın sağlamlığı: rastgele ağırlık ve tanım ayrıntılarıyla hücrelerin ilk 10'a / ilk 50'ye girme oranı. Tanım: RULES.md
  python kod/olcut/saglamlik.py   -> olcut_hucreler.csv, olcut_sonuc.json"""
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

BU = Path(__file__).resolve().parent
OLCU = ("yakinlik", "heybet", "boy", "bicim")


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


def secenekler(S):
    """Her ölçünün tanım ayrıntısına göre biçimleri: {ölçü: [(ad, dizi)]}."""
    c = np.cumsum(S[:, :12], 1)
    return dict(yakinlik=[(f"X={x}", c[:, x - 1]) for x in range(3, 9)], heybet=[(f"d0={d}", S[:, 10 + d]) for d in range(2, 7)],
                boy=[(f"d0={d}", S[:, 15 + d]) for d in range(2, 7)], bicim=[(f"w={w}", S[:, 14 + w]) for w in range(8, 13)])


def olcekle(v, tur):
    if tur == "dogrusal":
        return (v / np.percentile(v, 99.9)).astype(np.float32)
    q = np.sort(v)
    return (np.searchsorted(q, v) / len(v)).astype(np.float32)


class Hesap:
    def __init__(self, S, hc, tur="dogrusal"):
        self.sira = np.argsort(hc, kind="stable")
        h = hc[self.sira]
        self.bas = np.nonzero(np.r_[True, h[1:] != h[:-1]])[0]
        self.no = h[self.bas]
        self.V = {k: [olcekle(v, tur)[self.sira] for _, v in L] for k, L in secenekler(S).items()}

    def puan(self, w, x, d, b):
        return w[0] * self.V["yakinlik"][x] + w[1] * self.V["heybet"][d] + w[2] * self.V["boy"][d] + w[3] * self.V["bicim"][b]

    def hucre_puani(self, *a):
        return np.maximum.reduceat(self.puan(*a), self.bas)

    def en_iyi(self, *a):
        """Her hücrenin en iyi adayının satır numarası."""
        p = self.puan(*a)
        m = np.maximum.reduceat(p, self.bas)
        g = np.repeat(np.arange(len(self.bas)), np.diff(np.r_[self.bas, len(p)]))
        k = np.nonzero(p == m[g])[0]
        _, ilk = np.unique(g[k], return_index=True)
        return self.sira[k[ilk]]


def deneme(H, n=2000, agirlik="serbest", tohum=1):
    rng = np.random.default_rng(tohum)
    s10, s50, ilk = np.zeros(len(H.no)), np.zeros(len(H.no)), []
    for _ in range(n):
        w = rng.dirichlet(np.ones(4)) if agirlik == "serbest" else np.full(4, .25)
        p = H.hucre_puani(w, rng.integers(6), rng.integers(5), rng.integers(5))
        o = np.argpartition(-p, 50)[:50]
        o = o[np.argsort(-p[o])]
        s10[o[:10]] += 1
        s50[o] += 1
        ilk.append(set(o[:10].tolist()))
    return s10 / n, s50 / n, ilk


def pareto(M):
    """Hiçbir satıra bütün sütunlarda yenilmeyenler."""
    r = []
    for i, a in enumerate(M):
        r.append(not np.any(np.all(M >= a, 1) & np.any(M > a, 1)))
    return np.array(r)


def main():
    t0 = time.time()
    d = np.load(T.VERI / "olcut_tablo.npz")
    la, lo, S = d["la"], (d["lo"] + 180) % 360 - 180, d["S"]
    hc, mla, mlo = hucre(la, lo)
    son = {}
    for tur in ("dogrusal", "sira"):
        H = Hesap(S, hc, tur)
        temel = H.hucre_puani(np.full(4, .25), 2, 2, 2)
        t10 = set(np.argsort(-temel)[:10].tolist())
        n = 2000 if tur == "dogrusal" else 500
        a10, a50, A = deneme(H, n)
        b10, b50, B = deneme(H, 500, "esit")
        ikili = lambda L: float(np.mean([len(L[i] & L[j]) for i, j in np.random.default_rng(2).integers(0, len(L), (4000, 2)) if i != j]))
        son[tur] = dict(hucre=len(H.no), esit_agirlik_ilk10_temelle_ortak=float(np.mean([len(t10 & s) for s in B])), esit_agirlik_en_az=int(min(len(t10 & s) for s in B)), esit_agirlik_ikili_ortak=ikili(B),
                        serbest_ilk10_temelle_ortak=float(np.mean([len(t10 & s) for s in A])), serbest_ikili_ortak=ikili(A), kabul50=int((a10 > .5).sum()), kabul25=int((a10 > .25).sum()), kabul10=int((a10 > .1).sum()), ilk50_kabul50=int((a50 > .5).sum()))
        print(tur, json.dumps(son[tur], ensure_ascii=False), round(time.time() - t0), "sn", flush=True)
        if tur == "dogrusal":
            E = H.en_iyi(np.full(4, .25), 2, 2, 2)
            Sx = secenekler(S)
            M = np.column_stack([np.maximum.reduceat(Sx[k][2][1][H.sira], H.bas) for k in OLCU])
            pr = pareto(M)
            sec = np.argsort(-a10 - 1e-3 * a50 - 1e-6 * temel)
            R = []
            for s, i in enumerate(sec, 1):
                e = E[i]
                R.append(dict(sira=s, hucre=int(H.no[i]), h_enlem=round(float(mla[H.no[i]]), 2), h_boylam=round(float(mlo[H.no[i]]), 2), kabul_ilk10=round(float(a10[i]), 3), kabul_ilk50=round(float(a50[i]), 3), puan=round(float(temel[i]), 4), pareto=int(pr[i]),
                              enlem=round(float(la[e]), 4), boylam=round(float(lo[e]), 4), yakinlik=round(float(Sx["yakinlik"][2][1][e]), 3), heybet=round(float(Sx["heybet"][2][1][e]), 2), boy=round(float(Sx["boy"][2][1][e])), bicim=round(float(Sx["bicim"][2][1][e]), 2),
                              gorunme=round(float(S[e, 27]), 3), dunya_yuk=round(float(S[e, 28]), 1), ufuk_km=round(float(S[e, 29]), 1), azimut=round(float(S[e, 30]), 1)))
            with open(BU / "olcut_hucreler.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, R[0])
                w.writeheader()
                w.writerows(R)
            for a in R[:25]:
                y = adlar.yakinlar(a["enlem"], a["boylam"], 160)
                print(a["sira"], a["enlem"], a["boylam"], "| kabul", a["kabul_ilk10"], a["kabul_ilk50"], "puan", a["puan"], "P" if a["pareto"] else "-", "| yakınlık", a["yakinlik"], "heybet", a["heybet"], "boy", a["boy"], "biçim", a["bicim"], "| görünme", a["gorunme"], "yük", a["dunya_yuk"], "ufuk", a["ufuk_km"], "|", "; ".join(f"{q[1]} {q[0]} km" for q in y[:2]))
            son["pareto"] = int(pr.sum())
    (BU / "olcut_sonuc.json").write_text(json.dumps(son, ensure_ascii=False, indent=1), encoding="utf-8")
    print(son.get("pareto"), "Pareto hücresi;", round(time.time() - t0), "sn")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
