"""Riemann açık formülü: asalları yakalamak için kaç sıfır gerekir?
Çalıştırma: python riemann_analiz.py   (gerekenler: numpy, mpmath)"""
import json, math, os
import numpy as np
import mpmath as mp

N_MAX = 500
if os.path.exists("sifirlar.json"):
    g = np.array(json.load(open("sifirlar.json")))
else:
    mp.mp.dps = 20
    g = np.array([float(mp.zetazero(n).imag) for n in range(1, N_MAX + 1)])
    json.dump(g.tolist(), open("sifirlar.json", "w"))

def mangoldt(n):               # n = p^k ise ln p, değilse 0
    for p in range(2, n + 1):
        if n % p == 0:
            while n % p == 0:
                n //= p
            return math.log(p) if n == 1 else 0.0
    return 0.0

def psi_gercek(x):
    return sum(mangoldt(n) for n in range(2, int(x) + 1))

def psi_yaklasik(x, N, yontem):
    taban = x - math.log(2 * math.pi) - 0.5 * math.log(1 - x ** -2)
    if N == 0:
        return taban
    k = np.arange(1, N + 1)
    t = g[:N]
    rho = 0.5 + 1j * t
    terim = 2 * np.real(np.exp(rho * math.log(x)) / rho)
    if yontem == "lanczos":
        w = np.sinc(k / (N + 1))
    elif yontem == "fejer":
        w = 1 - k / (N + 1)
    else:
        w = 1.0
    return taban - float(np.sum(w * terim))

sonuc = []
for yontem in ["duz", "lanczos", "fejer"]:
    for N in [0, 10, 25, 50, 100, 200, 500]:
        for X in [30, 50, 100, 200]:
            hata, dogru = [], 0
            deger = [psi_yaklasik(n + 0.5, N, yontem) for n in range(1, X + 1)]
            for i, n in enumerate(range(1, X + 1)):
                if n >= 2:
                    hata.append(abs(deger[i] - psi_gercek(n)))
            for n in range(2, X + 1):
                sicrama = deger[n - 1] - deger[n - 2]
                dogru += (sicrama > math.log(2) / 2) == (mangoldt(n) > 0)
            sonuc.append(dict(yontem=yontem, N=N, X=X, oh=float(np.mean(hata)),
                              dogruluk=100 * dogru / (X - 1)))
json.dump(sonuc, open("sonuclar.json", "w"))

# her aralık ve yöntem için %100 doğruluk veren en küçük sıfır sayısı (1..500 taraması)
esik = {}
for yontem in ["duz", "lanczos", "fejer"]:
    for X in [30, 50, 100]:
        bulunan, kalici = None, None
        for N in range(1, N_MAX + 1):
            d = [psi_yaklasik(n + 0.5, N, yontem) for n in range(1, X + 1)]
            tam = all((d[n-1] - d[n-2] > math.log(2)/2) == (mangoldt(n) > 0) for n in range(2, X + 1))
            if tam:
                bulunan = bulunan or N
                kalici = kalici or N
            else:
                kalici = None
        esik[f"{yontem}-{X}"] = (bulunan, kalici)
json.dump(esik, open("esik.json", "w"))
print("gamma1 =", g[0], "gamma500 =", g[-1])
for s in sonuc: print(s["yontem"], s["N"], s["X"], round(s["oh"], 3), round(s["dogruluk"], 1))
print(esik)

# Ek analiz: karar eşiğine duyarlılık ve yanlış sınıflandırmaların kaynağı (N = 500)
asal = lambda n: n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))
for yontem in ["duz", "lanczos", "fejer"]:
    d = [psi_yaklasik(n + 0.5, N_MAX, yontem) for n in range(1, 201)]
    sic = {n: d[n-1] - d[n-2] for n in range(2, 201)}
    for c in [0.3, 0.4, 0.5, 0.6, 0.7]:
        for X in [100, 200]:
            ok = sum((sic[n] > c * math.log(2)) == (mangoldt(n) > 0) for n in range(2, X + 1))
            print(yontem, "esik", c, "x<=", X, round(100 * ok / (X - 1), 1))
    t = 0.5 * math.log(2)
    fp = [n for n in sic if mangoldt(n) == 0 and sic[n] > t]
    fn = [n for n in sic if mangoldt(n) > 0 and sic[n] <= t]
    print(yontem, "yanlis pozitif", fp, "yanlis negatif", fn)
    print(yontem, "asala komsu olan hata:", sum(asal(n-1) or asal(n+1) for n in fp), "/", len(fp))
    pp = [n for n in range(101, 201) if mangoldt(n)]
    print(yontem, "101-200 sicrama/ln p:", round(float(np.mean([sic[n] / mangoldt(n) for n in pp])), 2),
          "en kucuk asal kuvveti:", round(min(sic[n] for n in pp), 3),
          "en buyuk digeri:", round(max(sic[n] for n in range(101, 201) if not mangoldt(n)), 3))
