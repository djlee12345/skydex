#!/usr/bin/env python3
"""Refit the two-eclipse model to the ZTF DR24 light curves in lightcurve.csv,
and run the scrambled-time, held-out and neighbour tests.
Usage: python3 analyze.py   (needs numpy, pandas, scipy)"""
import json, pathlib
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
P0, FIELD, FADE = 1.374912, 800, 0.12   # orbital period guess (d), main ZTF field, fade threshold (mag)
here = pathlib.Path(__file__).resolve().parent
d = pd.read_csv(here / "lightcurve.csv")
def model(t, b, P, T0, A1, w1, A2, w2, ph2):
    x = ((t - T0) / P + .5) % 1 - .5
    y = ((t - T0) / P - ph2 + .5) % 1 - .5
    return b + A1*np.exp(-.5*(x*P/w1)**2) + A2*np.exp(-.5*(y*P/w2)**2)
def fit(q, T0guess):
    best = None
    for off in (0, P0/2):
      for w0 in (.015, .03, .06):
        try:
            p, c = curve_fit(model, q.hjd, q.mag, sigma=q.magerr, absolute_sigma=True, maxfev=60000,
                             p0=[q.mag.median(), P0, T0guess + off, .2, w0, .1, w0, .5])
        except RuntimeError:
            continue
        k = (((q.mag - model(q.hjd, *p)) / q.magerr)**2).sum()
        if not np.all(np.isfinite(np.diag(c))): continue
        if best is None or k < best[0]: best = (k, p, np.sqrt(np.diag(c)))
    k, p, s = best; p, s = p.copy(), s.copy()
    if p[5] > p[3]:   # label the deeper eclipse as eclipse 1
        p[2] += p[7]*p[1]; p[[3, 4, 5, 6]] = p[[5, 6, 3, 4]]; s[[3, 4, 5, 6]] = s[[5, 6, 3, 4]]; p[7] = 1 - p[7]
    names = "base_mag period_d T0_hjd depth1 sigma1_d depth2 sigma2_d phase2".split()
    return dict(n=len(q), chi2_red=round(float(k/(len(q)-8)), 3), **{n: [float(v), float(e)] for n, v, e in zip(names, p, s)})
q = d[(d.star == "target") & (d.band == "r") & (d.field == FIELD)]
fade = (q.mag - q.mag.median() > FADE).values
# Fades include both eclipses, half an orbit apart, so take their timing modulo P0/2
ph = ((q.hjd - 2459500)/(P0/2)) % 1; c = np.angle(np.exp(2j*np.pi*ph[fade]).mean())/(2*np.pi)
out = {"r": fit(q, 2459500 + c*P0/2)}
P, T0, w = out["r"]["period_d"][0], out["r"]["T0_hjd"][0], out["r"]["sigma1_d"][0]
g = d[(d.star == "target") & (d.band == "g") & (d.field == FIELD)]
out["g"] = fit(g, T0)
# g-band fit starting from the r timing: report where g's deeper eclipse falls in the r ephemeris
out["g"]["deeper_eclipse_phase_in_r_ephemeris"] = float(((out["g"]["T0_hjd"][0] - T0)/P) % 1)
t = q.hjd.values - 2459500
F = np.arange(.05, 6, 1/(3000*8))
def peak(x):
    best = (0, 0)
    for i in range(0, len(F), 10000):
        a = 2*np.pi*np.outer(F[i:i+10000], x); z = np.hypot(np.cos(a).sum(1), np.sin(a).sum(1))/len(x)
        if z.max() > best[0]: best = (float(z.max()), float(F[i + z.argmax()]))
    return best
rng = np.random.default_rng(3); real = peak(t[fade])
out["control"] = dict(fade_threshold_mag=FADE, n_fades=int(fade.sum()), n_nights=len(set(np.floor(q.hjd[fade]))), real=real[0],
    trial_period_d=1/real[1], max_of_100_scrambles=max(peak(rng.choice(t, fade.sum(), replace=False))[0] for _ in range(100)))
def at_eclipse(s, ph0=0):
    x = ((s.hjd - T0)/P - ph0 + .5) % 1 - .5; b = s.mag.median(); i = abs(x*P) < 1.5*w; o = abs((((s.hjd - T0)/P*2) % 1) - .5) < .3
    return dict(n_in=int(i.sum()), mean_in=round(float((s.mag[i]-b).mean()), 4) if i.any() else None, n_out=int(o.sum()), mean_out=round(float((s.mag[o]-b).mean()), 4))
out["tests"] = {}
for (star, band, field), s in d.groupby(["star", "band", "field"]):
    if star == "target" and band == "r" and field == FIELD: continue
    out["tests"][f"{star}_{band}_{field}"] = at_eclipse(s)
(here / "results.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
