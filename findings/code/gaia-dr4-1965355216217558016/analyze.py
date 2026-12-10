#!/usr/bin/env python3
"""Refit the eclipse model to the ZTF DR24 light curves in lightcurve.csv.
Usage: python3 analyze.py   (needs numpy, pandas, scipy)"""
import json, pathlib
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
here = pathlib.Path(__file__).resolve().parent
d = pd.read_csv(here / "lightcurve.csv")
def model(t, b, P, T0, A1, w1, A2, ph2):
    """Deep Gaussian dip at T0; shallow dip (same width) at phase ph2."""
    x = ((t - T0) / P + .5) % 1 - .5
    y = ((t - T0) / P - ph2 + .5) % 1 - .5
    return b + A1*np.exp(-.5*(x*P/w1)**2) + A2*np.exp(-.5*(y*P/w1)**2)
names = "base_mag period_d T0_hjd depth1 sigma1_d depth2 phase2".split()
out = {}
for band in ("r", "g"):
    q = d[(d.star == "target") & (d.band == band) & (d.field == 731)]
    p, c = curve_fit(model, q.hjd, q.mag, sigma=q.magerr, absolute_sigma=True, maxfev=40000,
                     p0=[q.mag.median(), 3.458546, 2459500.208, .2, .04, .04, .5])
    chi = (((q.mag - model(q.hjd, *p)) / q.magerr)**2).sum() / (len(q) - 7)
    out[band] = dict(n=len(q), chi2_red=round(float(chi), 3), **{k: [float(v), float(e)] for k, v, e in zip(names, p, np.sqrt(np.diag(c)))})
P, T0, w = out["r"]["period_d"][0], out["r"]["T0_hjd"][0], out["r"]["sigma1_d"][0]
# Scrambled-time control on r-band fades
q = d[(d.star == "target") & (d.band == "r") & (d.field == 731)]
t = q.hjd.values - 2459500; fade = (q.mag - q.mag.median() > .12).values
F = np.arange(.1, 6, 1/(2900*8))
def peak(x):
    best = (0, 0)
    for i in range(0, len(F), 10000):
        a = 2*np.pi*np.outer(F[i:i+10000], x); z = np.hypot(np.cos(a).sum(1), np.sin(a).sum(1))/len(x)
        if z.max() > best[0]: best = (float(z.max()), float(F[i + z.argmax()]))
    return best
rng = np.random.default_rng(3)
out["control"] = dict(n_fades=int(fade.sum()), n_nights=len(set(np.floor(q.hjd[fade]))), real=peak(t[fade])[0],
    trial_period_d=1/peak(t[fade])[1], max_of_100_scrambles=max(peak(rng.choice(t, fade.sum(), replace=False))[0] for _ in range(100)))
# Held-out and neighbour tests at the r-band ephemeris
def at_eclipse(sel):
    s = d[sel]; x = ((s.hjd - T0)/P + .5) % 1 - .5; b = s.mag.median(); i = abs(x*P) < 2*w; o = abs(x*P) > 5*w
    return dict(n_in=int(i.sum()), mean_in=round(float((s.mag[i]-b).mean()), 4) if i.any() else None, n_out=int(o.sum()), mean_out=round(float((s.mag[o]-b).mean()), 4))
for star, band, field in [("target", "g", 731), ("target", "g", 1730), ("target", "r", 1730), ("neighbour_5.6arcsec", "r", 731)]:
    out[f"{star}_{band}_{field}"] = at_eclipse((d.star == star) & (d.band == band) & (d.field == field))
(here / "results.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
