#!/usr/bin/env python
"""Sanity checks on the assembled spectrum against well-known values.

Also writes overlap_check.png comparing HITRAN and ITU-R P.676 across 0.4-1.6 THz.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from atmtrans import combine

C = 2.99792458e8
s = combine.build()
lam = s["lam_um"]
T = s["total"]


def at_um(l):
    return T[np.argmin(np.abs(np.log(lam / l)))]


def at_ghz(f):
    return at_um(C / (f * 1e9) * 1e6)


def mean_um(a, b):
    m = (lam >= a) & (lam <= b)
    return T[m].mean()


def db(t):
    return -10 * np.log10(max(t, 1e-30))


checks = [
    ("T(550 nm) in 0.70-0.88", 0.70 <= at_um(0.55) <= 0.88, at_um(0.55)),
    ("T(300 nm) < 0.05", at_um(0.30) < 0.05, at_um(0.30)),
    ("T(250 nm) ~ 0", at_um(0.25) < 1e-6, at_um(0.25)),
    ("mean T 10-12 um > 0.6", mean_um(10, 12) > 0.6, mean_um(10, 12)),
    ("T(15 um, CO2) < 0.01", at_um(15.0) < 0.01, at_um(15.0)),
    ("mean T 30-200 um < 0.05 (far-IR opaque)", mean_um(30, 200) < 0.05, mean_um(30, 200)),
    ("60 GHz > 20 dB", db(at_ghz(60)) > 20, db(at_ghz(60))),
    ("22.2 GHz in 0.3-1.0 dB", 0.3 <= db(at_ghz(22.235)) <= 1.0, db(at_ghz(22.235))),
    ("183 GHz > 20 dB", db(at_ghz(183.31)) > 20, db(at_ghz(183.31))),
    ("T(1 GHz) > 0.98", at_ghz(1) > 0.98, at_ghz(1)),
    ("T(100 MHz) > 0.98", at_ghz(0.1) > 0.98, at_ghz(0.1)),
    ("T(3 MHz) ~ 0", at_ghz(0.003) < 1e-3, at_ghz(0.003)),
]
ok = True
for name, passed, val in checks:
    ok &= passed
    print(f"{'PASS' if passed else 'FAIL'}  {name:45s} value={val:.4g}")

# --- overlap diagnostic
f = C / (lam * 1e-6)
m = (f > 0.4e12) & (f < 1.6e12)
fig, axs = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
for ax, a, b, name in [(axs[0], "lbl_H2O_cont", "p676_wet", "H$_2$O"), (axs[1], "lbl_O2", "p676_dry", "dry/O$_2$")]:
    ta = -np.log(np.clip(s[a][m], 1e-300, 1))
    tb = -np.log(np.clip(s[b][m], 1e-300, 1))
    ax.semilogy(f[m] / 1e12, ta, label="HITRAN (+continuum)", lw=1)
    ax.semilogy(f[m] / 1e12, tb, label="ITU-R P.676", lw=1)
    ax.set_ylabel(f"zenith τ, {name}")
    ax.axvspan(0.8, 1.2, color="0.9")
    ax.legend(fontsize=8)
axs[1].set_xlabel("Frequency (THz)")
fig.tight_layout()
fig.savefig("overlap_check.png", dpi=150)
r = np.median(-np.log(s["lbl_H2O_cont"][m & (f > 0.8e12) & (f < 1.2e12)]) /
              -np.log(s["p676_wet"][m & (f > 0.8e12) & (f < 1.2e12)]))
print(f"median tau ratio HITRAN/P.676 (H2O, 0.8-1.2 THz) = {r:.3g}")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
