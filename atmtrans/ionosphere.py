"""Ionospheric cutoff: waves below the F2-layer critical frequency are reflected.

foF2 varies from ~3 MHz (night, solar minimum) to ~15 MHz (day, solar maximum).
We use a representative foF2 = 10 MHz and a smooth transition in log f.
Returns an *effective* optical depth (it is reflection, not absorption),
plus D-layer absorption ~ 1/f^2 that is ~0.1 dB at 30 MHz.
"""
import numpy as np

FOF2_MHZ = 10.0
FOF2_RANGE_MHZ = (3.0, 15.0)


def ionosphere_tau(f_hz, fof2_mhz=FOF2_MHZ, width=0.08):
    f = np.asarray(f_hz, dtype=float) / 1e6
    x = np.log(f / fof2_mhz) / width
    trans = 1 / (1 + np.exp(-np.clip(x, -60, 60)))
    tau_refl = -np.log(np.clip(trans, 1e-20, 1))
    tau_d = (0.1 / 4.343) * (30.0 / np.maximum(f, 1e-3)) ** 2
    return tau_refl + tau_d
