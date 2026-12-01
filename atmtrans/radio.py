"""mm-wave / radio gaseous absorption from ITU-R P.676 (Annex 1 line-by-line, via `itur`).

Integrates the specific attenuation (dB/km) through the same layered
atmosphere used elsewhere. Returns zenith optical depths split into the dry
(O2 + N2 continuum) and water-vapour parts.
"""
import warnings
import numpy as np
from . import atmosphere

DB_PER_NEPER = 10 * np.log10(np.e)


def p676_tau(f_ghz, edges=None):
    import itur.models.itu676 as itu676
    if edges is None:
        edges = np.concatenate([np.arange(0, 10, 0.25), np.arange(10, 30, 1.0),
                                np.arange(30, 61, 2.5)])
    f = np.asarray(f_ghz, dtype=float)
    fc = np.clip(f, 1.0, 1000.0)
    tau_dry = np.zeros_like(fc)
    tau_wet = np.zeros_like(fc)
    zm = 0.5 * (edges[1:] + edges[:-1])
    dz = np.diff(edges)
    prof = atmosphere.profile(zm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for T, P, vmr, d in zip(prof["T"], prof["P"], prof["H2O"], dz):
            n_air = atmosphere.number_density(P, T)                  # cm^-3
            rho = vmr * n_air / atmosphere.N_A * atmosphere.M_H2O * 1e6   # g/m^3
            e = rho * T / 216.7                                      # hPa
            p_dry = P - e
            g0 = np.asarray(itu676.gamma0_exact(fc, p_dry, rho, T).value)
            gw = np.asarray(itu676.gammaw_exact(fc, p_dry, rho, T).value)
            tau_dry += g0 * d / DB_PER_NEPER
            tau_wet += gw * d / DB_PER_NEPER
    # Below 1 GHz absorption keeps falling (~f^2 for the O2 Debye/H2O wings)
    low = f < 1.0
    tau_dry[low] *= (f[low] / 1.0) ** 2
    tau_wet[low] *= (f[low] / 1.0) ** 2
    return tau_dry, tau_wet
