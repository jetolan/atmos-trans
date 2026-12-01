"""Assemble the full UV-to-radio zenith transmission spectrum on one log-wavelength grid."""
import os
import numpy as np

from . import uv, continuum, radio, ionosphere, hitran_lbl
from .hitran_fetch import NU_MIN, NU_MAX, DATA_DIR

C = 2.99792458e8
LAM_MIN_UM, LAM_MAX_UM = 0.1, 1.0e8          # 0.1 um .. 100 m
BINS_PER_DECADE = 800
F_BLEND = (0.8e12, 1.2e12)                    # Hz, HITRAN <-> ITU-R P.676 hand-over
COMPONENTS = ["H2O", "CO2", "O3", "O2", "CH4", "N2O", "CO", "Scattering", "Ionosphere"]


def grid():
    nd = np.log10(LAM_MAX_UM / LAM_MIN_UM)
    edges = np.logspace(np.log10(LAM_MIN_UM), np.log10(LAM_MAX_UM), int(nd * BINS_PER_DECADE) + 1)
    centers = np.sqrt(edges[1:] * edges[:-1])
    return edges, centers


def _subsample_mean_T(fun, lam_edges, nsub=7):
    """Average exp(-tau) of a smooth/peaky function over each bin using sub-samples."""
    t = np.linspace(0, 1, nsub + 2)[1:-1]
    le = np.log(lam_edges)
    lam = np.exp(le[:-1, None] + (le[1:] - le[:-1])[:, None] * t[None, :])
    taus = fun(lam.ravel())
    if isinstance(taus, tuple):
        return tuple(np.exp(-x.reshape(lam.shape)).mean(axis=1) for x in taus)
    return np.exp(-taus.reshape(lam.shape)).mean(axis=1)


def build(recompute=False):
    path = os.path.join(DATA_DIR, "spectrum.npz")
    if os.path.exists(path) and not recompute:
        d = np.load(path)
        return {k: d[k] for k in d.files}

    lam_edges, lam = grid()
    freq = C / (lam * 1e-6)
    nu = 1e4 / lam                                  # cm^-1
    nb = len(lam)

    # --- HITRAN line-by-line (ascending wavenumber => reversed wavelength order)
    in_lbl = (1e4 / lam_edges[1:] >= NU_MIN) & (1e4 / lam_edges[:-1] <= NU_MAX)
    idx = np.where(in_lbl)[0]
    nu_edges = (1e4 / lam_edges[idx[0]: idx[-1] + 2])[::-1]
    lbl = hitran_lbl.compute(nu_edges, cache=not recompute)
    T_lbl = {k: np.ones(nb) for k in lbl}
    for k, v in lbl.items():
        T_lbl[k][idx] = v[::-1]

    # --- smooth terms
    tau_cont = np.where(lam > 2.5, continuum.h2o_continuum_tau(nu), 0.0)
    T_ray = np.exp(-(uv.rayleigh_tau(lam) + uv.aerosol_tau(lam)))
    T_o3uv = _subsample_mean_T(lambda l: uv.o3_uv_tau(l), lam_edges)
    T_o2uv = _subsample_mean_T(lambda l: uv.o2_uv_tau(l), lam_edges)

    # --- ITU-R P.676 (mm / radio), evaluated only where it is used
    use_p = freq < F_BLEND[1] * 1.05
    T_dry = np.ones(nb)
    T_wet = np.ones(nb)
    sl = np.where(use_p)[0]
    T_dry[sl], T_wet[sl] = _subsample_mean_T(
        lambda l: radio.p676_tau(C / (l * 1e-6) / 1e9), lam_edges[sl[0]: sl[-1] + 2])

    T_iono = _subsample_mean_T(lambda l: ionosphere.ionosphere_tau(C / (l * 1e-6)), lam_edges)

    # --- blend weight: 1 => HITRAN side, 0 => P.676 side (linear in log f)
    w = np.clip((np.log(freq) - np.log(F_BLEND[0])) / (np.log(F_BLEND[1]) - np.log(F_BLEND[0])), 0, 1)

    def blend(a, b):
        return np.exp(w * np.log(np.clip(a, 1e-300, 1)) + (1 - w) * np.log(np.clip(b, 1e-300, 1)))

    comp = {
        "H2O": blend(T_lbl["H2O"] * np.exp(-tau_cont), T_wet),
        "O2": blend(T_lbl["O2"] * T_o2uv, T_dry),
        "O3": T_lbl["O3"] * T_o3uv,
        "CO2": T_lbl["CO2"], "CH4": T_lbl["CH4"], "N2O": T_lbl["N2O"], "CO": T_lbl["CO"],
        "Scattering": T_ray,
        "Ionosphere": T_iono,
    }
    T_ir = T_lbl["total"] * np.exp(-tau_cont) * T_o3uv * T_o2uv
    total = blend(T_ir, T_dry * T_wet) * T_ray * T_iono

    out = {"lam_um": lam, "lam_edges_um": lam_edges, "total": total,
           # diagnostics for the HITRAN / P.676 overlap check
           "lbl_H2O_cont": T_lbl["H2O"] * np.exp(-tau_cont), "lbl_O2": T_lbl["O2"],
           "p676_wet": T_wet, "p676_dry": T_dry}
    out.update({f"comp_{k}": v for k, v in comp.items()})
    np.savez_compressed(path, **out)
    return out
