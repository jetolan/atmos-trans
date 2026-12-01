"""Line-by-line zenith transmission from HITRAN through a layered atmosphere.

Strategy (keeps a 20-34000 cm^-1 calculation tractable):

* Spectrum is processed in narrow chunks (~1% wide, a couple of output bins).
* For each chunk, species and layer, Voigt profiles (scipy wofz) of the
  relevant lines are evaluated on a uniform grid whose step is half of that
  layer's narrowest typical line half-width, out to 50 half-widths.
* Each layer's absorption is interpolated onto a common fine grid that
  resolves the narrowest (stratospheric, Doppler) lines, summed into a zenith
  optical depth, and *transmittance* (not tau) is averaged into output bins.
* Weak lines whose total-column equivalent width is < 1e-6 cm^-1 are skipped.

Line wings beyond 50 half-widths are dropped; the water continuum is added
separately (continuum.py).
"""
import os
import numpy as np
from scipy.special import wofz

from . import atmosphere
from .hitran_fetch import SPECIES, load_lines, DATA_DIR

C2 = 1.4387769            # cm K
T_REF = 296.0
C_LIGHT = 2.99792458e10
AMU = 1.66053907e-27
N_HW = 50.0               # wing cutoff, in Voigt half-widths
EW_MIN = 1e-6             # cm^-1, total-column equivalent width cutoff
MASS = {"H2O": 18.0, "CO2": 44.0, "O3": 48.0, "N2O": 44.0, "CO": 28.0, "CH4": 16.0, "O2": 32.0}
SP_LIST = list(SPECIES)

_G = {}   # per-process globals (line data, layers)


def _doppler_rel(T, mass_amu):
    """Doppler HWHM / nu."""
    return np.sqrt(2 * np.log(2) * 1.380649e-23 * T / (mass_amu * AMU)) / (C_LIGHT / 100)


def _init():
    import hapi  # noqa: F401  (partition sums)
    from hapi import partitionSum
    lays = atmosphere.layers()
    _G["layers"] = lays
    _G["lines"] = {}
    for sp in SP_LIST:
        L = load_lines(sp)
        M = SPECIES[sp][0]
        N_tot = sum(l["col"][sp] for l in lays)
        keep = L["sw"] * N_tot > EW_MIN
        L = {k: v[keep] for k, v in L.items()}
        isos = np.unique(L["local_iso_id"])
        # per-layer partition-function ratio Q(296)/Q(T), per isotopologue
        qr = {}
        for I in isos:
            try:
                q296 = partitionSum(M, int(I), T_REF)
                qr[int(I)] = np.array([q296 / partitionSum(M, int(I), l["T"]) for l in lays])
            except Exception:
                qr[int(I)] = np.array([(T_REF / l["T"]) ** 1.5 for l in lays])
        L["qratio"] = np.stack([qr[int(i)] for i in L["local_iso_id"]], axis=1)  # (nlay, nlines)
        _G["lines"][sp] = L


def _layer_tau(sp, il, lo, hi, step):
    """Optical depth of species sp in layer il on uniform grid [lo, hi] with given step."""
    lay = _G["layers"][il]
    L = _G["lines"][sp]
    p_atm = lay["P"] / 1013.25
    T = lay["T"]
    n = int(np.ceil((hi - lo) / step)) + 1
    grid = lo + step * np.arange(n)
    tau = np.zeros(n)
    # coarse line selection with generous margin, refined below
    margin = N_HW * (0.12 * p_atm + _doppler_rel(T, MASS[sp]) * hi * 1.2) + step
    i0, i1 = np.searchsorted(L["nu"], [lo - margin, hi + margin])
    if i1 <= i0:
        return grid, tau
    nu0 = L["nu"][i0:i1]
    S0 = L["sw"][i0:i1]
    El = L["elower"][i0:i1]
    S = S0 * L["qratio"][il, i0:i1] * np.exp(-C2 * El / T) / np.exp(-C2 * El / T_REF) * \
        (1 - np.exp(-C2 * nu0 / T)) / (1 - np.exp(-C2 * nu0 / T_REF))
    x_self = lay["vmr_h2o"] if sp == "H2O" else 0.0
    gL = (T_REF / T) ** L["n_air"][i0:i1] * p_atm * \
        (L["gamma_air"][i0:i1] * (1 - x_self) + L["gamma_self"][i0:i1] * x_self)
    nuc = nu0 + L["delta_air"][i0:i1] * p_atm
    gD = _doppler_rel(T, MASS[sp]) * nuc
    gV = 0.5346 * gL + np.sqrt(0.2166 * gL ** 2 + gD ** 2)
    wing = N_HW * gV
    sel = (nuc + wing > lo) & (nuc - wing < hi) & (S * lay["col"][sp] > EW_MIN * 1e-2)
    if not sel.any():
        return grid, tau
    nuc, S, gL, gD, wing = nuc[sel], S[sel], gL[sel], gD[sel], wing[sel]
    sigma = gD / np.sqrt(2 * np.log(2))
    # batch lines with similar window sizes
    order = np.argsort(wing)
    nuc, S, gL, sigma, wing = nuc[order], S[order], gL[order], sigma[order], wing[order]
    kw = np.ceil(2 * wing / step).astype(int) + 2
    start = np.floor((nuc - wing - lo) / step).astype(int)
    max_elems = 4_000_000
    a = 0
    nl = len(nuc)
    while a < nl:
        # kw is sorted ascending: largest batch whose (lines x K) fits the budget
        b = min(nl, a + max(1, max_elems // kw[a]))
        while b > a + 1 and (b - a) * kw[b - 1] > max_elems:
            b = a + (b - a) // 2
        K = kw[b - 1]
        idx = start[a:b, None] + np.arange(K)[None, :]
        nu_pts = lo + step * idx
        z = ((nu_pts - nuc[a:b, None]) + 1j * gL[a:b, None]) / (sigma[a:b, None] * np.sqrt(2))
        prof = wofz(z).real / (sigma[a:b, None] * np.sqrt(2 * np.pi))
        valid = (idx >= 0) & (idx < n) & (np.abs(nu_pts - nuc[a:b, None]) <= wing[a:b, None])
        vals = np.where(valid, prof * S[a:b, None], 0.0)
        idxc = np.where(valid, idx, n)
        tau += np.bincount(idxc.ravel(), weights=vals.ravel(), minlength=n + 1)[:n]
        a = b
    return grid, tau * lay["col"][sp]


def _chunk(args):
    """Compute bin-averaged transmittances for output bins with nu edges `edges`."""
    edges = args
    if not _G:
        _init()
    lo, hi = edges[0], edges[-1]
    d_fine = 0.5 * _doppler_rel(200.0, 48.0) * lo
    nf = int(np.ceil((hi - lo) / d_fine)) + 1
    fine = lo + d_fine * np.arange(nf)
    tau_sp = {}
    for sp in SP_LIST:
        acc = np.zeros(nf)
        for il, lay in enumerate(_G["layers"]):
            p_atm = lay["P"] / 1013.25
            step = 0.5 * max(0.03 * p_atm * (T_REF / lay["T"]) ** 0.75,
                             _doppler_rel(lay["T"], 48.0) * lo)
            step = max(step, d_fine)
            grid, t = _layer_tau(sp, il, lo, hi, step)
            acc += t if len(grid) == nf and step == d_fine else np.interp(fine, grid, t)
        tau_sp[sp] = acc
    tot = sum(tau_sp.values())
    nb = len(edges) - 1
    which = np.clip(np.searchsorted(edges, fine, side="right") - 1, 0, nb - 1)
    cnt = np.bincount(which, minlength=nb)
    out = {"total": np.bincount(which, weights=np.exp(-tot), minlength=nb) / cnt}
    for sp in SP_LIST:
        out[sp] = np.bincount(which, weights=np.exp(-tau_sp[sp]), minlength=nb) / cnt
    return out


def compute(nu_edges, nproc=None, bins_per_chunk=2, cache=True):
    """Bin-averaged line transmittance for bins with (ascending) wavenumber edges.

    Returns dict: 'total' and per-species arrays of length len(nu_edges)-1.
    """
    path = os.path.join(DATA_DIR, "lbl_cache.npz")
    if cache and os.path.exists(path):
        d = np.load(path)
        if np.array_equal(d["nu_edges"], nu_edges):
            return {k: d[k] for k in d.files if k != "nu_edges"}
    for sp in SP_LIST:   # make sure downloads happen in the parent process
        load_lines(sp)
    nb = len(nu_edges) - 1
    jobs = [nu_edges[i:min(i + bins_per_chunk, nb) + 1] for i in range(0, nb, bins_per_chunk)]
    # big chunks first for load balancing
    import multiprocessing as mp
    nproc = nproc or max(1, (os.cpu_count() or 2) - 1)
    with mp.get_context("spawn").Pool(nproc, initializer=_init) as pool:
        results = []
        for k, r in enumerate(pool.imap(_chunk, jobs, chunksize=4)):
            results.append(r)
            if k % 50 == 0:
                print(f"  LBL chunk {k}/{len(jobs)}  nu={jobs[k][0]:.1f} cm-1", flush=True)
    out = {k: np.concatenate([r[k] for r in results]) for k in results[0]}
    if cache:
        np.savez_compressed(path, nu_edges=nu_edges, **out)
    return out
