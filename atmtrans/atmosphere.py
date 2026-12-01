"""Mid-latitude standard atmosphere for zenith transmission calculations.

* Temperature / pressure: US Standard Atmosphere 1976 (0-60 km).
* Water vapour: ITU-R P.835 reference profile, rho = 7.5 exp(-z/2 km) g/m^3,
  floored at 4 ppmv (stratospheric mixing ratio). Column ~1.5 g/cm^2.
* Ozone: Gaussian-shaped stratospheric layer (peak ~8 ppmv near 33 km) on a
  0.03 ppmv tropospheric background, scaled to a total column of O3_DU.
* Well-mixed gases: constant volume mixing ratios (present-day values).
"""
import numpy as np

K_B = 1.380649e-23          # J/K
N_A = 6.02214076e23
M_H2O = 18.015               # g/mol
DOBSON = 2.6867e16           # molecules/cm^2 per DU

O3_DU = 300.0
MIXED_VMR = {"CO2": 420e-6, "CH4": 1.9e-6, "N2O": 0.33e-6, "CO": 0.10e-6, "O2": 0.2095}

# US Standard Atmosphere 1976 layers: base altitude (km), lapse rate (K/km)
_USSA = [(0, -6.5), (11, 0.0), (20, 1.0), (32, 2.8), (47, 0.0), (51, -2.8), (71, -2.0)]
_G0, _M_AIR, _R = 9.80665, 0.0289644, 8.3144598

# Layer boundaries (km). Thin near the surface where H2O lives.
LAYER_EDGES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 21,
                        25, 30, 35, 40, 50, 60], dtype=float)


def temperature_pressure(z_km):
    """US Std 1976 temperature (K) and pressure (hPa) at geometric-ish altitude z (km)."""
    z = np.atleast_1d(np.asarray(z_km, dtype=float))
    T = np.empty_like(z)
    P = np.empty_like(z)
    Tb, Pb = 288.15, 1013.25
    bases = []
    for i, (hb, L) in enumerate(_USSA):
        bases.append((hb, L, Tb, Pb))
        if i + 1 < len(_USSA):
            dh = _USSA[i + 1][0] - hb
            Tn = Tb + L * dh
            if L == 0:
                Pn = Pb * np.exp(-_G0 * _M_AIR * dh * 1e3 / (_R * Tb))
            else:
                Pn = Pb * (Tn / Tb) ** (-_G0 * _M_AIR / (_R * L * 1e-3))
            Tb, Pb = Tn, Pn
    for j, zz in enumerate(z):
        hb, L, Tb, Pb = [b for b in bases if b[0] <= zz][-1]
        dh = zz - hb
        T[j] = Tb + L * dh
        if L == 0:
            P[j] = Pb * np.exp(-_G0 * _M_AIR * dh * 1e3 / (_R * Tb))
        else:
            P[j] = Pb * (T[j] / Tb) ** (-_G0 * _M_AIR / (_R * L * 1e-3))
    return T, P


def number_density(P_hPa, T):
    """Total air number density (molecules/cm^3)."""
    return P_hPa * 100.0 / (K_B * T) * 1e-6


def h2o_vmr(z_km, T, P_hPa):
    rho = 7.5 * np.exp(-np.asarray(z_km) / 2.0)                  # g/m^3
    n_h2o = rho / M_H2O * N_A * 1e-6                             # molecules/cm^3
    vmr = n_h2o / number_density(P_hPa, T)
    return np.maximum(vmr, 4e-6)


def _o3_shape(z_km):
    z = np.asarray(z_km)
    return 0.03e-6 + 8.0e-6 * np.exp(-0.5 * ((z - 33.0) / 7.5) ** 2)


def profile(z_km):
    """Return dict of T, P (hPa), and vmr of each species at altitudes z_km."""
    T, P = temperature_pressure(z_km)
    out = {"z": np.atleast_1d(z_km), "T": T, "P": P,
           "H2O": h2o_vmr(z_km, T, P), "O3": _o3_shape(z_km) * _o3_scale()}
    for k, v in MIXED_VMR.items():
        out[k] = np.full_like(T, v)
    return out


_O3_SCALE = None


def _o3_scale():
    global _O3_SCALE
    if _O3_SCALE is None:
        z = np.linspace(0, 60, 6001)
        T, P = temperature_pressure(z)
        col = np.trapezoid(_o3_shape(z) * number_density(P, T), z * 1e5)
        _O3_SCALE = O3_DU * DOBSON / col
    return _O3_SCALE


def layers(edges=LAYER_EDGES, nsub=50):
    """Homogeneous layers for line-by-line work.

    Each layer gets column amounts (molecules/cm^2) per species and
    Curtis-Godson (column-weighted) mean pressure and temperature.
    Returns a list of dicts.
    """
    out = []
    for z0, z1 in zip(edges[:-1], edges[1:]):
        z = np.linspace(z0, z1, nsub)
        p = profile(z)
        n_air = number_density(p["P"], p["T"])
        dz = z * 1e5
        air_col = np.trapezoid(n_air, dz)
        lay = {"z0": z0, "z1": z1,
               "P": np.trapezoid(n_air * p["P"], dz) / air_col,       # hPa
               "T": np.trapezoid(n_air * p["T"], dz) / air_col,
               "air": air_col, "col": {}}
        for sp in ["H2O", "O3", *MIXED_VMR]:
            lay["col"][sp] = np.trapezoid(n_air * p[sp], dz)
        lay["vmr_h2o"] = lay["col"]["H2O"] / air_col
        out.append(lay)
    return out


def total_column(species):
    return sum(l["col"][species] for l in layers())
