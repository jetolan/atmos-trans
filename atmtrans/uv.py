"""Smooth short-wavelength extinction: Rayleigh, aerosol, ozone UV/visible, O2 Schumann-Runge.

All functions take wavelength in micrometres and return zenith optical depth.
"""
import numpy as np
from .atmosphere import O3_DU, DOBSON


def rayleigh_tau(lam_um):
    """Bodhaine et al. (1999) eq. 30, sea level, 1013.25 hPa."""
    l = np.asarray(lam_um, dtype=float)
    l2 = l ** 2
    tau = 0.0021520 * (1.0455996 - 341.29061 / l2 - 0.90230850 * l2) / \
        (1 + 0.0027059889 / l2 - 85.968563 * l2)
    return np.where(l < 0.17, rayleigh_tau_safe(l), tau)


def rayleigh_tau_safe(l):
    # Fit diverges below ~0.17 um; use lambda^-4.08 scaling from 0.2 um there.
    return 0.0021520 * (1.0455996 - 341.29061 / 0.04 - 0.90230850 * 0.04) / \
        (1 + 0.0027059889 / 0.04 - 85.968563 * 0.04) * (l / 0.2) ** -4.08


def aerosol_tau(lam_um, tau550=0.1, angstrom=1.3):
    """Clean continental aerosol, Angstrom law, tapered to zero beyond ~20 um."""
    l = np.asarray(lam_um, dtype=float)
    return tau550 * (l / 0.55) ** -angstrom * np.exp(-(l / 20.0) ** 2)


# Approximate room-temperature O3 absorption cross-sections (cm^2/molecule),
# compiled from Molina & Molina (1986) / Serdyuchenko et al. (2014) values.
# Hartley (200-310 nm), Huggins (310-360 nm), Wulf minimum, Chappuis (400-1000 nm).
_O3_XS = np.array([
    (0.185, 6.0e-19), (0.200, 3.2e-19), (0.210, 6.0e-19), (0.220, 1.8e-18),
    (0.230, 4.6e-18), (0.240, 8.3e-18), (0.250, 1.08e-17), (0.255, 1.14e-17),
    (0.260, 1.07e-17), (0.270, 7.6e-18), (0.280, 3.9e-18), (0.290, 1.5e-18),
    (0.300, 3.6e-19), (0.310, 1.0e-19), (0.320, 3.0e-20), (0.330, 8.5e-21),
    (0.340, 2.2e-21), (0.350, 6.0e-22), (0.360, 1.5e-22), (0.375, 3.5e-23),
    (0.400, 1.5e-23), (0.425, 9.0e-23), (0.450, 3.0e-22), (0.500, 1.6e-21),
    (0.550, 3.3e-21), (0.575, 4.6e-21), (0.600, 5.1e-21), (0.625, 4.2e-21),
    (0.650, 2.6e-21), (0.700, 9.0e-22), (0.750, 5.0e-22), (0.800, 3.0e-22),
    (0.900, 1.0e-22), (1.000, 4.0e-23), (1.100, 1.0e-24),
])


def o3_uv_tau(lam_um, du=O3_DU):
    l = np.asarray(lam_um, dtype=float)
    logxs = np.interp(l, _O3_XS[:, 0], np.log(_O3_XS[:, 1]), left=np.log(6e-19), right=-np.inf)
    return np.exp(logxs) * du * DOBSON


def o2_uv_tau(lam_um):
    """O2 Schumann-Runge bands/continuum and Herzberg continuum: opaque below ~0.2 um."""
    l = np.asarray(lam_um, dtype=float)
    return 50.0 / (1 + np.exp((l - 0.195) / 0.003))
