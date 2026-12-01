"""Water-vapour continuum (self + foreign), Roberts et al. (1976) parameterisation.

C_s(nu, 296 K) = a + b exp(-beta nu)   [cm^2 molecule^-1 atm^-1]
tau = sum_layers C_s(nu, T) * (e + gamma_f * p_dry) * N_h2o
with C_s(T) = C_s(296) exp(T0 (1/T - 1/296)), T0 = 1800 K, gamma_f = 0.002.

This is a simple but standard representation of the window-region continuum;
it is applied from 3 um longward (the HITRAN lines are cut at 50 half-widths).
"""
import numpy as np
from . import atmosphere

_A, _B, _BETA = 1.25e-22, 1.67e-19, 7.87e-3
_T0, _GF = 1800.0, 0.002


def h2o_continuum_tau(nu_cm):
    nu = np.asarray(nu_cm, dtype=float)
    cs296 = _A + _B * np.exp(-_BETA * nu)
    tau = np.zeros_like(nu)
    for lay in atmosphere.layers():
        p_atm = lay["P"] / 1013.25
        e = lay["vmr_h2o"] * p_atm
        cs = cs296 * np.exp(_T0 * (1 / lay["T"] - 1 / 296.0))
        tau += cs * (e + _GF * (p_atm - e)) * lay["col"]["H2O"]
    # taper off at short wavelength (continuum is tiny in the NIR windows)
    return tau * (1 / (1 + np.exp((nu - 3300.0) / 150.0)))
