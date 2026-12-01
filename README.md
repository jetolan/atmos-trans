# Atmospheric transmission: ultraviolet to radio

A physics-based version of the classic
[Atmospheric Transmission figure](https://commons.wikimedia.org/wiki/File:Atmospheric_Transmission.png),
extended from 0.1 µm all the way out to 100 m, so it covers the optical and infrared windows,
the opaque far-IR, the mm-wave windows, the radio window and the ionospheric cutoff.

![Atmospheric transmission, UV to radio](transmission.png)

A dark grey version is in [`transmission_dark.png`](transmission_dark.png).

The figure has three parts:

- **Top panel:** normalised blackbody spectra. It shows the Sun at 5525 K (70% transmitted) and
  Earth at 210–310 K (16–28% transmitted), with the transmitted part filled in.
- **Middle panel:** zenith transmission from sea level, plotted against wavelength, with frequency
  on the top axis.
- **Lower strips:** absorption by each component on its own: H₂O, CO₂, O₂, O₃, CH₄, N₂O, CO,
  Rayleigh/aerosol scattering and the ionosphere.

## Quick start

```bash
conda env create -f environment.yml
conda run -n atmos_trans python make_figure.py
```

This writes `transmission.png`/`.svg` and `transmission_dark.png`/`.svg`.

The computed spectrum is cached in `data/spectrum.npz`, so re-rendering takes a few seconds.

To recompute from scratch, run `python make_figure.py --recompute`. The first time, this downloads
about 40 MB of HITRAN line lists. The line-by-line calculation then takes roughly 10 minutes on a
multi-core laptop.

To check the result against well-known values (transmission at 550 nm, the 8–13 µm window,
60/183 GHz attenuation and so on), run `python check_values.py`. It also writes
`overlap_check.png`, which compares HITRAN and ITU-R P.676 around 1 THz.

## Physics

Conditions are sea level, looking straight up (zenith), in a US Standard Atmosphere with:

- 1.5 g/cm² of water vapour
- 300 DU of ozone
- 420 ppm CO₂

Total transmission is T(λ) = exp(−Σ τᵢ). Each optical depth τᵢ comes from the model for its regime:

| Regime | Model |
|---|---|
| < 0.2 µm | O₂ Schumann–Runge absorption, treated as opaque |
| UV–visible | Rayleigh scattering (Bodhaine et al. 1999), Ångström aerosol (τ₅₅₀ = 0.1), O₃ Hartley/Huggins/Chappuis cross-sections |
| 0.3 µm – 300 µm (> 1 THz) | HITRAN line-by-line (via [HAPI](https://hitran.org/hapi/)) for H₂O, CO₂, O₃, N₂O, CO, CH₄, O₂; Voigt profiles through 20 layers from 0 to 60 km; H₂O continuum (Roberts et al. 1976) |
| 300 µm – 30 cm (1 GHz – 1 THz) | ITU-R P.676 gaseous attenuation (via [`itur`](https://github.com/inigodelportillo/ITU-Rpy)), integrated through the same atmosphere |
| > 30 cm | Ionospheric reflection below foF2 ≈ 10 MHz (3–15 MHz day/night range shaded), plus D-layer absorption |

The HITRAN and P.676 results are blended across 0.8–1.2 THz. This region is fully opaque at sea
level, so the blend doesn't change the curve.

## Layout

```
make_figure.py        plotting (light + dark themes)
check_values.py       sanity checks + HITRAN/P.676 overlap plot
environment.yml       conda env "atmos_trans"
atmtrans/
  atmosphere.py       layered standard atmosphere (T, P, gas columns)
  hitran_fetch.py     HITRAN download and .npz cache
  hitran_lbl.py       chunked, parallel line-by-line transmission
  continuum.py        H2O continuum
  uv.py               Rayleigh, aerosol, O3 and O2 UV
  radio.py            ITU-R P.676
  ionosphere.py       foF2 cutoff
  combine.py          common log-wavelength grid; stitches the regimes together
data/                 cached results (HITRAN line lists are git-ignored)
```

## Limitations

- **H₂O continuum.** It uses a simple parameterisation rather than MT_CKD, so the depth of the
  8–13 µm window is approximate.
- **UV ozone cross-sections.** These are a compiled table, not temperature-dependent laboratory data.
- **Collision-induced absorption is not included.** This covers N₂–N₂ (4.3 µm and the far-IR) and
  O₂–O₂ (1.27 µm, 1.06 µm and visible bands).
- **Ionosphere.** It is a smooth step at a single fixed foF2, not a full ionospheric model.
- **Line wings.** Lines are cut off at 50 Voigt half-widths.

## References

- Gordon, I. E. et al. (2022). The HITRAN2020 molecular spectroscopic database. *JQSRT* 277, 107949.
- Kochanov, R. V. et al. (2016). HITRAN Application Programming Interface (HAPI). *JQSRT* 177, 15–30.
- ITU-R P.676: Attenuation by atmospheric gases and related effects.
- ITU-R P.835: Reference standard atmospheres.
- Bodhaine, B. A. et al. (1999). On Rayleigh optical depth calculations. *J. Atmos. Ocean. Tech.* 16, 1854–1861.
- Roberts, R. E., Selby, J. E. A. & Biberman, L. M. (1976). Infrared continuum absorption by atmospheric water vapor in the 8–12 µm window. *Appl. Opt.* 15, 2085–2090.
