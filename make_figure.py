#!/usr/bin/env python
"""Atmospheric zenith transmission, 0.1 um to 100 m (UV to HF radio).

Usage:  conda run -n atmos_trans python make_figure.py [--recompute] [--out transmission]
Writes <out>.png/.svg (light) and <out>_dark.png/.svg (dark grey).
"""
import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

from atmtrans import combine
from atmtrans.ionosphere import FOF2_RANGE_MHZ

C = 2.99792458e8

# reference palette (light)
THEMES = {
    "light": dict(SURFACE="#fcfcfb", INK="#0b0b0b", INK2="#52514e", GRID="#e4e3df",
                  BAND1="#efeeea", BAND2="#e4e3df",
                  MAIN="#2a78d6", ABS="#eb6834", SUN="#e34948", EARTH="#6250d6"),
    "dark": dict(SURFACE="#1a1a19", INK="#f0efec", INK2="#c3c2b7", GRID="#333331",
                 BAND1="#262624", BAND2="#30302e",
                 MAIN="#3987e5", ABS="#d95926", SUN="#e66767", EARTH="#9085e9"),
}
# MAIN: transmission; ABS: per-component absorption strips (one hue, label carries identity);
# SUN / EARTH: solar and terrestrial blackbodies.


def set_theme(name):
    globals().update(THEMES[name])


set_theme("light")

STRIPS = [("H2O", "Water vapour  H$_2$O"), ("CO2", "Carbon dioxide  CO$_2$"),
          ("O2", "Oxygen  O$_2$"), ("O3", "Ozone  O$_3$"), ("CH4", "Methane  CH$_4$"),
          ("N2O", "Nitrous oxide  N$_2$O"), ("CO", "Carbon monoxide  CO"),
          ("Scattering", "Rayleigh + aerosol scattering"), ("Ionosphere", "Ionosphere (reflection)")]

LAM_TICKS = [(0.1, "100 nm"), (1, "1 µm"), (10, "10 µm"), (100, "100 µm"), (1e3, "1 mm"),
             (1e4, "1 cm"), (1e5, "10 cm"), (1e6, "1 m"), (1e7, "10 m"), (1e8, "100 m")]
F_TICKS = [(1e15, "1 PHz"), (1e14, "100 THz"), (1e13, "10 THz"), (1e12, "1 THz"),
           (1e11, "100 GHz"), (1e10, "10 GHz"), (1e9, "1 GHz"), (1e8, "100 MHz"),
           (1e7, "10 MHz"), (3e6, "3 MHz")]

BANDS = [  # (lam_lo_um, lam_hi_um, label)
    (0.1, 0.4, "UV"), (0.4, 0.7, ""), (0.7, 5, "Near IR"), (5, 30, "Mid IR"),
    (30, 300, "Far IR"), (300, 1e4, "Sub-mm / mm"), (1e4, 1e6, "Microwave"), (1e6, 1e8, "Radio"),
]

ANNOT = [  # (lam_um, y, text, ha)
    (0.55, 1.03, "Optical\nwindow", "center"),
    (0.26, 0.10, "O$_3$", "center"),
    (2.7, 0.10, "H$_2$O\nCO$_2$", "center"),
    (6.3, 0.10, "H$_2$O", "center"),
    (11.0, 1.03, "8–13 µm\nwindow", "center"),
    (15.0, 0.10, "CO$_2$", "center"),
    (60.0, 0.10, "H$_2$O rotation\n(opaque)", "center"),
    (C / 60e9 * 1e6, 0.10, "O$_2$\n60 GHz", "center"),
    (C / 183.3e9 * 1e6, 0.10, "H$_2$O\n183 GHz", "center"),
    (C / 118.75e9 * 1e6, 0.30, "O$_2$\n119 GHz", "center"),
    (C / 22.235e9 * 1e6, 0.76, "H$_2$O\n22 GHz", "center"),
    (3e5, 1.03, "Radio window", "center"),
    (3e7, 0.10, "Ionospheric\nreflection", "center"),
]


def style_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.1, 1e8)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelcolor=INK2, width=0.6)


H_PLANCK, K_BOLTZ = 6.62607015e-34, 1.380649e-23
T_SUN = 5525.0                      # K, as in the Wikimedia figure
T_EARTH = (210.0, 260.0, 310.0)     # K


def lam_b_lam(lam_um, T):
    """lambda * B_lambda (per unit ln-lambda), unnormalised."""
    lam = lam_um * 1e-6
    x = np.clip(H_PLANCK * C / (lam * K_BOLTZ * T), None, 700)
    return lam ** -4 / np.expm1(x)


def transmitted_fraction(lam_um, edges_um, trans, T):
    """Fraction of blackbody power (integrated over lambda) passing the zenith path."""
    dlam = np.diff(edges_um)
    w = lam_b_lam(lam_um, T) / lam_um * dlam          # B_lambda d(lambda)
    return np.sum(w * trans) / np.sum(w)


def blackbody_panel(ax, spec):
    lam, trans = spec["lam_um"], spec["total"]
    edges = spec["lam_edges_um"]
    style_axis(ax)
    ax.set_ylim(0, 1.18)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)

    # Sun
    b = lam_b_lam(lam, T_SUN)
    b /= b.max()
    ax.fill_between(lam, 0, b * trans, color=SUN, alpha=0.8, lw=0)
    ax.plot(lam, b, color=SUN, lw=1.4)
    f_sun = transmitted_fraction(lam, edges, trans, T_SUN)
    ax.text(0.5, 1.04, f"Downgoing solar radiation\n{T_SUN:.0f} K blackbody, "
            f"{100 * f_sun:.0f}% transmitted", ha="center", va="bottom", fontsize=11, color=INK)

    # Earth: 210 / 260 / 310 K, each normalised to its own peak
    fr = []
    for T in T_EARTH:
        b = lam_b_lam(lam, T)
        b /= b.max()
        fr.append(transmitted_fraction(lam, edges, trans, T))
        if T == 260.0:
            ax.fill_between(lam, 0, b * trans, color=EARTH, alpha=0.8, lw=0)
            ax.plot(lam, b, color=EARTH, lw=1.4)
        else:
            ax.plot(lam, b, color=EARTH, lw=1.0, ls=(0, (4, 2)))
            pk = lam[np.argmax(b)]
            ax.text(pk, 1.01, f"{T:.0f} K", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.text(60, 0.80, f"Upgoing thermal radiation\n{T_EARTH[0]:.0f}–{T_EARTH[-1]:.0f} K blackbodies, "
            f"{100 * min(fr):.0f}–{100 * max(fr):.0f}% transmitted",
            ha="left", va="center", fontsize=11, color=INK)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=SUN, lw=1.4, label=f"Sun ({T_SUN:.0f} K)"),
               Line2D([], [], color=EARTH, lw=1.4, label="Earth (260 K; dashed 210 / 310 K)"),
               Patch(color=INK2, alpha=0.5, lw=0, label="Filled: part transmitted through the atmosphere")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.62, 0.6), frameon=False,
              fontsize=10, labelcolor=INK)
    ax.set_ylabel("Spectral intensity\n(λB$_λ$, normalised)", color=INK)
    return f_sun, fr


def make(spec, out):
    lam = spec["lam_um"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    n = len(STRIPS)
    W, H = 26.0, 16.0
    left = 2.9 / W
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    gs = fig.add_gridspec(3 + n, 1, height_ratios=[3.2, 0.35, 5.0] + [0.42] * n, hspace=0.12,
                          left=left, right=1 - 0.5 / W, top=1 - 2.0 / H, bottom=0.7 / H)

    # --- blackbody panel (top) carries the frequency axis
    axs = fig.add_subplot(gs[0])
    f_sun, f_earth = blackbody_panel(axs, spec)
    plt.setp(axs.get_xticklabels(), visible=False)
    top = axs.secondary_xaxis("top", functions=(lambda l: C / (np.maximum(l, 1e-30) * 1e-6),
                                               lambda f: C / (np.maximum(f, 1e-30)) * 1e6))
    top.set_xticks([f for f, _ in F_TICKS])
    top.set_xticklabels([s for _, s in F_TICKS])
    top.tick_params(colors=INK2, labelcolor=INK2, width=0.6)
    top.spines["top"].set_color(INK2)
    top.set_xlabel("Frequency", color=INK)
    top.set_xticks([], minor=True)

    # --- band ribbon
    axb = fig.add_subplot(gs[1], sharex=axs)
    style_axis(axb)
    axb.set_ylim(0, 1)
    axb.axis("off")
    for i, (lo, hi, lab) in enumerate(BANDS):
        shade = BAND1 if i % 2 == 0 else BAND2
        axb.axvspan(lo, hi, color=shade, lw=0)
        if lab:
            axb.text(np.sqrt(lo * hi), 0.5, lab, ha="center", va="center", color=INK, fontsize=11)
    vl = np.logspace(np.log10(0.4), np.log10(0.7), 200)
    hue = np.interp(np.log(vl), np.log([0.4, 0.7]), [0.78, 0.0])
    for j in range(len(vl) - 1):
        axb.axvspan(vl[j], vl[j + 1], color=hsv_to_rgb([hue[j], 0.85, 0.95]), lw=0)

    # --- main transmission panel
    ax = fig.add_subplot(gs[2], sharex=axs)
    style_axis(ax)
    ax.fill_between(lam, 0, spec["total"] * 100, color=MAIN, alpha=0.85, lw=0)
    ax.plot(lam, spec["total"] * 100, color=MAIN, lw=0.3)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Zenith transmission (%)", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    f_lo, f_hi = FOF2_RANGE_MHZ
    ax.axvspan(C / (f_hi * 1e6) * 1e6, C / (f_lo * 1e6) * 1e6, color=INK2, alpha=0.08, lw=0)
    for x, y, t, ha in ANNOT:
        ax.text(x, y * 100, t, ha=ha, va="bottom", fontsize=10, color=INK, linespacing=1.0)
    plt.setp(ax.get_xticklabels(), visible=False)

    # --- per-component absorption strips
    for i, (key, label) in enumerate(STRIPS):
        a = fig.add_subplot(gs[3 + i], sharex=axs)
        style_axis(a)
        absn = 1 - spec[f"comp_{key}"]
        a.fill_between(lam, 0, absn, color=ABS, alpha=0.9, lw=0)
        a.set_ylim(0, 1.05)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.text(-0.006, 0.45, label, transform=a.transAxes, ha="right", va="center", color=INK, fontsize=10.5)
        if i < n - 1:
            plt.setp(a.get_xticklabels(), visible=False)
            a.tick_params(axis="x", length=0, which="both")
        else:
            a.set_xticks([l for l, _ in LAM_TICKS])
            a.set_xticklabels([s for _, s in LAM_TICKS])
            a.set_xlabel("Wavelength", color=INK)

    fig.suptitle("Atmospheric transmission from the ultraviolet to radio", x=left, ha="left",
                 y=1 - 0.25 / H, va="top", fontsize=20, color=INK, fontweight="bold")
    fig.text(left, 1 - 0.65 / H,
             "Sea level, zenith, US Standard Atmosphere (1.5 g/cm² water vapour, 300 DU ozone, 420 ppm CO₂).\n"
             "Models: HITRAN line-by-line + H₂O continuum (> 1 THz), Rayleigh/aerosol/O₃ cross-sections (UV–visible),\n"
             "ITU-R P.676 (< 1 THz), ionospheric cutoff at foF2 = 10 MHz (grey band: 3–15 MHz day/night range).\n"
             "Lower panels: absorption (0–100%) by each component on its own.",
             fontsize=11, color=INK2, ha="left", va="top", linespacing=1.4)
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=300 if ext == "png" else None, facecolor=SURFACE)
    print(f"wrote {out}.png, {out}.svg")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--out", default="transmission")
    args = p.parse_args()
    spec = combine.build(recompute=args.recompute)
    for theme, suffix in (("light", ""), ("dark", "_dark")):
        set_theme(theme)
        make(spec, args.out + suffix)
