"""Download HITRAN line lists via HAPI and cache them as compact .npz files."""
import os
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
NU_MIN, NU_MAX = 20.0, 34000.0          # cm^-1  (500 um .. 0.294 um)

# HITRAN molecule id and global isotopologue ids
SPECIES = {
    "H2O": (1, [1, 2, 3, 4]),
    "CO2": (2, [7, 8, 9, 10]),
    "O3":  (3, [16, 17, 18]),
    "N2O": (4, [21, 22, 23]),
    "CO":  (5, [26, 27]),
    "CH4": (6, [32, 33, 34]),
    "O2":  (7, [36, 37, 38]),
}
FIELDS = ["nu", "sw", "gamma_air", "gamma_self", "elower", "n_air", "delta_air", "local_iso_id"]


def cache_path(species):
    return os.path.join(DATA_DIR, f"lines_{species}.npz")


def load_lines(species):
    path = cache_path(species)
    if not os.path.exists(path):
        fetch(species)
    d = np.load(path)
    return {k: d[k] for k in d.files}


def fetch(species):
    import hapi
    os.makedirs(DATA_DIR, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(DATA_DIR)
    try:
        hapi.db_begin(".")
        _, isos = SPECIES[species]
        hapi.fetch_by_ids(species, isos, NU_MIN, NU_MAX)
        cols = {f: np.asarray(hapi.getColumn(species, f)) for f in FIELDS}
    finally:
        os.chdir(cwd)
    order = np.argsort(cols["nu"])
    cols = {k: v[order] for k, v in cols.items()}
    np.savez_compressed(cache_path(species), **cols)
    # drop the bulky HAPI text table now that we have the npz
    for ext in (".data", ".header"):
        p = os.path.join(DATA_DIR, species + ext)
        if os.path.exists(p):
            os.remove(p)


if __name__ == "__main__":
    for sp in SPECIES:
        if not os.path.exists(cache_path(sp)):
            print("fetching", sp, flush=True)
            fetch(sp)
        print(sp, len(np.load(cache_path(sp))["nu"]), "lines", flush=True)
