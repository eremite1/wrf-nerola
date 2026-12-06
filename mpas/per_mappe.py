#!/usr/bin/env python3
"""Converte mpas_tutto.npz (uscita di su_griglia.py) nel formato dei risultati del WRF (d01_b1.npz), cosi' le mappe
del sito si disegnano con lo stesso programma del WRF (mappe.py --modello MPAS).
  per_mappe.py mpas_tutto.npz CARTELLA_USCITE
"""
import os
import sys

import numpy as np

z = np.load(sys.argv[1])
os.makedirs(sys.argv[2], exist_ok=True)
LO, LA = np.meshgrid(z["lon"], z["lat"])
ter = np.nan_to_num(z["ter"])
T2 = z["T2"]
mslp = z["MSLP"] * 100.0
psfc = mslp * np.exp(-9.80665 * ter[None] / (287.05 * (T2 + 0.0065 * ter[None] / 2)))
out = {
    "tempi": np.array([t.replace("T", "_") + ":00" for t in z["tempi"]]),
    "lat": LA.astype("float32"), "lon": LO.astype("float32"), "hgt": ter.astype("float32"),
    "landmask": (ter > 0.5).astype("float32"),
    "T2": T2, "Q2": z["Q2"], "U10": z["U10"], "V10": z["V10"], "PSFC": psfc.astype("float32"),
    "RAINNC": np.nan_to_num(z["PIOGGIA"]).astype("float32"), "RAINC": np.zeros_like(z["PIOGGIA"], dtype="float32"),
}
for k in z.files:                     # campi in piu' (alta quota, radiazione, nuvole per strati, CAPE...)
    if k.startswith("X_"):
        out[k[2:]] = z[k].astype("float32")
if all(f"U{h}" in out for h in (850, 700, 500)):
    out["USTEER"] = (out["U850"] + out["U700"] + out["U500"]) / 3
    out["VSTEER"] = (out["V850"] + out["V700"] + out["V500"]) / 3
if np.isfinite(z["NUVOLE"]).any():
    out["NUVT"] = (100 * z["NUVOLE"]).astype("float32")
np.savez_compressed(os.path.join(sys.argv[2], "d01_b1.npz"), **out)
print("istanti:", len(out["tempi"]), out["tempi"][0], out["tempi"][-1], "griglia", LA.shape)
