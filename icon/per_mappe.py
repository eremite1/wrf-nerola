#!/usr/bin/env python3
"""Converte l'uscita di ICON-LAM (icon_lazio_*.nc, griglia regolare lat-lon) nel formato dei risultati del WRF
(d01_b1.npz), cosi' le mappe del sito si disegnano con lo stesso programma del WRF (mappe.py --modello ICON-LAM).
  per_mappe.py icon_lazio_XXXX.nc CARTELLA_USCITE
"""
import os
import sys

import numpy as np
import netCDF4 as nc


def campo(d, *nomi):
    for n in nomi:
        if n in d.variables:
            return np.squeeze(np.asarray(d.variables[n][:], dtype="float64"))
    return None


d = nc.Dataset(sys.argv[1])
os.makedirs(sys.argv[2], exist_ok=True)
lat = np.asarray(d.variables["lat"][:], dtype="float64")
lon = np.asarray(d.variables["lon"][:], dtype="float64")
tv = d.variables["time"]
tempi = nc.num2date(tv[:], tv.units, getattr(tv, "calendar", "standard"))
LO, LA = np.meshgrid(lon, lat)
T2 = campo(d, "t_2m", "T_2M")
nt = T2.shape[0]
ter = campo(d, "topography_c", "HSURF")
if ter is None:
    ter = np.zeros(LA.shape)
ter = ter if ter.ndim == 2 else ter[0]
fl = campo(d, "fr_land", "FR_LAND")
fl = (ter > 0.5).astype(float) if fl is None else (fl if fl.ndim == 2 else fl[0])
mslp = campo(d, "pres_msl", "PMSL")
psfc = mslp * np.exp(-9.80665 * ter[None] / (287.05 * (T2 + 0.0065 * ter[None] / 2)))
td = campo(d, "td_2m", "TD_2M") - 273.15
e = 6.112 * np.exp(17.67 * td / (td + 243.5)) * 100.0
q2 = 0.622 * e / (psfc - 0.378 * e)
pr = np.nan_to_num(campo(d, "tot_prec", "TOT_PREC"))
out = {
    "tempi": np.array([t.strftime("%Y-%m-%d_%H:%M:%S") for t in tempi]),
    "lat": LA.astype("float32"), "lon": LO.astype("float32"), "hgt": ter.astype("float32"),
    "landmask": (fl > 0.5).astype("float32"),
    "T2": T2.astype("float32"), "Q2": q2.astype("float32"),
    "U10": campo(d, "u_10m", "U_10M").astype("float32"), "V10": campo(d, "v_10m", "V_10M").astype("float32"),
    "PSFC": psfc.astype("float32"), "RAINNC": pr.astype("float32"), "RAINC": np.zeros_like(pr, dtype="float32"),
}
nuv = campo(d, "clct", "CLCT")
if nuv is not None:
    out["NUVT"] = nuv.astype("float32")
np.savez_compressed(os.path.join(sys.argv[2], "d01_b1.npz"), **out)
print("istanti:", nt, out["tempi"][0], out["tempi"][-1], "griglia", LA.shape, "quota max", float(ter.max()))
