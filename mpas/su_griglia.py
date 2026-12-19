#!/usr/bin/env python3
"""Porta l'uscita di MPAS (esagoni) su una griglia regolare in latitudine e longitudine e fa una prima mappa di prova.

  su_griglia.py CARTELLA_DIAG STATIC USCITA
Scrive USCITA/mpas_tutto.npz (tempi, lat, lon, T2, PIOGGIA cumulata, U10, V10, MSLP...) e USCITA/prova_*.png
"""
import glob
import os
import sys

import netCDF4
import numpy as np
from scipy.spatial import cKDTree

cart, static, usc = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(usc, exist_ok=True)
s = netCDF4.Dataset(static)
la = np.degrees(s["latCell"][:])
lo = np.degrees(s["lonCell"][:])
lo = np.where(lo > 180, lo - 360, lo)
ter = s["ter"][:]
# griglia regolare a 0,027 gradi (circa 3 km), solo dentro il cerchio del dominio
glat = np.arange(la.min(), la.max(), 0.027)
glon = np.arange(lo.min(), lo.max(), 0.036)
GLO, GLA = np.meshgrid(glon, glat)
xyz = lambda a, b: np.column_stack([np.cos(np.radians(a)) * np.cos(np.radians(b)), np.cos(np.radians(a)) * np.sin(np.radians(b)), np.sin(np.radians(a))])
albero = cKDTree(xyz(la, lo))
dist, idx = albero.query(xyz(GLA.ravel(), GLO.ravel()), k=3)
peso = 1 / np.maximum(dist, 1e-9)
peso /= peso.sum(1, keepdims=True)
fuori = dist[:, 0] * 6371 > 4.5          # oltre il bordo del cerchio
# fascia di bordo: negli ultimi ~7 anelli di celle MPAS e' "forzato" dal modello esterno (zona di rilassamento) e fa
# precipitazioni finte (l'anello di pioggia sul bordo). La togliamo: bdyMaskCell > 0 se c'e', altrimenti gli ultimi 35 km.
if "bdyMaskCell" in s.variables:
    bordo_cella = np.asarray(s["bdyMaskCell"][:]) > 0
    fuori |= bordo_cella[idx[:, 0]]
else:
    c = xyz(la, lo).mean(0); c /= np.linalg.norm(c)
    ang = lambda P: np.degrees(np.arccos(np.clip(P @ c, -1, 1))) * 111.2
    R = ang(xyz(la, lo)).max()
    fuori |= ang(xyz(GLA.ravel(), GLO.ravel())) > R - 35.0
def regolare(v):
    r = (v[idx] * peso).sum(1)
    r[fuori] = np.nan
    return r.reshape(GLA.shape).astype("float32")

# altri campi della diagnostica di MPAS, con il nome e le unita' del WRF (se mancano si saltano)
EXTRA = {"T850": ("temperature_850hPa", 1, -273.15), "T500": ("temperature_500hPa", 1, -273.15),
         "Z500": ("height_500hPa", 0.1, 0), "RH700": ("relhum_700hPa", 1, 0), "W700": ("w_700hPa", 1, 0),
         "U850": ("uzonal_850hPa", 1, 0), "V850": ("umeridional_850hPa", 1, 0), "U700": ("uzonal_700hPa", 1, 0),
         "V700": ("umeridional_700hPa", 1, 0), "U500": ("uzonal_500hPa", 1, 0), "V500": ("umeridional_500hPa", 1, 0),
         "CAPE": ("cape", 1, 0), "SWDOWN": ("swdnb", 1, 0), "GLW": ("lwdnb", 1, 0), "TSK": ("skintemp", 1, 0),
         "NUVB": ("cldfrac_low_UPP", 100, 0), "NUVM": ("cldfrac_mid_UPP", 100, 0), "NUVA": ("cldfrac_high_UPP", 100, 0),
         "SNOWNC": ("snownc", 1, 0)}
extra = {k: [] for k in EXTRA}
file = sorted(glob.glob(os.path.join(cart, "diag.*.nc")))
tempi, campi = [], {k: [] for k in ("T2", "Q2", "U10", "V10", "MSLP", "PIOGGIA", "NUVOLE", "RAFFICA")}
for f in file:
    d = netCDF4.Dataset(f)
    t = "".join(c.decode() for c in d["xtime"][0]).strip()
    tempi.append(t.replace("_", "T")[:16])
    v = d.variables
    campi["T2"].append(regolare(v["t2m"][0]))
    campi["Q2"].append(regolare(v["q2"][0]))
    campi["U10"].append(regolare(v["u10"][0]))
    campi["V10"].append(regolare(v["v10"][0]))
    campi["MSLP"].append(regolare(v["mslp"][0] / 100))
    campi["PIOGGIA"].append(regolare(v["rainnc"][0] + (v["rainc"][0] if "rainc" in v else 0)))
    campi["NUVOLE"].append(regolare(v["cldfrac_tot_UPP"][0]) if "cldfrac_tot_UPP" in v else np.full(GLA.shape, np.nan, "float32"))
    campi["RAFFICA"].append(np.full(GLA.shape, np.nan, "float32"))
    for k, (nome, scala, somma) in EXTRA.items():
        extra[k].append(regolare(np.asarray(v[nome][0]) * scala + somma) if nome in v else None)
    d.close()
np.savez_compressed(os.path.join(usc, "mpas_tutto.npz"), tempi=np.array(tempi), lat=glat, lon=glon, ter=regolare(ter),
                    **{k: np.stack(v) for k, v in campi.items()},
                    **{"X_" + k: np.stack(v) for k, v in extra.items() if v and all(x is not None for x in v)})
print("campi in piu':", [k for k, v in extra.items() if v and all(x is not None for x in v)])
print("istanti:", len(tempi), tempi[:1], tempi[-1:], "griglia", GLA.shape)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
for k, (nome, cm) in {"T2": ("Temperatura a 2 m (°C)", "RdYlBu_r"), "PIOGGIA": ("Pioggia cumulata (mm)", "Blues")}.items():
    a = np.stack(campi[k])
    for i in sorted({min(len(tempi) - 1, j) for j in (6, 12, 24, len(tempi) - 1)}):
        z = a[i] - 273.15 if k == "T2" else a[i]
        plt.figure(figsize=(7, 6))
        plt.pcolormesh(glon, glat, z, cmap=cm, shading="auto")
        plt.colorbar(label=nome)
        plt.contour(glon, glat, regolare(ter), [200, 600, 1000, 1500], colors="k", linewidths=0.3)
        plt.plot(12.79, 42.16, "r*")
        plt.title(f"MPAS Lazio 3 km · {nome} · {tempi[i]} UTC")
        plt.savefig(os.path.join(usc, f"prova_{k}_{i:03d}.png"), dpi=80)
        plt.close()
n = np.isfinite(np.stack(campi["T2"])).mean()
print("T2 a Nerola:", [round(float(np.stack(campi['T2'])[i][np.abs(glat - 42.16).argmin(), np.abs(glon - 12.79).argmin()] - 273.15), 1) for i in range(0, len(tempi), 3)])
