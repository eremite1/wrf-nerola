#!/usr/bin/env python3
"""Converte l'uscita di ICON-LAM (icon_lazio_*.nc e icon_lazio_pl_*.nc, griglia regolare lat-lon) nel formato dei
risultati del WRF (d01_b1.npz), cosi' le mappe del sito si disegnano con lo stesso programma del WRF.
  per_mappe.py icon_lazio_XXXX.nc CARTELLA_USCITE
I campi che mancano vengono saltati: le mappe che ne hanno bisogno non si disegnano."""
import glob
import os
import sys

import numpy as np
import netCDF4 as nc


def campo(d, *nomi):
    if d is None:
        return None
    for n in nomi:
        if n in d.variables:
            return np.squeeze(np.ma.filled(np.ma.asarray(d.variables[n][:], dtype="float64"), np.nan))
    return None


f_ml = sys.argv[1]
d = nc.Dataset(f_ml)
pl_f = sorted(glob.glob(os.path.join(os.path.dirname(f_ml) or ".", "icon_lazio_pl_*.nc")))
dp = nc.Dataset(pl_f[0]) if pl_f else None
os.makedirs(sys.argv[2], exist_ok=True)
lat = np.asarray(d.variables["lat"][:], dtype="float64")
lon = np.asarray(d.variables["lon"][:], dtype="float64")
tv = d.variables["time"]
tempi = nc.num2date(tv[:], tv.units, getattr(tv, "calendar", "standard"))
LO, LA = np.meshgrid(lon, lat)
T2 = campo(d, "t_2m", "T_2M")
nt = T2.shape[0]
ter = campo(d, "topography_c", "HSURF")
ter = np.zeros(LA.shape) if ter is None else (ter if ter.ndim == 2 else ter[0])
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
    "lat": LA, "lon": LO, "hgt": ter, "landmask": (fl > 0.5).astype(float),
    "T2": T2, "Q2": q2, "U10": campo(d, "u_10m", "U_10M"), "V10": campo(d, "v_10m", "V_10M"),
    "PSFC": psfc, "RAINNC": pr, "RAINC": np.zeros_like(pr),
}


def metti(nome, valore):
    if valore is not None and np.isfinite(valore).any():
        out[nome] = valore


metti("NUVT", campo(d, "clct", "CLCT"))
metti("NUVB", campo(d, "clcl", "CLCL"))
metti("NUVM", campo(d, "clcm", "CLCM"))
metti("NUVA", campo(d, "clch", "CLCH"))
metti("CAPE", campo(d, "cape_ml", "CAPE_ML"))
tg = campo(d, "t_g", "T_G")
metti("TSK", tg)
sob = campo(d, "sob_s", "SOB_S")
if sob is not None:
    metti("SWDOWN", np.clip(sob / 0.8, 0, None))          # da radiazione netta a radiazione in arrivo (albedo circa 0,2)
thb = campo(d, "thb_s", "THB_S")
if thb is not None and tg is not None:
    metti("GLW", thb + 0.98 * 5.67e-8 * tg ** 4)            # da infrarosso netto a infrarosso in arrivo dal cielo
sn = [x for x in (campo(d, "snow_gsp", "SNOW_GSP"), campo(d, "snow_con", "SNOW_CON")) if x is not None]
if sn:
    metti("SNOWNC", np.nan_to_num(sum(sn)))
metti("ZT0", campo(d, "hzerocl", "HZEROCL"))
metti("ZNEVE", campo(d, "snowlmt", "SNOWLMT"))
wso = campo(d, "w_so", "W_SO")
if wso is not None and wso.ndim == 4:
    spess = np.array([0.01, 0.02, 0.06, 0.18, 0.54, 1.62, 4.86, 14.58])[:wso.shape[1]]
    metti("SMOIS", wso / (1000.0 * spess[None, :, None, None]))   # da kg/m2 per strato a m3/m3 come il WRF
tso = campo(d, "t_so", "T_SO")
if tso is not None and tso.ndim == 4:
    metti("TSLB", tso[:, 1:])
# livelli di pressione: 850, 700, 500 hPa
if dp is not None:
    pv = next((dp.variables[k][:] for k in ("plev", "lev", "pressure") if k in dp.variables), None)
    pv = np.asarray(pv, dtype="float64")
    if pv.max() < 2000:
        pv = pv * 100.0

    def liv(nome, hpa):
        a = campo(dp, nome)
        if a is None or a.ndim != 4:
            return None
        return a[:, int(np.abs(pv - hpa * 100).argmin())]

    for hpa in (850, 700, 500):
        metti(f"U{hpa}", liv("u", hpa))
        metti(f"V{hpa}", liv("v", hpa))
    t8, t5 = liv("temp", 850), liv("temp", 500)
    metti("T850", None if t8 is None else t8 - 273.15)
    metti("T500", None if t5 is None else t5 - 273.15)
    z5 = liv("geopot", 500)
    metti("Z500", None if z5 is None else z5 / 9.80665 / 10.0)
    metti("RH700", liv("rh", 700))
    metti("W700", liv("w", 700))
    if all(f"U{h}" in out for h in (850, 700, 500)):
        out["USTEER"] = (out["U850"] + out["U700"] + out["U500"]) / 3
        out["VSTEER"] = (out["V850"] + out["V700"] + out["V500"]) / 3
out = {k: (v.astype("float32") if isinstance(v, np.ndarray) and v.dtype.kind == "f" else v) for k, v in out.items()}
np.savez_compressed(os.path.join(sys.argv[2], "d01_b1.npz"), **out)
print("istanti:", nt, out["tempi"][0], out["tempi"][-1], "griglia", LA.shape, "campi:", sorted(k for k in out if k not in ("tempi", "lat", "lon")))
