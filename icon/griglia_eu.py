"""Descrizione di griglia per cdo (non strutturata, solo centri) dai campi CLAT/CLON di ICON-EU (open data DWD)."""
import sys
import numpy as np
import eccodes as ec


def leggi(f):
    with open(f, "rb") as fh:
        g = ec.codes_grib_new_from_file(fh)
        v = ec.codes_get_values(g)
        ec.codes_release(g)
    return v


lat, lon = leggi(sys.argv[1]), leggi(sys.argv[2])
if np.abs(lat).max() < 3.5:   # in radianti
    lat, lon = np.degrees(lat), np.degrees(lon)
with open(sys.argv[3], "w") as f:
    f.write(f"gridtype = unstructured\ngridsize = {lat.size}\nxname = clon\nyname = clat\nxunits = degrees_east\nyunits = degrees_north\n")
    f.write("xvals = " + " ".join(f"{x:.5f}" for x in lon) + "\n")
    f.write("yvals = " + " ".join(f"{y:.5f}" for y in lat) + "\n")
print("celle", lat.size, "lat", lat.min(), lat.max(), "lon", lon.min(), lon.max())
