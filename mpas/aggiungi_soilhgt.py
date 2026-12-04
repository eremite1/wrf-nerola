#!/usr/bin/env python3
"""Aggiunge il campo SOILHGT (quota del terreno del modello globale, in metri) ai file intermedi di ungrib.

MPAS lo usa per raccordare il proprio rilievo con quello di ECMWF lungo i bordi del dominio. Con la tabella di
ECMWF ungrib scrive solo SOILGEO (geopotenziale del suolo, m2/s2): qui si copia quel campo dividendo per g.
Formato: file Fortran sequenziali big-endian, versione 5 del formato intermedio di WPS.
  aggiungi_soilhgt.py FILE:2026-12-04_12 [altri file...]
"""
import struct
import sys

import numpy as np

G = 9.80665


def leggi_record(b, p):
    n = struct.unpack(">i", b[p:p + 4])[0]
    return b[p + 4:p + 4 + n], p + 8 + n


def scrivi_record(dati):
    return struct.pack(">i", len(dati)) + dati + struct.pack(">i", len(dati))


modello = None          # SOILHGT del primo istante, da riusare dove ECMWF non da' il geopotenziale del suolo
for nome in sorted(sys.argv[1:]):
    b = open(nome, "rb").read()
    p, gruppi = 0, []
    while p < len(b):
        rec = []
        for _ in range(5):
            r, p = leggi_record(b, p)
            rec.append(r)
        gruppi.append(rec)
    campi = [g[1][60:69].decode().strip() for g in gruppi]
    if "SOILHGT" in campi:
        print(nome, "ha gia' SOILHGT")
        continue
    if "SOILGEO" not in campi:
        if modello is None:
            sys.exit(f"ERRORE: in {nome} non c'e' SOILGEO")
        h0 = bytearray(modello[1])
        h0[0:24] = gruppi[0][1][0:24]          # stessa data degli altri campi del file
        open(nome, "ab").write(b"".join(scrivi_record(x) for x in (modello[0], bytes(h0), modello[2], modello[3], modello[4])))
        print(nome, "SOILHGT copiato dal primo istante")
        continue
    g = gruppi[campi.index("SOILGEO")]
    h = bytearray(g[1])
    h[60:69] = b"SOILHGT  "
    h[69:94] = b"m".ljust(25)
    h[94:140] = b"Terrain field of source analysis".ljust(46)
    dati = np.frombuffer(g[4], dtype=">f4") / G
    modello = (g[0], bytes(h), g[2], g[3], dati.astype(">f4").tobytes())
    nuovo = b"".join(scrivi_record(x) for x in modello)
    open(nome, "ab").write(nuovo)
    print(nome, "SOILHGT aggiunto: quota da", round(float(dati.min())), "a", round(float(dati.max())), "m")
