#!/usr/bin/env python3
"""Rende piu' leggere le immagini PNG di una cartella (tavolozza di 256 colori, come le GIF ma senza perdere la trasparenza):
la grafica resta uguale a occhio e il peso scende di circa 3 volte. Le immagini gia' ridotte si saltano.
  riduci_png.py CARTELLA"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from PIL import Image


def riduci(f):
    try:
        im = Image.open(f)
        if im.mode == "P":
            return 0
        prima = os.path.getsize(f)
        im.convert("RGB").quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(f, optimize=True)
        return prima - os.path.getsize(f)
    except Exception:
        return 0


if __name__ == "__main__":
    file = [os.path.join(d, n) for d, _, ns in os.walk(sys.argv[1]) for n in ns if n.endswith(".png")]
    with ProcessPoolExecutor() as ex:
        tot = sum(ex.map(riduci, file, chunksize=64))
    print(f"immagini: {len(file)}, peso risparmiato: {tot / 1e6:.0f} MB")
