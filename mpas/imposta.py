#!/usr/bin/env python3
"""Imposta i valori nei file di configurazione di MPAS partendo da quelli di esempio.

  imposta.py namelist FILE chiave=valore [chiave=valore ...]
      cambia "config_chiave = ..." nel namelist (la chiave deve esistere, altrimenti errore)
  imposta.py stream FILE nome_stream attributo=valore [...]
      cambia gli attributi di un <immutable_stream>/<stream name="..."> nel file streams
"""
import re
import sys


def namelist(f, coppie):
    t = open(f).read()
    for c in coppie:
        k, v = c.split("=", 1)
        k = k if k.startswith("config_") else "config_" + k
        nuovo, n = re.subn(rf"(?m)^(\s*){k}\s*=.*$", lambda m: f"{m.group(1)}{k} = {v}", t)
        if n == 0:
            sys.exit(f"ERRORE: {k} non c'e' in {f}")
        t = nuovo
    open(f, "w").write(t)


def stream(f, nome, coppie):
    t = open(f).read()
    m = re.search(rf'<(immutable_stream|stream)\s+name="{re.escape(nome)}"[^>]*>', t, re.S)
    if not m:
        sys.exit(f"ERRORE: lo stream {nome} non c'e' in {f}")
    tag = m.group(0)
    for c in coppie:
        k, v = c.split("=", 1)
        if re.search(rf'\b{k}="[^"]*"', tag):
            tag = re.sub(rf'\b{k}="[^"]*"', f'{k}="{v}"', tag)
        else:
            tag = tag.replace(f'name="{nome}"', f'name="{nome}"\n                  {k}="{v}"', 1)
    open(f, "w").write(t[:m.start()] + tag + t[m.end():])


if __name__ == "__main__":
    tipo, f = sys.argv[1], sys.argv[2]
    if tipo == "namelist":
        namelist(f, sys.argv[3:])
    else:
        stream(f, sys.argv[3], sys.argv[4:])
