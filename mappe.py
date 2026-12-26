#!/usr/bin/env python3
"""Disegna le mappe (un parametro per immagine) e il meteogramma di Nerola dai risultati di WRF.

  mappe.py --uscite CARTELLA --corsa 2026102400 --out CARTELLA_PUBBLICA [--sfondo CARTELLA_SFONDO]

Scrive:
  mappe/<dominio>/<parametro>/AAAAMMGG_HH.webp  (ora UTC nel nome del file)
  dati/<dominio>/...                            (numeri per la pagina web: valori, griglia, serie orarie, quote)
  indice.json                                   (elenco di tutte le mappe, per la pagina web)
  meteogramma_nerola.png, d01_tutto.npz, d02_tutto.npz
"""
import argparse
import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.cm as mcm  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.transforms  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

# scala del vento: dal bianco (calma) al verde, poi giallo-arancio-rosso per il vento forte e viola per quello
# violento; i colori caldi e scuri fanno risaltare subito i valori pericolosi (la scala monocolore li appiattiva)
matplotlib.colormaps.register(mcolors.LinearSegmentedColormap.from_list("vento_mn", [
    "#f4f9f4", "#c9ecc0", "#86d07f", "#3faf4f", "#f2e14c", "#f5a524", "#ec6a1c",
    "#d7301f", "#a50f3c", "#c51b8a", "#7a1fa2", "#3f0f7a"]), force=True)
# palette identiche a quelle delle "Mappe dei modelli" del sito (meteo-mappe/motore/catalogo.py): stessi colori = stesse grandezze
# scala delle temperature "standard": il passaggio dal verde all'azzurro e' esattamente a 0 °C (al suolo, 925 e 850 hPa);
# a 500 hPa la stessa scala e' spostata di 30 gradi, quindi il confine verde/azzurro e' a -30 °C.
# Sotto zero: azzurro chiaro (0/-3), blu (-6/-10), blu scuro (-15), indaco-viola (-20/-26), lilla (gelo estremo)
ANCORE_TEMP = [(-45, "#fbe3fb"), (-38, "#e9a6ef"), (-32, "#c96be0"), (-26, "#9338c9"), (-20, "#5a20b0"),
               (-15, "#2b31b8"), (-10, "#1f62d8"), (-6, "#2f92f0"), (-3, "#5cbcf7"), (-0.001, "#a3def9"),
               (0, "#b6e8a6"), (4, "#6fcc5c"), (8, "#33a851"), (12, "#a6d63a"), (16, "#f4e33c"), (20, "#ffbf2e"),
               (24, "#ff8b1e"), (28, "#f04b1a"), (32, "#c8152c"), (38, "#8c0a3c"), (45, "#5a0050")]
CMAP_TEMP_MN = mcolors.LinearSegmentedColormap.from_list(
    "temp_mn", [((v + 45) / 90, c) for v, c in ANCORE_TEMP], N=900)
PIOGGIA_MN = ["#c8e6ff", "#96cdff", "#5aaaf5", "#1e78dc", "#00b45a", "#5ad200", "#c8e600", "#ffdc00", "#ffa000", "#ff3c00",
              "#c80078", "#800080"]
NEVE_MN = ["#8fe3f0", "#4fcbe6", "#1fa9dc", "#1f7fd2", "#3d5ccc", "#6544c4", "#8f33b8", "#b5249e", "#d6197c", "#e8125a"]
CMAP_NUVOLE_MN = mcolors.LinearSegmentedColormap.from_list("nuvole_mn", ["#eef2f6", "#c3cbd3", "#8e99a6", "#56606c"])
CMAP_UMIDO_MN = mcolors.LinearSegmentedColormap.from_list("umido_mn", [
    "#f6e8c3", "#dfc27d", "#f5f5f5", "#c7eae5", "#80cdc1", "#35978f", "#01665e", "#003c30"])
COLORE_MARE_MN = (0xe6 / 255, 0xeb / 255, 0xf0 / 255)
LIV_TEMP = np.arange(-45, 45.01, 1.0)        # temperature: un colore per grado, sempre lo stesso per lo stesso valore
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colonna  # noqa: E402
import sfondo as sfondo_mod  # noqa: E402
import sondaggi  # noqa: E402
import uscite  # noqa: E402

ROMA = ZoneInfo("Europe/Rome")
NEROLA = (42.1606, 12.7856)   # centro del paese (prima era 3,5 km troppo a sud)
FORZANTI = {"ECMWF": "WRF su dati ECMWF IFS 0,1° (CC BY 4.0, dati modificati)",
            "GFS": "WRF su dati NOAA GFS 0,25° (pubblico dominio, dati modificati)",
            "ICONEU": "WRF su dati DWD ICON-EU via Open-Meteo (CC BY 4.0, dati modificati)",
            "ICON2I": "WRF su dati ItaliaMeteo ICON-2I e DWD ICON-EU via Open-Meteo (CC BY 4.0, dati modificati)",
            "CORRETTO": "WRF corretto con stazioni e radar (meteo-mappe), sul WRF col voto migliore della pagella",
            "MPAS": "MPAS-Atmosphere (NCAR) su dati ECMWF IFS 0,1° (CC BY 4.0, dati modificati)",
            "ICON-LAM": "ICON-LAM (DWD/MPI-M, licenza BSD) su dati ICON-EU del DWD (open data, CC BY 4.0)"}
NOME_MODELLO = "WRF"
NOME_FORZANTE = "ECMWF"
FONTE = FORZANTI[NOME_FORZANTE]
# parametri della catena a 333 m: solo quelli che hanno senso a quella risoluzione
ESSENZIALI = ["tempo", "temperatura", "tmax_giorno", "tmin_giorno", "delta_tmax", "delta_tmin", "delta_t24", "disagio", "umidita", "tdew", "pressione", "t_superficie", "inversione",
              "nuv_totale", "nuv_bassa", "nuv_media", "nuv_alta", "radiazione",
              "vento", "vento_max24", "pioggia_1h", "pioggia_3h", "pioggia_6h", "pioggia_12h", "pioggia_24h", "pioggia_totale",
              "pioggia_intensita24", "tipo_prec", "neve_24h", "quota_neve", "temporali", "cape",
              "nebbia", "gelata_ora", "gelata", "tmin24", "tmax24", "ghiaccio_strade",
              "escursione", "ore_caldo", "ore_sole", "energia_solare", "bucato",
              "praticabilita", "raccolta_olive", "trattamenti", "bilancio_idrico", "bagnatura", "rischio_funghi_colture",
              "peronospora", "occhio_pavone", "mosca_olivo", "incendi", "suolo_temp", "suolo_umidita_10", "suolo_umidita_40",
              "et0_24h", "funghi", "funghi_estivi"]
CREDITI = "Rilievo: Terrain Tiles (SRTM/GMTED) · Confini: ISTAT, Natural Earth · Nomi: GeoNames"
DOMINI = (("d02", "1km", "1 km"), ("d01", "3km", "3 km"))

FIG = (7.6, 6.6)   # pollici
DPI = 140   # stessa larghezza in pixel delle "Mappe dei modelli" (circa 1000 px)
AREA_MAPPA = [0.03, 0.09, 0.80, 0.76]   # sinistra, basso, larghezza, altezza (frazioni della figura)
AREA_LEGENDA = [0.725, 0.22, 0.022, 0.56]
GRADO_PER_KM_LAT = 1 / 111.0
MARG = (0.35, 0.75, 1.65, 1.05, 5.2, 5.2)


# area delle "Mappe dei modelli" (meteo-mappe, area "lazio"): le mappe dei modelli di Nerola usano la stessa cartina
VISTA_LAZIO = (11.3, 14.1, 40.75, 42.92)   # come le Mappe dei modelli (dal 22/12: isole Pontine e punta nord)
CITTA_LAZIO = (("RM", 41.9028, 12.4964), ("LT", 41.4676, 12.9043), ("FR", 41.6390, 13.3441), ("RI", 42.4036, 12.8634),
               ("VT", 42.4204, 12.1081), ("Nerola", 42.1606, 12.7856))


def vista_di(lon, lat):
    """Il Lazio intero (come nelle Mappe dei modelli) se il dominio lo copre, altrimenti tutto il dominio (1 km, 333 m)."""
    l0, l1, a0, a1 = VISTA_LAZIO
    # bordo utile del dominio (la riga/colonna piu' interna, cosi' non restano strisce bianche)
    x0, x1 = float(np.max(lon[:, 1])), float(np.min(lon[:, -2]))
    y0, y1 = float(np.max(lat[1, :])), float(np.min(lat[-2, :]))
    if x1 - x0 > 2.0 and y1 - y0 > 1.3:      # dominio grande (3 km, MPAS, ICON-LAM): la cartina del Lazio, tagliata dove il modello finisce
        return max(l0, x0), min(l1, x1), max(a0, y0), min(a1, y1)
    return float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())


def imposta_geometria(vista, altezza=4.15, larghezza_max=6.45):
    """Stessa impaginazione delle Mappe dei modelli: carta piatta (gradi uguali), circa 1050 x 760 pixel."""
    global FIG, AREA_MAPPA, MARG
    asp = (vista[1] - vista[0]) / (vista[3] - vista[2])
    h = altezza
    w = h * asp
    if w > larghezza_max:
        w, h = larghezza_max, larghezza_max / asp
    sx, sy, dx_, dy_ = 0.2, 0.55, 1.0, 0.72   # margini in pollici: sinistra, sotto, destra (barra colori), sopra (titolo)
    FIG = (w + sx + dx_, h + sy + dy_)
    AREA_MAPPA = [sx / FIG[0], sy / FIG[1], w / FIG[0], h / FIG[1]]
    MARG = (sx, sy, dx_, dy_, w, h)

# ---- costanti della stima di raffreddamento notturno sul prato (da tarare con le misure vere)
SIGMA = 5.670374e-8


# ---------------------------------------------------------------- calcoli sui campi

def rh2(d):
    t = d["T2"] - 273.15
    p = d["PSFC"] / 100.0
    q = d["Q2"]
    e = q * p / (0.622 + q)
    es = 6.112 * np.exp(17.67 * t / (t + 243.5))
    return np.clip(100.0 * e / es, 0, 100)


def pressione_mare(d):
    h = d["hgt"][None]
    return d["PSFC"] / 100.0 * np.exp(9.80665 * h / (287.05 * (d["T2"] + 0.0065 * h / 2)))


_CACHE_VIS = {}


def visibilita(d):
    k = (id(d), d["T2"].shape, float(d["T2"][0].flat[0]))
    if k not in _CACHE_VIS:
        _CACHE_VIS.clear()
        _CACHE_VIS[k] = _visibilita(d)
    return _CACHE_VIS[k]


def _visibilita(d):
    """Visibilita' stimata (metri): la minore tra quella dall'acqua delle nubi nel primo livello del modello
    (formula di Kunkel, nebbia vera) e quella dall'umidita' dell'aria (formula del NOAA/FSL, foschia e aria satura),
    ridotta ancora se piove o pioviggina."""
    rho = d["PSFC"] / (287.05 * d["T2"])
    lwc = np.maximum(d["QCLOUD1"] * rho * 1000.0, 0)  # g/m3
    with np.errstate(divide="ignore"):
        vis = np.where(lwc > 1e-4, 1000.0 * 0.027 / np.maximum(lwc, 1e-4) ** 0.88, 99999.0)
    rh = np.clip(rh2(d), 1, 100)
    tf = (d["T2"] - 273.15) * 1.8 + 32
    tdf = punto_rugiada(d) * 1.8 + 32
    vis_rh = 1609.0 * 6000.0 * np.maximum(tf - tdf, 0) / rh ** 1.75
    vis_rh = np.where(rh >= 99.5, 400.0, np.maximum(vis_rh, 400.0))   # aria satura senza acqua di nube: foschia densa
    vis = np.minimum(vis, vis_rh)
    pr = np.diff(uscite.pioggia(d), axis=0, prepend=uscite.pioggia(d)[:1])
    vis = np.where(pr > 0.02, np.minimum(vis, 10000.0 / (1.0 + 2.0 * pr)), vis)   # pioggia e pioviggine
    return np.minimum(vis, 99999.0)


def bulbo_umido(t, rh):
    """Temperatura di bulbo umido (C) dalla temperatura (C) e dall'umidita' relativa (%), formula di Stull (2011)."""
    rh = np.clip(rh, 5, 99)
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def punto_brina(t, rh):
    """Punto di brina (°C): temperatura a cui l'aria diventa satura rispetto al ghiaccio (Magnus sul ghiaccio)."""
    e = np.clip(rh, 1, 100) / 100.0 * 6.112 * np.exp(17.62 * t / (243.12 + t))
    x = np.log(np.maximum(e, 1e-3) / 6.112)
    return 272.62 * x / (22.46 - x)


def classe_gelo(t2, rh, ts, vento_kmh, nuv, umid_suolo=None):
    """Classe di gelo (stessa regola delle "Mappe dei modelli"):
      0 nessun gelo
      1 gelo secco: la superficie va sotto zero ma l'aria e' troppo secca per depositare la brina -> niente strato
        bianco, ghiaccia solo dove c'e' gia' acqua (pozzanghere, rugiada, strade bagnate)
      2 brina leggera            3 brina diffusa (strato bianco)
      4 gelata forte secca       5 gelata forte con brina   (forte = aria a 2 m a -3 °C o meno)
    La brina si forma solo se l'aria vicino al suolo raggiunge la saturazione sul ghiaccio alla temperatura della
    superficie (punto di brina >= superficie), con vento debole; un terreno molto secco toglie umidita' al primo strato."""
    tf = punto_brina(t2, rh)
    gelo = (ts <= 0) | (t2 <= 0.5)
    margine = tf - ts                       # >= 0: l'aria a contatto col suolo arriva a saturazione sul ghiaccio
    calmo = vento_kmh <= 12
    secco_suolo = (umid_suolo < 0.10) if umid_suolo is not None else np.zeros_like(t2, dtype=bool)
    brina_d = gelo & calmo & (margine >= 1.0) & (nuv < 0.7) & ~secco_suolo
    brina_l = gelo & calmo & (margine >= -1.0) & ~brina_d & ~(secco_suolo & (margine < 0.5))
    forte = t2 <= -3
    return np.select([forte & (brina_d | brina_l), forte, brina_d, brina_l, gelo], [5, 4, 3, 2, 1], 0).astype("float64")


def campi_gelo(d):
    """Campi orari per il gelo, tutti calcolati dal modello (niente stime inventate):
    temperatura a 2 m, bulbo umido, temperatura della superficie del suolo (TSK) e classe oraria di gelo.
    La nuvolosita' (0 sereno, 1 coperto) viene dalla radiazione a onda lunga verso il basso (GLW) confrontata con
    quella del cielo sereno (formula di Brutsaert)."""
    t2 = d["T2"] - 273.15
    rh = rh2(d)
    tw = bulbo_umido(t2, rh)
    vento = np.hypot(d["U10"], d["V10"])
    ts = np.minimum(d["TSK"] - 273.15, t2) if "TSK" in d else t2
    if "GLW" in d:
        tk = d["T2"]
        e = d["Q2"] * (d["PSFC"] / 100.0) / (0.622 + d["Q2"])
        eps = np.clip(1.24 * (np.maximum(e, 0.1) / tk) ** (1 / 7), 0.55, 0.95)
        cielo_sereno = eps * SIGMA * tk ** 4
        coperto = 0.97 * SIGMA * tk ** 4
        nuv = np.clip((d["GLW"] - cielo_sereno) / (coperto - cielo_sereno), 0, 1)
        nuv = np.where(d["GLW"] < 1.0, 0.5, nuv)   # primo istante: la radiazione non e' ancora calcolata
    else:
        nuv = np.full_like(t2, 0.5)
    sm = d["SMOIS"][:, 0] if "SMOIS" in d and np.ndim(d["SMOIS"]) == 4 else None
    classe = classe_gelo(t2, rh, ts, vento * 3.6, nuv, sm)
    return t2, tw, ts, classe


_CACHE_GELO = {}


def gelo(d):
    k = id(d)
    if k not in _CACHE_GELO:
        _CACHE_GELO.clear()
        _CACHE_GELO[k] = campi_gelo(d)
    return _CACHE_GELO[k]


def finestra(a, i, n, f):
    return f(a[i - n:i + 1], axis=0)


CLASSI_GELO = ["nessuna", "gelo secco", "brina leggera", "brina diffusa", "gelo forte secco", "gelo forte+brina"]
COLORI_GELO = ["#ffffff", "#b39ddb", "#bfe3ff", "#4f9fe6", "#6a3d9a", "#1f3f9a"]


# ---------------------------------------------------------------- altri campi calcolati dal modello

def punto_rugiada(d):
    e = np.maximum(d["Q2"] * (d["PSFC"] / 100.0) / (0.622 + d["Q2"]), 1e-4)
    x = np.log(e / 6.112)
    return 243.5 * x / (17.67 - x)


def temperatura_percepita(d):
    """Indice di calore (Rothfusz) quando fa caldo e umido, temperatura di vento (formula canadese/USA) quando fa freddo e c'e' vento."""
    t = d["T2"] - 273.15
    rh = rh2(d)
    v = np.hypot(d["U10"], d["V10"]) * 3.6
    tf = t * 1.8 + 32
    hi = (-42.379 + 2.04901523 * tf + 10.14333127 * rh - 0.22475541 * tf * rh - 0.00683783 * tf ** 2 - 0.05481717 * rh ** 2
          + 0.00122874 * tf ** 2 * rh + 0.00085282 * tf * rh ** 2 - 0.00000199 * tf ** 2 * rh ** 2)
    hi = (hi - 32) / 1.8
    wc = 13.12 + 0.6215 * t - 11.37 * np.maximum(v, 4.8) ** 0.16 + 0.3965 * t * np.maximum(v, 4.8) ** 0.16
    return np.where((t >= 27) & (rh >= 40), np.maximum(hi, t), np.where((t <= 10) & (v >= 4.8), np.minimum(wc, t), t))


CLASSI_DISAGIO = ["gelo intenso", "molto freddo", "freddo", "fresco", "gradevole", "caldo", "molto caldo", "caldo pericoloso"]
SOGLIE_DISAGIO = [-10, 0, 10, 18, 26, 32, 40]      # °C di temperatura percepita che separano le classi


def disagio_termico(d, i):
    """Classe di disagio 0-7 (vedi CLASSI_DISAGIO) dalla temperatura percepita: un solo indice per freddo e caldo."""
    return np.digitize(temperatura_percepita(d)[i], SOGLIE_DISAGIO).astype("float64")


_CACHE_NUV = {}


def nuvolosita(d):
    """Indice di nuvolosita' 0-100 % dalla radiazione a onda lunga verso il basso (GLW) confrontata con cielo sereno (Brutsaert) e coperto."""
    k = (id(d), d["T2"].shape, float(d["T2"][0].flat[0]))
    if k not in _CACHE_NUV:
        _CACHE_NUV.clear()
        tk = d["T2"]
        e = d["Q2"] * (d["PSFC"] / 100.0) / (0.622 + d["Q2"])
        eps = np.clip(1.24 * (np.maximum(e, 0.1) / tk) ** (1 / 7), 0.55, 0.95)
        sereno = eps * SIGMA * tk ** 4
        coperto = 0.97 * SIGMA * tk ** 4
        n = np.clip((d["GLW"] - sereno) / (coperto - sereno), 0, 1) * 100
        _CACHE_NUV[k] = np.where(d["GLW"] < 1.0, np.nan, n)
    return _CACHE_NUV[k]


_CACHE_ET0 = {}


def et0_oraria(d):
    """Evapotraspirazione di riferimento oraria (mm/h), formula FAO-56 Penman-Monteith con i campi del modello:
    radiazione solare (SWDOWN), radiazione a onda lunga (GLW) e temperatura della superficie (TSK) per il bilancio radiativo."""
    k = id(d)
    if k not in _CACHE_ET0:
        _CACHE_ET0.clear()
        t = d["T2"] - 273.15
        p = d["PSFC"] / 1000.0                                  # kPa
        es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
        ea = d["Q2"] * p / (0.622 + d["Q2"])
        delta = 4098 * es / (t + 237.3) ** 2
        gamma = 0.000665 * p
        u2 = 0.748 * np.hypot(d["U10"], d["V10"])
        rns = 0.77 * d["SWDOWN"] * 0.0036                       # MJ/m2/h, albedo 0,23 (prato di riferimento)
        rnl = (0.98 * SIGMA * d["TSK"] ** 4 - d["GLW"]) * 0.0036
        rn = rns - rnl
        g = np.where(d["SWDOWN"] > SOGLIA_NOTTE, 0.1, 0.5) * rn
        et = (0.408 * delta * (rn - g) + gamma * 37.0 / (t + 273.0) * u2 * np.maximum(es - ea, 0)) / (delta + gamma * (1 + 0.34 * u2))
        _CACHE_ET0[k] = np.clip(np.where(d["GLW"] < 1.0, np.nan, et), 0, 2.0)
    return _CACHE_ET0[k]


def tipo_precipitazione(d, i):
    """0 nessuna, 1 pioggia, 2 mista, 3 neve, 4 gelicidio, 5 granuli di ghiaccio (colonna d'aria, vedi colonna.py), solo dove sta piovendo."""
    pr = uscite.pioggia(d)
    piove = (pr[i] - pr[i - 1]) >= 0.1
    return np.where(piove, colonna.classifica(d["AFUS"][i], d["ARIG"][i], d["TW2"][i]) + 1, 0).astype("float64")


def tempo_previsto(d, i):
    """Il tempo in una parola, ora per ora: 0 sereno, 1 poco nuvoloso, 2 nuvoloso, 3 coperto, 4 foschia, 5 nebbia,
    6 pioviggine, 7 pioggia debole, 8 pioggia, 9 temporale, 10 neve."""
    pr = uscite.pioggia(d)
    p = np.maximum(pr[i] - pr[max(i - 1, 0)], 0)
    nub = d["NUVT"][i]
    basse = d["NUVB"][i]
    vis = visibilita(d)[i]
    rh = rh2(d)[i]
    out = np.select([nub < 15, nub < 45, nub < 80], [0, 1, 2], 3).astype("float64")
    out = np.where((vis < 5000) & (nub >= 30), 4, out)
    out = np.where(vis < 1000, 5, out)
    out = np.where((p >= 0.02) & (p < 0.3) & (basse >= 60) & (rh >= 88), 6, out)
    out = np.where(p >= 0.3, 7, out)
    out = np.where(p >= 2.0, 8, out)
    if "CAPE" in d:
        out = np.where((p >= 0.5) & (indice_temporali(d, i) >= 40), 9, out)     # stesso indice della mappa dei temporali
    if "AFUS" in d:
        neve = colonna.classifica(d["AFUS"][i], d["ARIG"][i], d["TW2"][i]) >= 2
        out = np.where((p >= 0.1) & neve, 10, out)
    return out


SOGLIA_NOTTE = 15.0    # W/m2: sotto questa radiazione solare e' notte
NEVE_COL = ["#ffffff", "#e3f0ff", "#c2dcff", "#9ec5ff", "#7aa8f5", "#8a8ae0", "#a46ad0", "#c050c0", "#d83aa0"]


def classi_neve(soglie):
    etichette = [f"< {soglie[0]:g}"] + [f"{a:g} - {b:g}" for a, b in zip(soglie[:-1], soglie[1:])] + [f"> {soglie[-1]:g}"]
    return {"bordi": soglie, "colori": ["#ffffff"] + NEVE_MN[:len(soglie)], "etichette": etichette, "nascondi": {0}}


# ---------------------------------------------------------------- definizione dei parametri
# Parametri a classi (colori a gradini): "bordi" sono le soglie, i colori e le etichette sono uno per classe
# (len(bordi)+1); le classi in "nascondi" non si colorano (sono "niente da segnalare").
BLU = ["#bfe3f7", "#7fc4ea", "#3f9be0", "#2a6cc7", "#2f9e44", "#f2c230", "#f08a24", "#d63a2f", "#b0207a", "#6a1b9a"]


def classi_pioggia(soglie):
    etichette = [f"< {soglie[0]:g}"] + [f"{a:g} - {b:g}" for a, b in zip(soglie[:-1], soglie[1:])] + [f"> {soglie[-1]:g}"]
    return {"bordi": soglie, "colori": ["#ffffff"] + PIOGGIA_MN[:len(soglie)], "etichette": etichette, "nascondi": {0}}


PIOGGIA = {     # stesse soglie delle "Mappe dei modelli" del sito
    1: [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 50],
    3: [0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 50, 75, 100],
    6: [0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 50, 75, 100],
    12: [0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 50, 75, 100],
    24: [0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 50, 75, 100],
    0: [1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150],
}


def p_pioggia(n):
    def f(d, i):
        pr = uscite.pioggia(d)
        return pr[i] - (pr[i - n] if n else pr[0])
    titolo = "Pioggia totale dall'inizio" if n == 0 else f"Pioggia nelle ultime {n} {'ora' if n == 1 else 'ore'}"
    return {"id": "pioggia_totale" if n == 0 else f"pioggia_{n}h", "titolo": titolo, "unita": "mm", "calcola": f,
            "classi": classi_pioggia(PIOGGIA[n]), "passo": 1 if n == 1 else 3, "inizio": max(n, 1) if n else 3,
            "nota": "pioggia convettiva e a grande scala"}


def indice_temporali(d, i):
    """Probabilita' di temporali (0-100 %), «Indice temporali MeteoNerola»: stessi ingredienti delle mappe dei modelli
    (meteo-mappe, calcoli.indice_temporali). Instabilita' dal CAPE e dal gradiente 850-500 hPa, umidita' a 700 hPa,
    innesco dalla pioggia convettiva dell'ultima ora e dal moto verso l'alto a 700 hPa (che il WRF calcola davvero)."""
    if "CAPE" not in d:
        return np.full(d["lat"].shape, np.nan)
    cape = np.clip(np.nan_to_num(d["CAPE"][i]), 0, None)
    inst = rampa(cape, 50.0, 800.0)
    if "T850" in d and "T500" in d:
        inst = np.maximum(inst, 0.7 * rampa(np.nan_to_num(d["T850"][i] - d["T500"][i]), 26.0, 32.0) * rampa(cape, 0.0, 150.0))
    umido = 0.3 + 0.7 * rampa(np.nan_to_num(d["RH700"][i], nan=50.0), 30.0, 70.0) if "RH700" in d else 1.0
    pr = uscite.pioggia(d)
    p1 = np.maximum(pr[i] - pr[max(i - 1, 0)], 0)
    if "RAINC" in d:
        p1 = np.maximum(p1 * 0.5, np.maximum(d["RAINC"][i] - d["RAINC"][max(i - 1, 0)], 0))
    innesco = np.maximum(0.25, rampa(p1, 0.1, 2.0))
    if "W700" in d:
        innesco = np.maximum(innesco, rampa(np.nan_to_num(d["W700"][i]), 0.05, 0.5))
    return np.clip(100.0 * inst * umido * innesco, 0, 100)


def ship(d, i):
    """Significant Hail Parameter dello Storm Prediction Center (NOAA), calcolato con i campi del WRF.
    SHIP = CAPE * r * gradiente * (-T500) * shear / 42 000 000, con le correzioni ufficiali per CAPE sotto 1300 J/kg,
    gradiente sotto 5,8 °C/km e zero termico sotto 2400 m. r = rapporto di mescolanza al suolo (g/kg, tra 11 e 13,6);
    gradiente 850-500 hPa ricavato dallo spessore dello strato (equazione ipsometrica); shear = differenza di vento
    tra 10 m e 500 hPa (m/s, tra 7 e 27)."""
    if not all(k in d for k in ("CAPE", "Q2", "T850", "T500", "U500", "V500", "U10", "V10")):
        return np.full(d["lat"].shape, np.nan)
    cape = np.clip(np.nan_to_num(d["CAPE"][i]), 0, None)
    r = np.clip(d["Q2"][i] * 1000.0, 11.0, 13.6)
    t8, t5 = d["T850"][i] + 273.15, d["T500"][i] + 273.15
    dz_km = 287.05 * (t8 + t5) / 2 / 9.80665 * np.log(850 / 500) / 1000.0
    lr = (t8 - t5) / dz_km
    # sulle montagne piu' alte del livello 850 hPa: gradiente tra il suolo (T a 2 m) e 500 hPa
    if "Z500" in d and np.isnan(lr).any():
        dz_s = np.maximum(d["Z500"][i] * 10.0 - d["hgt"], 500.0) / 1000.0
        lr = np.where(np.isfinite(lr), lr, (d["T2"][i] - t5) / dz_s)
    lr = np.clip(np.nan_to_num(lr), 0, None)
    t500 = np.minimum(d["T500"][i], -5.5)
    sh = np.clip(np.hypot(d["U500"][i] - d["U10"][i], d["V500"][i] - d["V10"][i]), 7.0, 27.0)
    s_ = cape * r * lr * (-t500) * sh / 42.0e6
    s_ = s_ * np.where(cape < 1300, cape / 1300.0, 1.0) * np.where(lr < 5.8, lr / 5.8, 1.0)
    if "ZT0" in d:
        zt = np.clip(d["ZT0"][i], 0, None)
        s_ = s_ * np.where(zt < 2400, zt / 2400.0, 1.0)
    return np.clip(s_, 0, None)


# ---------------------------------------------------------------- indici bioclimatici, agricoli e funghi
def rampa(x, a, b):
    """0 sotto a, 1 sopra b, crescita lineare in mezzo (se a > b la rampa e' invertita)."""
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def humidex(d, i):
    td = punto_rugiada(d)[i]
    t = d["T2"][i] - 273.15
    return t + 0.5555 * (6.11 * np.exp(5417.753 * (1 / 273.16 - 1 / (td + 273.15))) - 10.0)


def gradi_giorno_24(d, i):
    """Gradi-giorno (base 10 gradi): media di minima e massima delle 24 ore meno 10, mai negativa."""
    t = d["T2"][i - 24:i + 1] - 273.15
    return np.maximum((t.max(axis=0) + t.min(axis=0)) / 2 - 10.0, 0.0)


def ore_freddo_24(d, i):
    """Ore di freddo (temperatura tra 0 e 7,2 gradi) nelle 24 ore: servono a fruttiferi e vite per uscire dal riposo."""
    t = d["T2"][i - 23:i + 1] - 273.15
    return ((t >= 0.0) & (t <= 7.2)).sum(axis=0).astype("float64")


def ore_bagnatura_24(d, i):
    """Ore nelle 24 con foglie probabilmente bagnate: umidita' dell'aria almeno 90 % oppure pioggia."""
    pr = uscite.pioggia(d)
    umido = rh2(d)[i - 23:i + 1] >= 90.0
    piove = np.diff(pr[i - 24:i + 1], axis=0) >= 0.1
    return (umido | piove).sum(axis=0).astype("float64")


def ore_rischio_funghi_24(d, i):
    """Ore nelle 24 con foglie bagnate e temperatura tra 10 e 25 gradi: le condizioni in cui peronospora, ticchiolatura,
    botrite e altre malattie fungine delle colture si sviluppano."""
    pr = uscite.pioggia(d)
    t = d["T2"][i - 23:i + 1] - 273.15
    bagnato = (rh2(d)[i - 23:i + 1] >= 90.0) | (np.diff(pr[i - 24:i + 1], axis=0) >= 0.1)
    return (bagnato & (t >= 10.0) & (t <= 25.0)).sum(axis=0).astype("float64")


def favorevolezza_funghi(d, i, t=(4, 9, 17, 22)):
    """Indice 0-100 di quanto il tempo favorisce la comparsa di funghi spontanei. Media geometrica di: temperatura del
    suolo 0-10 cm (t = estremi della fascia ideale: 0 sotto t[0], 1 tra t[1] e t[2], 0 sopra t[3]), umidita' del suolo
    0-40 cm (da secco a umido), umidita' media dell'aria nelle 24 ore (ideale oltre 85 %); poi si riduce se gela nelle
    24 ore e se il vento medio e' forte."""
    ts = suolo(d, "TSLB", i) - 273.15
    f_t = np.minimum(rampa(ts, t[0], t[1]), rampa(ts, t[3], t[2]))
    sm = 0.5 * (suolo(d, "SMOIS", i, 0) + suolo(d, "SMOIS", i, 1))
    f_s = rampa(sm, 0.22, 0.36)
    f_u = rampa(rh2(d)[i - 23:i + 1].mean(axis=0), 60, 85)
    tmin = (d["T2"][i - 23:i + 1] - 273.15).min(axis=0)
    f_g = rampa(tmin, 0.0, 3.0)
    vento = (np.hypot(d["U10"][i - 23:i + 1], d["V10"][i - 23:i + 1]) * 3.6).mean(axis=0)
    f_v = np.clip(1.0 - (vento - 15.0) / 30.0, 0.6, 1.0)
    return 100.0 * np.cbrt(f_t * f_s * f_u) * f_g * f_v


def _pioggia_oraria(d, i, n=24):
    return np.diff(uscite.pioggia(d)[i - n:i + 1], axis=0)           # [n, y, x]: ora per ora


def wbgt(d, i):
    """WBGT stimato all'ombra (formula semplificata dell'ufficio meteorologico australiano): temperatura e vapore."""
    t = d["T2"][i] - 273.15
    e = rh2(d)[i] / 100.0 * 6.105 * np.exp(17.27 * t / (237.7 + t))
    return 0.567 * t + 0.393 * e + 3.94


def disagio_thom(d, i):
    t = d["T2"][i] - 273.15
    return t - 0.55 * (1 - 0.01 * rh2(d)[i]) * (t - 14.5)


def ore_sole_24(d, i):
    return (d["SWDOWN"][i - 23:i + 1] > 120.0).sum(axis=0).astype("float64")


def energia_solare_24(d, i):
    return d["SWDOWN"][i - 23:i + 1].sum(axis=0) / 1000.0


def gradi_giorno_risc_24(d, i):
    """Gradi-giorno di riscaldamento (base 18 gradi) sulla temperatura media delle 24 ore."""
    return np.maximum(18.0 - (d["T2"][i - 23:i + 1] - 273.15).mean(axis=0), 0.0)


def ore_ghiaccio_stradale_24(d, i):
    """Ore nelle 24 con superficie a 0 gradi o meno e bagnata (pioggia o aria satura): rischio ghiaccio su strade e piazzali."""
    pioggia = _pioggia_oraria(d, i) >= 0.1
    umido = (d["TSK"][i - 23:i + 1] - 273.15) <= 0.5
    td = punto_rugiada(d)[i - 23:i + 1]
    bagnato = pioggia | (td >= d["TSK"][i - 23:i + 1] - 273.15 - 0.5)
    return (umido & bagnato).sum(axis=0).astype("float64")


def escursione_24(d, i):
    t = d["T2"][i - 23:i + 1] - 273.15
    return t.max(axis=0) - t.min(axis=0)


def ore_caldo_24(d, i):
    return ((d["T2"][i - 23:i + 1] - 273.15) > 30.0).sum(axis=0).astype("float64")


def bilancio_idrico_24(d, i):
    """Pioggia meno evapotraspirazione di riferimento nelle 24 ore (mm): negativo = il terreno si asciuga, serve irrigare."""
    pr = uscite.pioggia(d)
    return (pr[i] - pr[i - 24]) - np.nansum(et0_oraria(d)[i - 23:i + 1], axis=0)


def ore_trattamento_24(d, i):
    """Ore nelle 24 adatte ai trattamenti fitosanitari: vento sotto 15 km/h, nessuna pioggia nell'ora e in quella prima,
    temperatura tra 5 e 28 gradi."""
    p = _pioggia_oraria(d, i, 24) < 0.1
    asciutto = p & np.concatenate([p[:1], p[:-1]])
    vento = np.hypot(d["U10"][i - 23:i + 1], d["V10"][i - 23:i + 1]) * 3.6
    t = d["T2"][i - 23:i + 1] - 273.15
    return (asciutto & (vento < 15.0) & (t >= 5.0) & (t <= 28.0)).sum(axis=0).astype("float64")


def _sfoca_box(a, r, asse):
    """Media mobile larga 2r+1 lungo un asse (con le somme cumulate: veloce anche con raggi grandi)."""
    if r < 1:
        return a
    a = np.moveaxis(a, asse, 0)
    pad = np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)], 0)
    c = np.cumsum(pad, axis=0, dtype="float64")
    c = np.concatenate([np.zeros((1,) + c.shape[1:]), c], 0)
    out = (c[2 * r + 1:] - c[:-2 * r - 1]) / (2 * r + 1)
    return np.moveaxis(out, 0, asse)


def sfoca(z, km, d, maschera=None):
    """Sfocatura gaussiana (tre medie mobili) di circa `km` chilometri, solo sui punti validi della maschera."""
    dy = abs(float(d["lat"][1, 0] - d["lat"][0, 0])) * 111.2 or 1.0
    sigma = km / dy
    if sigma < 0.7:
        return z
    r = max(1, int(round((np.sqrt(12 * sigma * sigma / 3 + 1) - 1) / 2)))
    m = np.isfinite(z) if maschera is None else (maschera & np.isfinite(z))
    num = np.where(m, z, 0.0).astype("float64")
    den = m.astype("float64")
    for _ in range(3):
        for asse in (0, 1):
            num = _sfoca_box(num, r, asse)
            den = _sfoca_box(den, r, asse)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-6, num / den, z)


_CACHE_SUOLO = {}


def suolo(d, nome, i, livello=0):
    """Campo del suolo (SMOIS o TSLB) addolcito su circa 10 km. Il WRF parte dal suolo dei modelli globali, che ha celle
    di 10-25 km: senza addolcirlo le mappe del suolo vengono a quadretti."""
    k = (id(d), d["T2"].shape, nome, i, livello)
    if k not in _CACHE_SUOLO:
        if len(_CACHE_SUOLO) > 64:
            _CACHE_SUOLO.clear()
        terra = d["landmask"] > 0.5 if "landmask" in d else None
        _CACHE_SUOLO[k] = sfoca(np.asarray(d[nome][i, livello], dtype="float64"), 10.0, d, terra)
    return _CACHE_SUOLO[k]


def indice_terreno(d, i):
    """0 fango ... 1 asciutto: acqua nei primi 10 cm del suolo (addolcita) e pioggia degli ultimi 3 giorni."""
    pr = uscite.pioggia(d)
    def tra(a, b):
        return np.maximum(pr[max(i - a, 0)] - pr[max(i - b, 0)], 0)
    pioggia = sfoca(tra(0, 24) + 0.6 * tra(24, 48) + 0.35 * tra(48, 72), 3.0, d)
    return rampa(suolo(d, "SMOIS", i), 0.36, 0.22) * (1.0 - rampa(pioggia, 1.0, 12.0))


def praticabilita_suolo(d, i):
    """Classi 0 fango, 1 molto umido, 2 umido, 3 asciutto (vedi indice_terreno)."""
    return np.digitize(indice_terreno(d, i), [0.25, 0.5, 0.75]).astype("float64")


def foglie_bagnate(d, i):
    """Vero dove le foglie sono probabilmente bagnate adesso: pioggia nelle ultime 6 ore, oppure aria quasi satura
    (rugiada, nebbia) adesso o nelle 2 ore prima."""
    pr = uscite.pioggia(d)
    piov6 = pr[i] - pr[max(i - 6, 0)]
    rh = rh2(d)
    umido = (rh[i] >= 92) | (rh[max(i - 1, 0)] >= 95) | (rh[max(i - 2, 0)] >= 97)
    return (piov6 >= 0.3) | umido


def raccolta_olive(d, i):
    """0 no, 1 sconsigliata, 2 possibile, 3 ottima: niente pioggia, foglie asciutte (con l'abbacchiatore non ci si
    bagna), terreno non fangoso, aria non troppo umida, vento non forte."""
    pr = uscite.pioggia(d)
    piove = (pr[i] - pr[max(i - 1, 0)]) >= 0.2
    ter = indice_terreno(d, i)
    rh = rh2(d)[i]
    vento = np.hypot(d["U10"][i], d["V10"][i]) * 3.6
    v = np.full(ter.shape, 3.0)
    v = np.where((ter < 0.5) | (rh >= 88) | (vento >= 30), np.minimum(v, 2), v)
    v = np.where(foglie_bagnate(d, i) | (ter < 0.25) | (vento >= 45), np.minimum(v, 1), v)
    return np.where(piove, 0, v)


def occhio_pavone(d, i):
    """Rischio di infezione dell'occhio di pavone dell'olivo nelle ultime 24 ore: ore con foglie bagnate e temperatura
    tra 8 e 24 gradi (ottimo 15-20). 0 nullo, 1 basso, 2 medio, 3 alto."""
    pr = uscite.pioggia(d)
    t = d["T2"][i - 23:i + 1] - 273.15
    bagnato = (rh2(d)[i - 23:i + 1] >= 90) | (np.diff(pr[i - 24:i + 1], axis=0) >= 0.1)
    adatte = (bagnato & (t >= 8) & (t <= 24)).sum(axis=0)
    return np.digitize(adatte, [6, 12, 18]).astype("float64")


def bucato(d, i):
    """Il bucato steso all'aperto si asciuga? 0 piove, 1 lento, 2 discreto, 3 veloce: aria secca, vento e sole."""
    pr = uscite.pioggia(d)
    piove = (pr[i] - pr[max(i - 1, 0)]) >= 0.1
    t = d["T2"][i] - 273.15
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    ea = d["Q2"][i] * (d["PSFC"][i] / 1000.0) / (0.622 + d["Q2"][i])
    vpd = np.maximum(es - ea, 0)
    vento = np.hypot(d["U10"][i], d["V10"][i]) * 3.6
    sole = d["SWDOWN"][i] if "SWDOWN" in d else 0
    x = vpd * (1 + np.minimum(vento, 30) / 15.0) + sole / 600.0
    return np.where(piove, 0, 1 + np.digitize(x, [0.45, 1.1])).astype("float64")


def peronospora(d, i):
    """Classi 0 nessuno, 1 basso, 2 medio, 3 alto, con una versione semplificata della regola dei tre dieci
    (temperatura sopra 10 gradi, pioggia, foglie bagnate)."""
    pioggia = np.sum(_pioggia_oraria(d, i), axis=0)
    ore = ore_bagnatura_24(d, i)
    tm = (d["T2"][i - 23:i + 1] - 273.15).mean(axis=0)
    alto = (pioggia >= 5) & (ore >= 10) & (tm >= 12) & (tm <= 25)
    medio = (pioggia >= 1) & (ore >= 6) & (tm >= 10)
    basso = (ore >= 4) & (tm >= 10)
    return np.where(alto, 3, np.where(medio, 2, np.where(basso, 1, 0))).astype("float64")


def mosca_olivo(d, i):
    """0-100: quanto le ultime 24 ore sono adatte alla mosca dell'olivo (attiva tra 20 e 30 gradi con aria non secca,
    ferma sopra 34 e sotto 10)."""
    t = d["T2"][i - 23:i + 1] - 273.15
    f_t = np.minimum(rampa(t, 10, 20), rampa(t, 34, 28))
    f_u = rampa(rh2(d)[i - 23:i + 1], 45, 75)
    return 100.0 * (f_t * f_u).mean(axis=0)


def pericolo_incendi(d, i):
    """0-100 dalle condizioni del momento: aria secca (deficit di vapore), vento, suolo asciutto, nessuna pioggia nelle 24 ore."""
    t = d["T2"][i] - 273.15
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    ea = d["Q2"][i] * (d["PSFC"][i] / 1000.0) / (0.622 + d["Q2"][i])
    vpd = np.maximum(es - ea, 0)
    vento = np.hypot(d["U10"][i], d["V10"][i]) * 3.6
    secco = rampa(suolo(d, "SMOIS", i), 0.30, 0.12)
    pioggia = np.sum(_pioggia_oraria(d, i), axis=0)
    return 100.0 * np.cbrt(rampa(vpd, 0.8, 3.0) * (0.3 + 0.7 * rampa(vento, 5, 35)) * secco) * (1.0 - rampa(pioggia, 0.5, 5.0))


PARAMETRI = [
    {"id": "tempo", "titolo": "Che tempo fa: cielo, nebbia, pioviggine, pioggia", "unita": "", "calcola": tempo_previsto, "passo": 1, "inizio": 1,
     "serve": "NUVT",
     "classi": {"bordi": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5],
                "colori": ["#fff3b0", "#d9ecf7", "#b8c4cc", "#8a959c", "#cfc6b8", "#9b9488", "#8fd0c8", "#5aa9e6", "#1f5fbf", "#b0207a", "#ffffff"],
                "etichette": ["sereno", "poco nuvoloso", "nuvoloso", "coperto", "foschia", "nebbia", "pioviggine", "pioggia debole", "pioggia", "temporale", "neve"],
                "nascondi": set()},
     "scala": 1, "unita_dato": "", "etichetta_dato": "Tempo previsto",
     "nota": "sintesi di nuvole, visibilità, pioviggine, pioggia, temporali e neve"},
    {"id": "temperatura", "titolo": "Temperatura a 2 m", "unita": "°C", "calcola": lambda d, i: d["T2"][i] - 273.15,
     "cmap": "RdYlBu_r", "limiti": "auto", "passo": 3, "inizio": 0, "passo_isolinee": 2, "isolinee": True},
    {"id": "vento", "titolo": "Vento a 10 m", "unita": "km/h", "calcola": lambda d, i: np.hypot(d["U10"][i], d["V10"][i]) * 3.6,
     "cmap": "vento_mn", "limiti": (0, 60), "passo": 3, "inizio": 0, "frecce": True},
    {"id": "umidita", "titolo": "Umidità relativa a 2 m", "unita": "%", "calcola": lambda d, i: rh2(d)[i],
     "cmap": "YlGnBu", "limiti": (20, 100), "passo": 3, "inizio": 0},
    {"id": "pressione", "titolo": "Pressione ridotta al livello del mare", "unita": "hPa",
     "calcola": lambda d, i: pressione_mare(d)[i], "cmap": "Spectral_r", "limiti": "auto", "passo": 3, "inizio": 0, "isolinee": True},
    p_pioggia(1), p_pioggia(3), p_pioggia(6), p_pioggia(12), p_pioggia(24), p_pioggia(0),
    {"id": "disagio", "titolo": "Disagio da freddo o da caldo", "unita": "", "calcola": disagio_termico, "passo": 3, "inizio": 0,
     "classi": {"bordi": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
                "colori": ["#5e3c99", "#2c7bb6", "#74add1", "#abd9e9", "#a6d96a", "#fee08b", "#f46d43", "#a50026"],
                "etichette": CLASSI_DISAGIO, "nascondi": set()},
     "scala": 1, "unita_dato": "", "etichetta_dato": "Disagio da freddo o da caldo",
     "nota": "classi ricavate dalla temperatura percepita: vento che raffredda quando fa freddo, umidità che appesantisce quando fa caldo"},
    {"id": "t_superficie", "titolo": "Temperatura della superficie (terreno, prato, asfalto)", "unita": "°C",
     "calcola": lambda d, i: d["TSK"][i] - 273.15, "cmap": "RdYlBu_r", "limiti": "auto", "passo": 1, "inizio": 0, "serve": "TSK",
     "nota": "temperatura della pelle del suolo: di notte con cielo sereno scende molto sotto quella dell'aria"},
    {"id": "inversione", "titolo": "Inversione termica nei primi 200 m", "unita": "°C",
     "calcola": lambda d, i: d["T200M"][i] - d["T2"][i], "cmap": "RdBu_r", "limiti": (-6, 6), "passo": 1, "inizio": 0, "serve": "T200M",
     "nota": "temperatura a 200 m dal suolo meno quella a 2 m: rosso = inversione (più caldo in alto, aria ferma e fredda nelle valli), blu = normale calo con la quota"},
    {"id": "tdew", "titolo": "Punto di rugiada a 2 m", "unita": "°C", "calcola": lambda d, i: punto_rugiada(d)[i],
     "cmap": "YlGnBu", "limiti": "auto", "passo": 3, "inizio": 0, "isolinee": True},
    {"id": "nuv_totale", "titolo": "Nuvolosità totale (dal modello)", "unita": "%", "calcola": lambda d, i: d["NUVT"][i],
     "cmap": "Greys", "limiti": (0, 100), "passo": 3, "inizio": 0, "serve": "NUVT",
     "nota": "copertura del cielo ricavata da acqua e ghiaccio delle nuvole in tutta la colonna d'aria"},
    {"id": "nuv_bassa", "titolo": "Nuvole basse (sotto 700 hPa, circa 3000 m)", "unita": "%", "calcola": lambda d, i: d["NUVB"][i],
     "cmap": "Greys", "limiti": (0, 100), "passo": 3, "inizio": 0, "serve": "NUVB"},
    {"id": "nuv_media", "titolo": "Nuvole medie (700-400 hPa)", "unita": "%", "calcola": lambda d, i: d["NUVM"][i],
     "cmap": "Greys", "limiti": (0, 100), "passo": 3, "inizio": 0, "serve": "NUVM"},
    {"id": "nuv_alta", "titolo": "Nuvole alte (sopra 400 hPa, circa 7000 m)", "unita": "%", "calcola": lambda d, i: d["NUVA"][i],
     "cmap": "Greys", "limiti": (0, 100), "passo": 3, "inizio": 0, "serve": "NUVA"},
    {"id": "delta_t24", "titolo": "Variazione di temperatura rispetto a 24 ore prima", "unita": "°C",
     "calcola": lambda d, i: d["T2"][i] - d["T2"][i - 24], "cmap": "RdBu_r", "limiti": (-10, 10), "passo": 3, "inizio": 24, "isolinee": False,
     "nota": "temperatura a 2 m adesso meno quella della stessa ora del giorno prima: rosso = più caldo, blu = più freddo"},
    {"id": "radiazione", "titolo": "Radiazione solare al suolo", "unita": "W/m²", "calcola": lambda d, i: d["SWDOWN"][i],
     "cmap": "YlOrRd", "limiti": (0, 900), "passo": 3, "inizio": 0},
    {"id": "neve_24h", "titolo": "Neve nelle ultime 24 ore", "unita": "mm", "calcola": lambda d, i: d["SNOWNC"][i] - d["SNOWNC"][i - 24],
     "classi": classi_neve([0.1, 0.5, 1, 2, 5, 10, 20, 40]), "passo": 3, "inizio": 24, "serve": "SNOWNC",
     "nota": "mm di acqua equivalente: circa 10 cm di neve fresca per ogni 10 mm"},
    {"id": "tipo_prec", "titolo": "Tipo di precipitazione", "unita": "", "calcola": tipo_precipitazione, "passo": 1, "inizio": 1,
     "serve": "AFUS", "classi": {"bordi": [0.5, 1.5, 2.5, 3.5, 4.5],
                                 "colori": ["#ffffff", "#2a6cc7", "#9b59d0", "#6fd3ee", "#e03c8a", "#f2a31b"],
                                 "etichette": ["nessuna", "pioggia", "mista", "neve", "gelicidio", "granuli"], "nascondi": {0}},
     "scala": 1, "unita_dato": "", "etichetta_dato": "Tipo di precipitazione",
     "nota": "dalla temperatura di bulbo umido lungo tutta la colonna d'aria; mostrato dove cade almeno 0,1 mm in un'ora"},
    {"id": "quota_neve", "titolo": "Quota neve", "unita": "m", "calcola": lambda d, i: d["ZNEVE"][i],
     "cmap": "RdYlBu_r", "limiti": (0, 3500), "passo": 3, "inizio": 0, "serve": "ZNEVE", "isolinee": True, "passo_isolinee": 250, "levigature": 6,
     "nota": "quota più bassa a cui un fiocco arrivato dall'alto resta neve (bulbo umido ≤ 2 °C e fusione sopra di lui sotto la soglia di Bourgouin)"},
    {"id": "zero_termico", "titolo": "Zero termico (isoterma 0 °C)", "unita": "m", "calcola": lambda d, i: d["ZT0"][i],
     "cmap": "RdYlBu_r", "limiti": "auto", "isolinee": True, "passo_isolinee": 100, "levigature": 6, "passo": 3, "inizio": 0, "serve": "ZT0",
     "nota": "quota sopra la quale la temperatura dell'aria è sotto 0 °C (non coincide con la quota neve)"},
    {"id": "t850", "titolo": "Temperatura a 850 hPa (circa 1500 m)", "unita": "°C", "calcola": lambda d, i: d["T850"][i],
     "cmap": "RdYlBu_r", "limiti": "auto", "passo": 3, "inizio": 0, "serve": "T850", "isolinee": True},
    {"id": "t500", "titolo": "Temperatura a 500 hPa (circa 5500 m)", "unita": "°C", "calcola": lambda d, i: d["T500"][i],
     "cmap": "RdYlBu_r", "limiti": "auto", "passo": 3, "inizio": 0, "serve": "T500", "isolinee": True, "zero_colori": -30},
    {"id": "z500", "titolo": "Geopotenziale a 500 hPa", "unita": "dam", "calcola": lambda d, i: d["Z500"][i],
     "cmap": "Spectral_r", "limiti": "auto", "passo": 3, "inizio": 0, "serve": "Z500", "isolinee": True,
     "nota": "forma dell'atmosfera in quota: vallate (basso) e promontori (alto) che guidano il tempo"},
    {"id": "vento_850", "titolo": "Vento a 850 hPa (circa 1500 m)", "unita": "km/h", "calcola": lambda d, i: np.hypot(d["U850"][i], d["V850"][i]) * 3.6,
     "cmap": "vento_mn", "limiti": (0, 120), "passo": 3, "inizio": 0, "serve": "U850", "frecce": ("U850", "V850"), "scala_frecce": 250},
    {"id": "vento_700", "titolo": "Vento a 700 hPa (circa 3000 m)", "unita": "km/h", "calcola": lambda d, i: np.hypot(d["U700"][i], d["V700"][i]) * 3.6,
     "cmap": "vento_mn", "limiti": (0, 150), "passo": 3, "inizio": 0, "serve": "U700", "frecce": ("U700", "V700"), "scala_frecce": 300},
    {"id": "vento_500", "titolo": "Vento a 500 hPa (circa 5500 m)", "unita": "km/h", "calcola": lambda d, i: np.hypot(d["U500"][i], d["V500"][i]) * 3.6,
     "cmap": "vento_mn", "limiti": (0, 200), "passo": 3, "inizio": 0, "serve": "U500", "frecce": ("U500", "V500"), "scala_frecce": 400},
    {"id": "vento_guida", "titolo": "Vento che guida i temporali (850-500 hPa)", "unita": "km/h", "calcola": lambda d, i: np.hypot(d["USTEER"][i], d["VSTEER"][i]) * 3.6,
     "cmap": "vento_mn", "limiti": (0, 120), "passo": 3, "inizio": 0, "serve": "USTEER", "frecce": ("USTEER", "VSTEER"), "scala_frecce": 250,
     "nota": "media pesata del vento tra 850 e 500 hPa: la direzione verso cui si spostano le celle temporalesche"},
    {"id": "vento_max24", "titolo": "Vento massimo orario nelle 24 ore", "unita": "km/h",
     "calcola": lambda d, i: finestra(np.hypot(d["U10"], d["V10"]) * 3.6, i, 24, np.max),
     "cmap": "vento_mn", "limiti": (0, 80), "passo": 3, "inizio": 24},
    {"id": "pioggia_intensita24", "titolo": "Intensità massima di pioggia in 24 ore", "unita": "mm/h",
     "calcola": lambda d, i: np.max(np.diff(uscite.pioggia(d)[i - 24:i + 1], axis=0), axis=0),
     "classi": classi_pioggia(PIOGGIA[1]), "passo": 3, "inizio": 24,
     "nota": "la pioggia oraria più forte caduta nelle 24 ore fino a quell'ora"},
    {"id": "bagnatura", "titolo": "Ore di bagnatura delle foglie (ultime 24 ore)", "unita": "ore", "calcola": ore_bagnatura_24,
     "cmap": "GnBu", "limiti": (0, 24), "passo": 3, "inizio": 24, "terra": True,
     "nota": "ore con umidità almeno 90 % o pioggia: le foglie restano bagnate"},
    {"id": "rischio_funghi_colture", "titolo": "Rischio malattie fungine delle colture (ultime 24 ore)", "unita": "ore",
     "calcola": ore_rischio_funghi_24, "cmap": "YlOrRd", "limiti": (0, 24), "passo": 3, "inizio": 24, "terra": True,
     "nota": "ore con foglie bagnate e temperatura tra 10 e 25 °C (peronospora, ticchiolatura, botrite): più ore, più rischio"},
    {"id": "funghi", "titolo": "Meteo funghi autunnali e primaverili (porcini)", "unita": "indice 0-100", "calcola": favorevolezza_funghi,
     "cmap": "YlGn", "limiti": (0, 100), "passo": 3, "inizio": 24, "serve": "TSLB", "terra": True,
     "nota": "temperatura e umidità del suolo, umidità dell'aria, gelo e vento: dice dove il tempo è adatto ai funghi, non dove ci sono i boschi"},
    {"id": "escursione", "titolo": "Escursione termica nelle ultime 24 ore", "unita": "°C", "calcola": escursione_24, "cmap": "YlOrBr", "limiti": (0, 20), "passo": 3, "inizio": 24, "terra": True},
    {"id": "ore_caldo", "titolo": "Ore sopra 30 °C (ultime 24 ore)", "unita": "ore", "calcola": ore_caldo_24, "cmap": "YlOrRd", "limiti": (0, 24), "passo": 3, "inizio": 24, "terra": True},
    {"id": "ore_sole", "titolo": "Ore di sole forte (ultime 24 ore)", "unita": "ore", "calcola": ore_sole_24, "cmap": "YlOrBr", "limiti": (0, 12), "passo": 3, "inizio": 24,
     "nota": "ore con radiazione solare sopra 120 W/m²"},
    {"id": "energia_solare", "titolo": "Energia solare (ultime 24 ore)", "unita": "kWh/m²", "calcola": energia_solare_24, "cmap": "YlOrRd", "limiti": (0, 8), "passo": 3, "inizio": 24,
     "nota": "utile per il fotovoltaico: energia che arriva su un metro quadro orizzontale"},
    {"id": "ghiaccio_strade", "titolo": "Rischio ghiaccio su strade (ore, ultime 24 ore)", "unita": "ore", "calcola": ore_ghiaccio_stradale_24, "cmap": "PuBu", "limiti": (0, 12), "passo": 3, "inizio": 24, "serve": "TSK",
     "nota": "ore con superficie a 0 °C o meno e bagnata, quindi ghiaccio probabile su asfalto e piazzali"},
    {"id": "bilancio_idrico", "titolo": "Bilancio idrico (pioggia meno evapotraspirazione, 24 ore)", "unita": "mm", "calcola": bilancio_idrico_24, "cmap": "BrBG", "limiti": (-6, 6), "passo": 3, "inizio": 24, "terra": True,
     "nota": "positivo: il terreno guadagna acqua; negativo: si asciuga e serve irrigare"},
    {"id": "trattamenti", "titolo": "Ore adatte ai trattamenti (ultime 24 ore)", "unita": "ore", "calcola": ore_trattamento_24, "cmap": "YlGn", "limiti": (0, 24), "passo": 3, "inizio": 24, "terra": True,
     "nota": "vento sotto 15 km/h, nessuna pioggia nell'ora e in quella prima, temperatura tra 5 e 28 °C"},
    {"id": "praticabilita", "titolo": "Stato del terreno: fango, umido o asciutto", "unita": "", "calcola": praticabilita_suolo, "passo": 3, "inizio": 0, "serve": "SMOIS", "terra": True,
     "classi": {"bordi": [0.5, 1.5, 2.5], "colori": ["#7a4a1f", "#c08a4a", "#e8d27a", "#7cc46b"], "etichette": ["fango", "molto umido", "umido", "asciutto"], "nascondi": set()},
     "scala": 1, "unita_dato": "", "etichetta_dato": "Stato del terreno",
     "nota": "acqua nei primi 10 cm del suolo e pioggia degli ultimi 3 giorni"},
    {"id": "raccolta_olive", "titolo": "Raccolta delle olive: si può raccogliere?", "unita": "", "calcola": raccolta_olive, "passo": 3,
     "inizio": 6, "serve": "SMOIS", "terra": True,
     "classi": {"bordi": [0.5, 1.5, 2.5], "colori": ["#5b6b8c", "#e8a33a", "#d9e27a", "#3f9e4a"], "etichette": ["no (piove)", "sconsigliata", "possibile", "ottima"], "nascondi": set()},
     "scala": 1, "unita_dato": "", "etichetta_dato": "Raccolta olive",
     "nota": "niente pioggia, foglie asciutte, terreno non fangoso, aria non troppo umida, vento non forte"},
    {"id": "occhio_pavone", "titolo": "Occhio di pavone dell'olivo: rischio di infezione (24 ore)", "unita": "", "calcola": occhio_pavone, "passo": 3,
     "inizio": 24, "terra": True,
     "classi": {"bordi": [0.5, 1.5, 2.5], "colori": ["#ffffff", "#f6e27a", "#f08a24", "#c0392b"], "etichette": ["nullo", "basso", "medio", "alto"], "nascondi": {0}},
     "scala": 1, "unita_dato": "", "etichetta_dato": "Occhio di pavone",
     "nota": "ore con foglie bagnate e temperatura tra 8 e 24 °C nelle ultime 24 ore (6, 12, 18 ore = basso, medio, alto)"},
    {"id": "bucato", "titolo": "Bucato all'aperto: si asciuga?", "unita": "", "calcola": bucato, "passo": 3, "inizio": 1, "terra": True,
     "classi": {"bordi": [0.5, 1.5, 2.5], "colori": ["#5b6b8c", "#c9d3dc", "#9fd0ef", "#f2c230"], "etichette": ["piove", "lentamente", "discretamente", "velocemente"], "nascondi": set()},
     "scala": 1, "unita_dato": "", "etichetta_dato": "Bucato",
     "nota": "aria secca, vento e sole fanno asciugare; con la pioggia no"},
    {"id": "peronospora", "titolo": "Rischio peronospora (vite e altre colture)", "unita": "", "calcola": peronospora, "passo": 3, "inizio": 24, "terra": True,
     "classi": {"bordi": [0.5, 1.5, 2.5], "colori": ["#ffffff", "#f6e27a", "#f08a24", "#c0392b"], "etichette": ["nullo", "basso", "medio", "alto"], "nascondi": {0}},
     "scala": 1, "unita_dato": "", "etichetta_dato": "Rischio peronospora",
     "nota": "versione semplificata della regola dei tre dieci: temperatura, pioggia e ore di foglie bagnate nelle 24 ore"},
    {"id": "mosca_olivo", "titolo": "Mosca dell'olivo: condizioni favorevoli", "unita": "indice 0-100", "calcola": mosca_olivo, "cmap": "YlOrRd", "limiti": (0, 100), "passo": 3, "inizio": 24, "terra": True,
     "nota": "temperatura e umidità delle 24 ore: la mosca è attiva tra 20 e 30 °C con aria non secca, ferma sopra 34 °C e sotto 10 °C"},
    {"id": "incendi", "titolo": "Pericolo di incendi (condizioni del momento)", "unita": "indice 0-100", "calcola": pericolo_incendi, "cmap": "YlOrRd", "limiti": (0, 100), "passo": 3, "inizio": 24, "serve": "SMOIS", "terra": True,
     "nota": "aria secca, vento, suolo asciutto e nessuna pioggia nelle 24 ore (non conosce i mesi di siccità precedenti)"},
    {"id": "funghi_estivi", "titolo": "Meteo funghi estivi (porcini estivi, finferli)", "unita": "indice 0-100", "calcola": lambda d, i: favorevolezza_funghi(d, i, (10, 15, 23, 28)),
     "cmap": "YlGn", "limiti": (0, 100), "passo": 3, "inizio": 24, "serve": "TSLB", "terra": True,
     "nota": "come l'indice generale ma con suolo ideale tra 15 e 23 °C"},
    {"id": "temporali", "titolo": "Probabilità di temporali", "unita": "%", "calcola": indice_temporali, "cmap": "YlOrRd",
     "limiti": (5, 90), "passo": 1, "inizio": 1, "serve": "CAPE",
     "nota": "indice MeteoNerola: instabilità (CAPE e gradiente in quota), umidità a 700 hPa, innesco (pioggia convettiva e moto verso l'alto)"},
    {"id": "cape", "titolo": "Energia dei temporali (CAPE, per esperti)", "unita": "J/kg", "calcola": lambda d, i: d["CAPE"][i],
     "cmap": "YlOrRd", "limiti": (0, 2000), "passo": 3, "inizio": 0, "serve": "CAPE"},
    {"id": "grandine", "titolo": "Rischio grandine (SHIP)", "unita": "", "calcola": ship, "passo": 3, "inizio": 0, "serve": "U500",
     "classi": {"bordi": [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3],
                "colori": ["#ffffff", "#fff3b0", "#ffd166", "#ffa94d", "#ff7043", "#e53935", "#c2185b", "#8e24aa", "#4a148c"],
                "etichette": ["< 0,1", "0,1-0,25", "0,25-0,5", "0,5-0,75", "0,75-1", "1-1,5", "1,5-2", "2-3", "> 3"], "nascondi": {0}},
     "scala": 100, "unita_dato": "", "etichetta_dato": "Indice di grandine",
     "nota": "indice SHIP (NOAA): sopra 0,5 grandine possibile, sopra 1 grandine grossa (oltre 5 cm)"},
    {"id": "et0_24h", "titolo": "Evapotraspirazione di riferimento (24 h)", "unita": "mm", "calcola": lambda d, i: np.nansum(et0_oraria(d)[i - 23:i + 1], axis=0),
     "cmap": "YlGn", "limiti": (0, 6), "passo": 3, "inizio": 24, "terra": True,
     "nota": "acqua che un prato ben irrigato perde in 24 ore (FAO-56 Penman-Monteith con i campi del modello)"},
    {"id": "tmin24", "titolo": "Temperatura minima a 2 m nelle ultime 24 ore", "unita": "°C",
     "calcola": lambda d, i: finestra(gelo(d)[0], i, 24, np.min), "cmap": "RdYlBu_r", "limiti": "auto",
     "passo": 3, "inizio": 24, "isolinee": True},
    {"id": "tmax24", "titolo": "Temperatura massima a 2 m nelle ultime 24 ore", "unita": "°C",
     "calcola": lambda d, i: finestra(gelo(d)[0], i, 24, np.max), "cmap": "RdYlBu_r", "limiti": "auto",
     "passo": 3, "inizio": 24, "isolinee": True},
    {"id": "gelata_ora", "titolo": "Brina e gelate in questo momento", "unita": "",
     "calcola": lambda d, i: gelo(d)[3][i], "passo": 3, "inizio": 0,
     "classi": {"bordi": [0.5, 1.5, 2.5, 3.5, 4.5], "colori": COLORI_GELO,
                "etichette": CLASSI_GELO, "nascondi": {0}},
     "scala": 1, "etichetta_dato": "Brina / gelata in questo momento", "nota": "brina solo se l'aria vicino al suolo è abbastanza umida da depositarla (punto di brina); con aria secca il gelo è 'secco': niente strato bianco, ghiaccia solo l'acqua già presente"},
    {"id": "gelata", "titolo": "Brina e gelate (massima nelle 24 ore)", "unita": "",
     "calcola": lambda d, i: finestra(gelo(d)[3], i, 24, np.max), "passo": 3, "inizio": 24,
     "classi": {"bordi": [0.5, 1.5, 2.5, 3.5, 4.5], "colori": COLORI_GELO,
                "etichette": CLASSI_GELO, "nascondi": {0}},
     "scala": 1, "etichetta_dato": "Brina / gelata (massima nelle 24 ore)", "nota": "classe peggiore nelle 24 ore; brina solo con aria abbastanza umida vicino al suolo, altrimenti gelo secco (ghiaccia solo l'acqua già presente)"},
    {"id": "nebbia", "titolo": "Nebbia: visibilità stimata", "unita": "",
     "calcola": lambda d, i: visibilita(d)[i], "passo": 3, "inizio": 3, "serve": "QCLOUD1",
     "classi": {"bordi": [200, 500, 1000, 5000], "colori": ["#4b4b4b", "#7d7d7d", "#b0b0b0", "#dcdcdc", "#ffffff"],
                "etichette": ["< 200 m", "200-500 m", "500-1000 m", "1-5 km", "> 5 km"], "nascondi": {4}},
     "unita_dato": "m", "etichetta_dato": "Visibilità stimata", "scala": 1, "clip": 30000,
     "nota": "stimata dall'acqua delle nubi nel primo livello del modello; nelle prime ore il modello parte senza nubi"},
    {"id": "suolo_temp", "titolo": "Temperatura del suolo (0-10 cm)", "unita": "°C",
     "calcola": lambda d, i: suolo(d, "TSLB", i) - 273.15, "cmap": "RdYlBu_r", "limiti": "auto", "passo": 3, "inizio": 0,
     "serve": "TSLB", "terra": True, "isolinee": True},
    {"id": "suolo_umidita_10", "titolo": "Umidità del suolo (0-10 cm)", "unita": "% volume",
     "calcola": lambda d, i: suolo(d, "SMOIS", i, 0) * 100, "cmap": "YlGnBu", "limiti": (5, 50), "passo": 3, "inizio": 0,
     "serve": "SMOIS", "terra": True},
    {"id": "suolo_umidita_40", "titolo": "Umidità del suolo (10-40 cm)", "unita": "% volume",
     "calcola": lambda d, i: suolo(d, "SMOIS", i, 1) * 100, "cmap": "YlGnBu", "limiti": (5, 50), "passo": 3, "inizio": 0,
     "serve": "SMOIS", "terra": True},
]


# ---------------------------------------------------------------- giornata intera (ora italiana)
_CACHE_GIORNI = {}


def giorni_locali(d):
    """{data italiana: [indici orari]} solo per i giorni coperti per intero (dalle 01 alle 23 almeno)."""
    k = id(d)
    if k not in _CACHE_GIORNI:
        _CACHE_GIORNI.clear()
        per = {}
        for i, t in enumerate(d["tempi"]):
            loc = quando(t)[1]
            per.setdefault(loc.date(), []).append((loc.hour, i))
        completi = {g: [i for _, i in v] for g, v in per.items() if min(h for h, _ in v) <= 1 and max(h for h, _ in v) >= 23 and len(v) >= 20}
        _CACHE_GIORNI[k] = completi
    return _CACHE_GIORNI[k]


def _giorno_di(d, i):
    return quando(d["tempi"][i])[1].date()


def estremo_giorno(d, i, f, prima=0):
    g = _giorno_di(d, i) - __import__("datetime").timedelta(days=prima)
    idx = giorni_locali(d).get(g)
    if not idx:
        raise IndexError("giornata incompleta")
    return f(d["T2"][idx] - 273.15, axis=0)


def frames_giorno(d, serve_prima=False):
    """Una mappa per giorno, alle 12 italiane (o all'ora piu' vicina), solo per le giornate complete."""
    gg = giorni_locali(d)
    out = []
    for g, idx in sorted(gg.items()):
        if serve_prima and (g - __import__("datetime").timedelta(days=1)) not in gg:
            continue
        out.append(min(idx, key=lambda i: abs(quando(d["tempi"][i])[1].hour - 12)))
    return out


PARAMETRI += [
    {"id": "tmax_giorno", "titolo": "Temperatura massima della giornata", "unita": "°C",
     "calcola": lambda d, i: estremo_giorno(d, i, np.max), "frames": lambda d: frames_giorno(d),
     "cmap": "RdYlBu_r", "limiti": "auto", "passo": 24, "inizio": 0, "isolinee": True, "giornata": True,
     "nota": "la temperatura più alta a 2 m tra mezzanotte e mezzanotte (ora italiana) del giorno indicato"},
    {"id": "tmin_giorno", "titolo": "Temperatura minima della giornata", "unita": "°C",
     "calcola": lambda d, i: estremo_giorno(d, i, np.min), "frames": lambda d: frames_giorno(d),
     "cmap": "RdYlBu_r", "limiti": "auto", "passo": 24, "inizio": 0, "isolinee": True, "giornata": True,
     "nota": "la temperatura più bassa a 2 m tra mezzanotte e mezzanotte (ora italiana) del giorno indicato"},
    {"id": "delta_tmax", "titolo": "Variazione della massima rispetto al giorno prima", "unita": "°C",
     "calcola": lambda d, i: estremo_giorno(d, i, np.max) - estremo_giorno(d, i, np.max, 1), "frames": lambda d: frames_giorno(d, True),
     "cmap": "RdBu_r", "limiti": (-10, 10), "passo": 24, "inizio": 0, "giornata": True,
     "nota": "massima del giorno indicato meno massima del giorno prima: rosso = pomeriggio più caldo, blu = più freddo"},
    {"id": "delta_tmin", "titolo": "Variazione della minima rispetto al giorno prima", "unita": "°C",
     "calcola": lambda d, i: estremo_giorno(d, i, np.min) - estremo_giorno(d, i, np.min, 1), "frames": lambda d: frames_giorno(d, True),
     "cmap": "RdBu_r", "limiti": (-10, 10), "passo": 24, "inizio": 0, "giornata": True,
     "nota": "minima del giorno indicato meno minima del giorno prima: rosso = notte più mite, blu = più fredda"},
]

for _p in PARAMETRI:
    _p.setdefault("unita_dato", _p["unita"])
    _p.setdefault("etichetta_dato", _p["titolo"])
    _p.setdefault("scala", 10)
    # stesse scale di colore della pagina "Mappe dei modelli"
    if _p.get("cmap") == "RdYlBu_r" and _p.get("unita") == "°C":
        _p["temp_mn"] = True
    elif _p.get("cmap") == "Greys":
        _p.update(cmap=CMAP_NUVOLE_MN, livelli=list(range(0, 101, 10)))
    elif _p["id"] == "umidita":
        _p.update(cmap=CMAP_UMIDO_MN, limiti=(0, 100), livelli=list(range(0, 101, 10)))
    elif _p["id"] == "vento":
        _p.update(livelli=[0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90, 110], limiti=(0, 110))
    elif _p["id"].startswith("raffiche") or _p["id"] == "vento_max24":
        _p.update(livelli=[0, 10, 20, 30, 40, 50, 60, 70, 80, 100, 120, 140], limiti=(0, 140))


# ---------------------------------------------------------------- utilita' di calcolo e disegno

def quando(t):
    u = datetime.strptime(t, "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
    return u, u.astimezone(ROMA)


def km(la1, lo1, la2, lo2):
    return np.hypot((la1 - la2) * 111.0, (lo1 - lo2) * 111.0 * np.cos(np.radians(la1)))


def passo_isolinee(vmin, vmax):
    for passo in (0.5, 1, 2, 4, 5, 10, 20):
        if (vmax - vmin) / passo <= 8:
            return passo
    return 20


def leviga(z, volte=2):
    """Media mobile 3x3: le linee di livello sono piu' pulite (a 1 km il campo e' molto irregolare)."""
    z = np.array(z, dtype="float64")
    for _ in range(volte):
        p = np.pad(z, 1, mode="edge")
        z = sum(p[a:a + z.shape[0], b:b + z.shape[1]] for a in range(3) for b in range(3)) / 9.0
    return z


def sovra(a, f):
    """Ingrandisce una griglia di f volte con interpolazione lineare (le mappe a classi vengono morbide, non a quadretti)."""
    a = np.asarray(a, dtype="float64")
    ny, nx = a.shape
    y = np.linspace(0, ny - 1, (ny - 1) * f + 1)
    x = np.linspace(0, nx - 1, (nx - 1) * f + 1)
    iy = np.clip(np.floor(y).astype(int), 0, ny - 2)
    ix = np.clip(np.floor(x).astype(int), 0, nx - 2)
    wy = (y - iy)[:, None]
    wx = (x - ix)[None, :]
    return (a[iy][:, ix] * (1 - wx) + a[iy][:, ix + 1] * wx) * (1 - wy) + (a[iy + 1][:, ix] * (1 - wx) + a[iy + 1][:, ix + 1] * wx) * wy


def ritaglia_dem(dem, lon0, lon1, lat0, lat1, margine=0.02):
    """Pezzo di rilievo che copre l'estensione; ritorna (quote, [lon_min, lon_max, lat_min, lat_max], passo, lon_inizio, lat_inizio)."""
    if not dem:
        return None
    for chiave in ("fine", "largo"):
        if chiave not in dem:
            continue
        z, l0, a0, passo = dem[chiave]
        ny, nx = z.shape
        if l0 <= lon0 - margine and l0 + (nx - 1) * passo >= lon1 + margine and a0 <= lat0 - margine and a0 + (ny - 1) * passo >= lat1 + margine:
            j0 = int(np.floor((lon0 - margine - l0) / passo)); j1 = int(np.ceil((lon1 + margine - l0) / passo)) + 1
            i0 = int(np.floor((lat0 - margine - a0) / passo)); i1 = int(np.ceil((lat1 + margine - a0) / passo)) + 1
            sub = z[i0:i1, j0:j1]
            return sub, passo, l0 + j0 * passo, a0 + i0 * passo
    return None


def rilievo_rgb(sub, passo, lon_ini, lat_ini):
    """Rilievo come due immagini: la base (tinta leggera per la quota, azzurrina sul mare) e le ombre/luci da sovrapporre
    ai colori (luce da nord-ovest)."""
    lat = lat_ini + np.arange(sub.shape[0]) * passo
    dy = passo * 111000.0
    dx = passo * 111000.0 * np.cos(np.radians(lat))[:, None]
    z = sub.astype("float64")
    gy = np.gradient(z, dy, axis=0)
    gx = np.gradient(z, axis=1) / dx
    ve = 1.6   # esagerazione verticale: i rilievi si leggono meglio
    pend = np.arctan(ve * np.hypot(gx, gy))
    esp = np.arctan2(gy, -gx)
    zen, az = np.radians(45.0), np.radians(315.0)
    hs = np.clip(np.cos(zen) * np.cos(pend) + np.sin(zen) * np.sin(pend) * np.cos(az - esp), 0, 1)
    piano = np.cos(zen)
    quota = np.clip(z / 1600.0, 0, 1)
    basso = np.array([1.0, 1.0, 1.0])            # terra bianca come nelle "Mappe dei modelli" del sito
    alto = np.array([0.93, 0.93, 0.93])
    base = basso[None, None, :] * (1 - quota[..., None]) + alto[None, None, :] * quota[..., None]
    base = np.where((z <= 0)[..., None], np.array(COLORE_MARE_MN)[None, None, :], base)
    ombra = np.clip((piano - hs) / piano, 0, 1) * 0.5      # versante in ombra: nero trasparente
    luce = np.clip((hs - piano) / (1 - piano), 0, 1) * 0.25  # versante illuminato: bianco trasparente
    ov = np.zeros(z.shape + (4,))
    ov[..., :3] = np.where((hs < piano)[..., None], 0.0, 1.0)
    ov[..., 3] = np.where(hs < piano, ombra, luce)
    return np.clip(base, 0, 1), ov


CAPOLUOGHI = [("Rieti", "RI", 42.404, 12.857), ("Roma", "RM", 41.893, 12.483), ("Viterbo", "VT", 42.417, 12.105),
              ("Latina", "LT", 41.467, 12.903), ("Frosinone", "FR", 41.640, 13.343), ("Terni", "TR", 42.563, 12.643),
              ("Perugia", "PG", 43.112, 12.389), ("L'Aquila", "AQ", 42.350, 13.399), ("Teramo", "TE", 42.659, 13.704),
              ("Pescara", "PE", 42.464, 14.214), ("Ascoli Piceno", "AP", 42.854, 13.575), ("Macerata", "MC", 43.300, 13.453),
              ("Fermo", "FM", 43.160, 13.719), ("Ancona", "AN", 43.617, 13.516), ("Chieti", "CH", 42.351, 14.168),
              ("Campobasso", "CB", 41.560, 14.668), ("Isernia", "IS", 41.593, 14.233), ("Caserta", "CE", 41.073, 14.333),
              ("Napoli", "NA", 40.852, 14.268), ("Grosseto", "GR", 42.760, 11.113), ("Siena", "SI", 43.318, 11.331),
              ("Arezzo", "AR", 43.463, 11.880)]


def candidati_capoluoghi(lat, lon):
    """Nerola e le sigle dei capoluoghi di provincia dentro la mappa (per la mappa a 3 km)."""
    out = [{"nome": "Nerola", "lat": NEROLA[0], "lon": NEROLA[1], "pop": 0, "sede": True, "quota": None}]
    for nome, sigla, la, lo in CAPOLUOGHI:
        if lat.min() + 0.03 < la < lat.max() - 0.03 and lon.min() + 0.04 < lo < lon.max() - 0.04:
            out.append({"nome": nome, "sigla": sigla, "lat": la, "lon": lo, "pop": 0, "sede": True, "quota": None})
    return out


PROVINCE_LAZIO = {"RM": "Roma", "VT": "Viterbo", "RI": "Rieti", "LT": "Latina", "FR": "Frosinone"}


def elenco_luoghi(sf, lat, lon, cand):
    """Per il meteogramma: TUTTI i comuni del Lazio dentro la zona del modello (con la provincia),
    piu' i paesi gia' scelti per la mappa. Nerola sempre presente."""
    out, visti = [], set()
    def metti(p_, prov):
        chiave = (p_["nome"], round(p_["lat"], 2), round(p_["lon"], 2))
        if chiave in visti or p_["nome"] in {o["nome"] for o in out if o["prov"] == prov}:
            return
        visti.add(chiave)
        out.append({"nome": p_["nome"], "lat": round(p_["lat"], 4), "lon": round(p_["lon"], 4),
                    "quota": p_.get("quota"), "prov": prov})
    metti({"nome": "Nerola", "lat": NEROLA[0], "lon": NEROLA[1], "quota": None}, "RM")
    for p_ in sf.get("paesi", []):
        if not (lat.min() < p_["lat"] < lat.max() and lon.min() < p_["lon"] < lon.max()):
            continue
        if p_.get("prov") in PROVINCE_LAZIO and (p_.get("sede") or p_.get("pop", 0) >= 800):
            metti(p_, p_["prov"])
    for p_ in cand[:150]:                         # paesi fuori dal Lazio (es. Umbria) gia' usati sulla mappa
        metti(p_, p_.get("prov") if p_.get("prov") in PROVINCE_LAZIO else "")
    return out


def candidati(sf, lat, lon, vicini):
    """Paesi dentro la mappa, in ordine di importanza. Nerola e' sempre il primo."""
    elenco = [{"nome": "Nerola", "lat": NEROLA[0], "lon": NEROLA[1], "pop": 0, "sede": True, "quota": None}]
    dentro = []
    for p in sf.get("paesi", []):
        if lat.min() + 0.015 < p["lat"] < lat.max() - 0.015 and lon.min() + 0.02 < p["lon"] < lon.max() - 0.02 and p["nome"] != "Nerola" \
                and len(p["nome"]) <= 16:
            dentro.append(p)
    if vicini:
        grandi = sorted([p for p in dentro if p["pop"] >= 20000], key=lambda p: -p["pop"])
        altri = sorted([p for p in dentro if p["pop"] < 20000], key=lambda p: (not p["sede"], km(p["lat"], p["lon"], *NEROLA)))
        elenco += grandi + altri
    else:
        elenco += sorted([p for p in dentro if p["sede"] or p["pop"] >= 3000], key=lambda p: -p["pop"])
    visti, out = set(), []
    for p in elenco:
        if p["nome"] not in visti:
            visti.add(p["nome"])
            out.append(p)
    return out


def posiziona_etichette(cand, lon, lat, massimo, piccolo=True):
    """Sceglie quali nomi scrivere e dove, in modo che non si sovrappongano. Ritorna [(nome, lat, lon, dx, dy, ha, va)]."""
    fig = plt.figure(figsize=FIG, dpi=DPI)
    ax = fig.add_axes(AREA_MAPPA)
    ax.set_xlim(lon.min(), lon.max())
    ax.set_ylim(lat.min(), lat.max())
    ax.set_aspect("auto")
    ax.apply_aspect()
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    occupati, scelte = [], []
    ass = ax.get_window_extent()

    def sovrappone(bb):
        return any(bb.overlaps(o) for o in occupati) or not (ass.x0 <= bb.x0 and bb.x1 <= ass.x1 and ass.y0 <= bb.y0 and bb.y1 <= ass.y1)

    posizioni = [(5, 4, "left", "bottom"), (5, -4, "left", "top"), (-5, 4, "right", "bottom"), (-5, -4, "right", "top"),
                 (0, 7, "center", "bottom"), (0, -7, "center", "top")]
    for p in cand:
        if len(scelte) >= massimo:
            break
        px, py = ax.transData.transform((p["lon"], p["lat"]))
        grande = p["nome"] == "Nerola"
        marcatore = matplotlib.transforms.Bbox.from_bounds(px - 4, py - 4, 8, 8)
        if any(marcatore.overlaps(o) for o in occupati):
            continue
        for dx, dy, ha, va in posizioni:
            testo = p.get("sigla") or p["nome"]
            t = ax.annotate(testo, (p["lon"], p["lat"]), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va,
                            fontsize=9.5 if grande else (7.5 if piccolo else 9), fontweight="bold")
            bb = t.get_window_extent(rend)
            bb = matplotlib.transforms.Bbox.from_extents(bb.x0 - 4, bb.y0 - 3, bb.x1 + 4, bb.y1 + 3)
            t.remove()
            if not sovrappone(bb):
                occupati += [bb, marcatore]
                scelte.append((testo, p["lat"], p["lon"], dx, dy, ha, va))
                break
    plt.close(fig)
    return scelte


def disegna_sfondo(ax, sfondo, sul_rilievo, dettaglio=True):
    def linee(chiave, **stile):
        ls = sfondo.get(chiave) or []
        if ls:
            ax.add_collection(LineCollection(ls, **stile))
    # stesso stile delle "Mappe dei modelli" del sito: confini sottili grigi, costa grigio scuro
    linee("province", colors="#3a3a3a", linewidths=0.45, alpha=0.8, zorder=3)
    linee("regioni", colors="#000000", linewidths=0.9, zorder=3)
    linee("laghi", colors="#1f5fa8", linewidths=0.6, zorder=3)
    linee("costa", colors="#000000", linewidths=1.0, zorder=3)


def disegna(d, p, i, dom, etichetta, corsa, ctx, cartella, lim):
    lon, lat = d["lon"], d["lat"]
    z = np.array(p["calcola"](d, i), dtype="float64")
    if p.get("terra") and "landmask" in d:
        z = np.where(d["landmask"] > 0.5, z, np.nan)
    fig = plt.figure(figsize=FIG, facecolor="white")
    ax = fig.add_axes(AREA_MAPPA)
    cax = fig.add_axes(AREA_LEGENDA)
    ax.set_facecolor(COLORE_MARE_MN)
    if ctx["rilievo"] is not None:             # ombre e luci del rilievo sopra i colori (stile Meteo2)
        (_base, ombre), est = ctx["rilievo"]
        ax.imshow(ombre, extent=est, origin="lower", aspect="auto", interpolation="bilinear", zorder=1.5)
    if "landmask" in d:                        # terra bianca, mare grigio-azzurro (dove il campo non ha colore)
        terra = np.where(np.asarray(d["landmask"]) > 0.5, 1.0, np.nan)
        ax.pcolormesh(lon, lat, terra, cmap=mcolors.ListedColormap(["white"]), vmin=0, vmax=2, shading="auto", zorder=0.5)
    f = ctx["sovra"]
    cl = p.get("classi")
    if cl:
        codice = np.digitize(sovra(z, f), cl["bordi"]).astype("float64")
        mostrate = [k for k in range(len(cl["colori"])) if k not in cl["nascondi"]]
        nuovo = {k: n for n, k in enumerate(mostrate)}
        mappa = np.full(codice.shape, np.nan)
        for k, n in nuovo.items():
            mappa[codice == k] = n
        if p.get("terra") and "landmask" in d:
            mappa[sovra(d["landmask"], f) < 0.5] = np.nan
        cmap = mcolors.ListedColormap([cl["colori"][k] for k in mostrate])
        ax.pcolormesh(sovra(lon, f), sovra(lat, f), mappa, cmap=cmap, vmin=-0.5, vmax=len(mostrate) - 0.5, shading="auto", alpha=0.85, zorder=1)
        sm = mcm.ScalarMappable(norm=mcolors.Normalize(-0.5, len(mostrate) - 0.5), cmap=cmap)
        cb = fig.colorbar(sm, cax=cax)
        cb.set_ticks(range(len(mostrate)))
        cb.set_ticklabels([cl["etichette"][k] for k in mostrate])
        cb.ax.tick_params(labelsize=9, length=0)
        if p["unita"]:
            cb.set_label(p["unita"])
    else:
        vmin, vmax = lim[p["id"]] if p.get("limiti") == "auto" else p.get("limiti")
        if p.get("temp_mn"):
            # temperature: colore assoluto (stesso grado = stesso colore in tutte le mappe del sito), un gradino per grado
            passo_t = 1.0 if vmax - vmin <= 24 else 2.0
            liv = np.arange(np.floor(vmin / passo_t) * passo_t, np.ceil(vmax) + passo_t / 2, passo_t)   # lo 0 e' sempre un confine
            if len(liv) < 3:
                liv = np.arange(np.floor(vmin) - 1, np.ceil(vmax) + 1.5, 1.0)
            cmap_t = CMAP_TEMP_MN
            sp = -p.get("zero_colori", 0)      # a 500 hPa il "verde/azzurro" e' a -30 °C
            pos = lambda v: np.clip((np.asarray(v) + sp - LIV_TEMP[0]) / (LIV_TEMP[-1] - LIV_TEMP[0]), 0, 1)
            colori = cmap_t(pos(0.5 * (liv[:-1] + liv[1:])))
            cm_d = mcolors.ListedColormap(colori)
            cm_d.set_under(cmap_t(pos(liv[0])))
            cm_d.set_over(cmap_t(pos(liv[-1])))
            norma = mcolors.BoundaryNorm(liv, cm_d.N)
            ax.contourf(lon, lat, z, levels=liv, cmap=cm_d, norm=norma, extend="both", alpha=0.95, zorder=1)
            sm = mcm.ScalarMappable(norm=norma, cmap=cm_d)
            cb = fig.colorbar(sm, cax=cax, extend="both")
        elif p.get("livelli"):
            liv = np.array(p["livelli"], dtype=float)
            cmap_l = matplotlib.colormaps[p["cmap"]] if isinstance(p["cmap"], str) else p["cmap"]
            norma = mcolors.BoundaryNorm(liv, cmap_l.N, extend="max")
            ax.contourf(lon, lat, np.clip(z, liv[0], None), levels=liv, cmap=cmap_l, norm=norma, extend="max", alpha=0.95, zorder=1)
            sm = mcm.ScalarMappable(norm=norma, cmap=cmap_l)
            cb = fig.colorbar(sm, cax=cax, extend="max")
        else:
            ax.pcolormesh(lon, lat, z, cmap=p["cmap"], vmin=vmin, vmax=vmax, shading="auto" if np.isnan(z).any() else "gouraud", zorder=1)
            sm = mcm.ScalarMappable(norm=mcolors.Normalize(vmin, vmax), cmap=p["cmap"])
            cb = fig.colorbar(sm, cax=cax, extend="both" if p.get("limiti") != "auto" else "neither")
        cb.set_label(p["unita"], fontsize=8.5, fontweight="bold")
        cb.ax.tick_params(labelsize=7.5)
        if p.get("isolinee"):
            passo = p.get("passo_isolinee") or passo_isolinee(vmin, vmax)
            livelli = np.arange(np.ceil(vmin / passo) * passo, vmax + 1e-9, passo)
            zs = leviga(np.nan_to_num(z, nan=np.nanmean(z)), p.get("levigature", 2))
            if len(livelli) and np.nanmin(zs) < livelli.max() and np.nanmax(zs) > livelli.min():
                cs = ax.contour(lon, lat, zs, levels=livelli, colors="#1a1a1a", linewidths=[1.3 if abs(l) < 1e-9 else 0.6 for l in livelli],
                                alpha=0.8, zorder=2.5)
                testi = ax.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=7, inline=True, inline_spacing=3)
                for t in testi:
                    t.set_path_effects([pe.withStroke(linewidth=2, foreground="white")])
                    t.set_zorder(4)
    if p.get("frecce"):
        s = max(3, int(round(lon.shape[1] / 32)))      # circa 30 frecce in larghezza, qualunque sia la griglia
        uk, vk = p["frecce"] if isinstance(p["frecce"], tuple) else ("U10", "V10")
        q = ax.quiver(lon[::s, ::s], lat[::s, ::s], d[uk][i][::s, ::s], d[vk][i][::s, ::s], color="white", scale=p.get("scala_frecce", 120),
                      width=0.0035, edgecolor="#222222", linewidth=0.4, zorder=2.5)
    disegna_sfondo(ax, ctx["sfondo"], ctx["rilievo"] is not None, dettaglio=ctx["piccolo"])
    v = ctx["vista"]
    ax.set_xlim(v[0], v[1])
    ax.set_ylim(v[2], v[3])
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_color("#111111")
        s_.set_linewidth(0.8)
    for nome, la, lo, dx, dy, ha, va in ctx["etichette"]:
        ax.plot([lo], [la], marker="o", color="black", markersize=3.2, zorder=5)
        ax.text(lo, la, " " + nome, ha="left", va="center", fontsize=7.5, fontweight="bold", color="#111111", zorder=6,
                bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none", alpha=0.75))
    ax.text(0.988, 0.018, "www.meteonerola.it", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, fontweight="bold",
            color="#111111", zorder=7, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#aaaaaa", alpha=0.9))
    utc, loc = quando(d["tempi"][i])
    utc0 = quando(d["tempi"][0])[0]
    ore = int(round((utc - utc0).total_seconds() / 3600))
    c = datetime.strptime(corsa, "%Y%m%d%H")
    sx, sy, dx_, dy_, w, h = MARG
    Fw, Fh = FIG
    cax.set_position([(sx + w + 0.15) / Fw, (sy + 0.07 * h) / Fh, 0.17 / Fw, 0.86 * h / Fh])
    xr = (Fw - 0.2) / Fw
    gg = ["Lun", "Mar", "Mer", "Gio", "Ven", "Sab", "Dom"][loc.weekday()]
    mesi = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"]
    tit = p["titolo"]
    spazio = w - 1.6                 # pollici disponibili per il titolo a sinistra del nome del modello
    dim = max(10, min(14, spazio * 72 / (0.62 * len(tit))))
    x0 = sx / Fw
    xr = (sx + w) / Fw
    # come le Mappe dei modelli: titolo a sinistra, modello in blu a destra, sotto data e scadenza
    fig.text(x0, 1 - 0.25 / Fh, tit, fontsize=dim, fontweight="bold", ha="left", va="center", color="#111111")
    quando_txt = f"{gg} {loc.day} {mesi[loc.month - 1]}" + (" · giornata intera" if p.get("giornata") else f", ore {loc:%H:%M}")
    fig.text(x0, (sy + h) / Fh + 0.012, quando_txt, fontsize=10.5, ha="left", va="bottom", color="#333333")
    fig.text(xr, 1 - 0.25 / Fh, f"{NOME_MODELLO} {etichetta}", fontsize=11.5, fontweight="bold", ha="right", va="center", color="#1f4e79")
    fig.text(xr, (sy + h) / Fh + 0.012, f"+{ore}h", fontsize=10.5, fontweight="bold", ha="right", va="bottom", color="#555555")
    nota = p.get("nota", "")
    ax.text(0.012, 0.018, f"{NOME_MODELLO} {etichetta} da {NOME_FORZANTE} · corsa {c:%d/%m} {c:%H} UTC", transform=ax.transAxes, fontsize=6.3,
            color="#555555", ha="left", va="bottom", zorder=7,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="none"))
    import textwrap
    righe = textwrap.wrap(nota, 125) if nota else []
    fig.text(x0, 0.08 / Fh, "\n".join(righe[:2] + textwrap.wrap(FONTE + " · " + CREDITI, 125)), ha="left", va="bottom", fontsize=6.3, color="#8a929c")
    pos = ax.get_position()
    layout = {"asse": [round(pos.x0, 5), round(pos.y0, 5), round(pos.width, 5), round(pos.height, 5)],
              "pixel": [int(round(FIG[0] * DPI)), int(round(FIG[1] * DPI))]}
    nome_file = f"{cartella}/{utc:%Y%m%d_%H}.webp"
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, format="png")
    plt.close(fig)
    buf.seek(0)
    # formato WebP: a occhio uguale al PNG ma pesa circa un terzo (tutte le mappe devono stare sotto i 2 GB di GitHub)
    Image.open(buf).convert("RGB").save(nome_file, "WEBP", quality=80, method=5)
    return f"{utc:%Y%m%d_%H}.webp", utc, z, layout


def quantizza(z, scala=10, clip=None):
    """Numeri interi a 16 bit per la pagina web (-32768 = nessun dato)."""
    z = np.asarray(z, dtype="float64")
    if clip is not None:
        z = np.minimum(z, clip)
    q = np.round(z * scala)
    q = np.where(np.isfinite(q), np.clip(q, -32767, 32767), -32768)
    return q.astype("<i2")


def campi_serie(d):
    """Campi orari per il meteogramma di un punto qualsiasi: (id, titolo, unita, scala, array [t, y, x]).
    Un campo che chiede dati assenti (es. nel WRF corretto, che ha solo i campi principali) si salta."""
    pr = uscite.pioggia(d)
    voci = [("T2", "Temperatura a 2 m", "°C", 10, lambda: d["T2"] - 273.15),
            ("UMID", "Umidità relativa a 2 m", "%", 10, lambda: rh2(d)),
            ("VENTO", "Vento a 10 m", "km/h", 10, lambda: np.hypot(d["U10"], d["V10"]) * 3.6),
            ("PIOGGIA", "Pioggia dall'inizio", "mm", 10, lambda: pr - pr[0]),
            ("PRESS", "Pressione al livello del mare", "hPa", 10, lambda: pressione_mare(d)),
            ("TW", "Temperatura di bulbo umido", "°C", 10, lambda: gelo(d)[1]),
            ("TPRATO", "Temperatura della superficie del suolo", "°C", 10, lambda: gelo(d)[2]),
            ("TD", "Punto di rugiada", "°C", 10, lambda: punto_rugiada(d)),
            ("PERC", "Temperatura percepita", "°C", 10, lambda: temperatura_percepita(d)),
            ("NUV", "Nuvolosità", "%", 1, lambda: d["NUVT"] if "GLW" not in d and "NUVT" in d else nuvolosita(d)),
            ("RAD", "Radiazione solare", "W/m²", 1, lambda: d["SWDOWN"]),
            ("DIR", "Direzione del vento (da)", "°", 1, lambda: (270.0 - np.degrees(np.arctan2(d["V10"], d["U10"]))) % 360.0),
            ("GELO", "Classe di gelo oraria", "", 1, lambda: gelo(d)[3])]
    if "PBLH" in d:
        voci.append(("PBL", "Altezza strato limite", "m", 1, lambda: d["PBLH"]))
    if "CAPE" in d:
        voci.append(("CAPE", "CAPE", "J/kg", 1, lambda: d["CAPE"]))
    if "TSLB" in d:
        voci.append(("TSUOLO", "Temperatura del suolo 0-10 cm", "°C", 10, lambda: d["TSLB"][:, 0] - 273.15))
    if "SMOIS" in d:
        voci.append(("UMSUOLO", "Umidità del suolo 0-10 cm", "% vol", 10, lambda: d["SMOIS"][:, 0] * 100))
    elenco = []
    for cid, tit, un, sc, f in voci:
        try:
            elenco.append((cid, tit, un, sc, f()))
        except (KeyError, IndexError):
            print("serie del meteogramma saltata (mancano i dati):", cid)
    return elenco


def limiti_automatici(d, parametri, frames):
    lim = {}
    for p in parametri:
        if p.get("limiti") != "auto" or p.get("classi"):
            continue
        vals = []
        for i in frames[p["id"]]:
            z = np.asarray(p["calcola"](d, i), dtype="float64")
            if p.get("terra") and "landmask" in d:
                z = np.where(d["landmask"] > 0.5, z, np.nan)
            vals.append((np.nanmin(z), np.nanmax(z)))
        if vals:
            lo = np.floor(min(v[0] for v in vals))
            hi = np.ceil(max(v[1] for v in vals))
            lim[p["id"]] = (float(lo), float(hi if hi > lo else lo + 1))
    return lim


def meteogramma(d, corsa, destinazione):
    lat, lon = d["lat"], d["lon"]
    j = np.unravel_index(np.argmin((lat - NEROLA[0]) ** 2 + ((lon - NEROLA[1]) * np.cos(np.radians(42.1))) ** 2), lat.shape)
    t = [quando(x)[1] for x in d["tempi"]]
    t2 = d["T2"][:, j[0], j[1]] - 273.15
    umid = rh2(d)[:, j[0], j[1]]
    vento = np.hypot(d["U10"][:, j[0], j[1]], d["V10"][:, j[0], j[1]]) * 3.6
    pr = uscite.pioggia(d)[:, j[0], j[1]]
    orario = np.concatenate([[0.0], np.diff(pr)])
    p = pressione_mare(d)[:, j[0], j[1]]
    righe = 6
    fig, ax = plt.subplots(righe, 1, figsize=(11, 2.0 * righe + 1), sharex=True)
    k = 0
    ax[k].plot(t, t2, color="tab:red", label="aria 2 m")
    ax[k].plot(t, gelo(d)[2][:, j[0], j[1]], color="tab:blue", linewidth=1, linestyle=":", label="prato (stima)")
    if "TSLB" in d:
        ax[k].plot(t, d["TSLB"][:, 0, j[0], j[1]] - 273.15, color="saddlebrown", linestyle="--", label="suolo 0-10 cm")
    ax[k].axhline(0, color="0.6", linewidth=0.8)
    ax[k].legend(loc="upper right", fontsize=8)
    ax[k].set_ylabel("Temperatura (°C)")
    k += 1
    ax[k].plot(t, umid, color="tab:cyan")
    ax[k].set_ylabel("Umidità 2 m (%)")
    k += 1
    ax[k].plot(t, vento, color="tab:green")
    ax[k].set_ylabel("Vento 10 m (km/h)")
    k += 1
    ax[k].bar(t, orario, width=0.035, color="tab:blue")
    ax2 = ax[k].twinx()
    ax2.plot(t, pr - pr[0], color="navy", linewidth=1)
    ax2.set_ylabel("totale (mm)", fontsize=8)
    ax[k].set_ylabel("Pioggia oraria (mm)")
    k += 1
    ax[k].plot(t, p, color="tab:purple")
    ax[k].set_ylabel("Pressione (hPa)")
    k += 1
    if "SMOIS" in d:
        ax[k].plot(t, d["SMOIS"][:, 0, j[0], j[1]] * 100, color="tab:brown", label="0-10 cm")
        ax[k].plot(t, d["SMOIS"][:, 1, j[0], j[1]] * 100, color="tab:olive", label="10-40 cm")
        ax[k].legend(loc="upper right", fontsize=8)
        ax[k].set_ylabel("Umidità suolo (%)")
    else:
        ax[k].plot(t, d["SWDOWN"][:, j[0], j[1]], color="orange")
        ax[k].set_ylabel("Radiazione (W/m2)")
    for x in ax:
        x.grid(alpha=0.3)
        x.ticklabel_format(axis="y", useOffset=False)
    ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %H", tz=ROMA))
    ax[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 6), tz=ROMA))
    fig.autofmt_xdate()
    c = datetime.strptime(corsa, "%Y%m%d%H")
    fig.suptitle(f"Nerola (punto di griglia a {lat[j]:.3f} N, {lon[j]:.3f} E, quota modello {d['hgt'][j]:.0f} m)\n"
                 f"corsa {NOME_FORZANTE} {c:%d/%m/%Y %H} UTC, orari in ora locale", fontsize=11)
    fig.tight_layout(rect=[0, 0.025, 1, 0.94])
    fig.text(0.5, 0.005, FONTE, ha="center", fontsize=8, color="0.4")
    fig.savefig(destinazione, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uscite", required=True)
    ap.add_argument("--corsa", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sfondo", default="")
    ap.add_argument("--precedente", default="", help="indice.json pubblicato prima (per conservare l'ora di fine calcolo del modello)")
    ap.add_argument("--forzante", default="ECMWF", choices=sorted(FORZANTI))
    ap.add_argument("--domini", default="", help="es. d03:300m:333 m (vuoto = 1 km e 3 km)")
    ap.add_argument("--essenziali", action="store_true", help="solo i parametri utili ad altissima risoluzione")
    ap.add_argument("--modello", default="WRF", help="nome del modello scritto sulle mappe (WRF, MPAS...)")
    a = ap.parse_args()
    global NOME_FORZANTE, FONTE, DOMINI, PARAMETRI, NOME_MODELLO
    NOME_MODELLO = a.modello
    NOME_FORZANTE, FONTE = a.forzante, FORZANTI[a.forzante]
    if a.forzante == "MPAS":
        NOME_FORZANTE = "ECMWF"          # MPAS parte dai dati ECMWF: la "corsa" scritta sulle mappe e' quella di ECMWF
    if a.forzante == "ICON-LAM":
        NOME_FORZANTE = "ICON-EU"        # ICON-LAM parte da ICON-EU del DWD
    if a.domini:
        DOMINI = tuple(tuple(y.replace("_", " ") for y in x.split(":")) for x in a.domini.split(","))
    if a.essenziali:
        PARAMETRI = [p for p in PARAMETRI if p["id"] in ESSENZIALI]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cartella_sfondo = a.sfondo or "/nonesiste"
    sf = sfondo_mod.carica(cartella_sfondo)
    dem = sfondo_mod.carica_dem(cartella_sfondo)
    for avviso in sf.get("errori", []) + sf.get("avvisi", []):
        print("ATTENZIONE sfondo:", avviso)
    if not dem:
        print("ATTENZIONE: rilievo non disponibile, mappe senza ombreggiatura e senza quota reale")
    adesso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    elaborato = adesso
    if a.precedente and Path(a.precedente).exists():
        try:
            vecchio = json.loads(Path(a.precedente).read_text())
            if vecchio.get("corsa") == a.corsa:
                elaborato = vecchio.get("elaborato") or vecchio.get("creato") or adesso
        except Exception:  # noqa: BLE001
            pass
    indice = {"corsa": a.corsa, "forzante": NOME_FORZANTE, "creato": adesso, "elaborato": elaborato, "fonte": FONTE, "crediti": CREDITI,
              "domini": {}}
    for dom, cartella_dom, etichetta in DOMINI:
        d = uscite.carica(a.uscite, dom)
        if d is None:
            sys.exit(f"mancano i risultati di {dom}")
        n = len(d["tempi"])
        parametri = [p for p in PARAMETRI if p.get("serve") is None or p["serve"] in d]
        frames = {}
        for p in parametri:
            try:
                frames[p["id"]] = p["frames"](d) if "frames" in p else [i for i in range(p["inizio"], n, p["passo"])]
            except (KeyError, IndexError):
                frames[p["id"]] = []
        parametri = [p for p in parametri if frames[p["id"]]]
        # un parametro che chiede campi assenti (es. nel WRF corretto, che ha solo i campi principali) si salta
        buoni = []
        for p in parametri:
            try:
                p["calcola"](d, frames[p["id"]][-1])
                buoni.append(p)
            except (KeyError, IndexError):
                print("parametro saltato (mancano i dati):", p["id"])
        parametri = buoni
        lim = limiti_automatici(d, parametri, frames)
        piccolo = not etichetta.startswith("3 km")
        cand = candidati(sf, d["lat"], d["lon"], vicini=True)     # elenco completo (serve alla pagina per dire "x km da ...")
        vista = vista_di(d["lon"], d["lat"])
        imposta_geometria(vista)
        scelti = cand if piccolo else candidati_capoluoghi(d["lat"], d["lon"])
        if NOME_MODELLO != "WRF":      # MPAS e ICON-LAM: solo i capoluoghi del Lazio (nome intero) e Nerola
            scelti = [dict(c, sigla=None) for c in candidati_capoluoghi(d["lat"], d["lon"])
                      if c["nome"] == "Nerola" or c.get("sigla") in PROVINCE_LAZIO]
        etichette = posiziona_etichette(scelti, d["lon"], d["lat"], 14 if piccolo else 30, piccolo)
        if vista[1] - vista[0] > 2.0:      # stesse citta' delle Mappe dei modelli
            etichette = [(n, la, lo, 3, 0, "left", "center") for n, la, lo in CITTA_LAZIO
                         if vista[0] < lo < vista[1] and vista[2] < la < vista[3]]
        print(dom, "etichette:", len(etichette), "su", len(cand), "candidati")
        lon0, lon1, lat0, lat1 = float(d["lon"].min()), float(d["lon"].max()), float(d["lat"].min()), float(d["lat"].max())
        pezzo = ritaglia_dem(dem, lon0, lon1, lat0, lat1)
        rilievo = None
        if pezzo is not None:
            sub, passo, li, ai = pezzo
            rilievo = (rilievo_rgb(sub, passo, li, ai), [li, li + (sub.shape[1] - 1) * passo, ai, ai + (sub.shape[0] - 1) * passo])
        ctx = {"sfondo": sf, "rilievo": rilievo, "etichette": etichette, "piccolo": piccolo, "sovra": 3 if piccolo else 2, "vista": vista}
        voce = {"etichetta": etichetta, "parametri": {}}
        ny, nx = d["lat"].shape
        cart_dati = out / "dati" / cartella_dom
        cart_dati.mkdir(parents=True, exist_ok=True)
        layout = None
        for p in parametri:
            cart = out / "mappe" / cartella_dom / p["id"]
            cart.mkdir(parents=True, exist_ok=True)
            files, valori = [], []
            for i in frames[p["id"]]:
                nome, utc, z, lay = disegna(d, p, i, dom, etichetta, a.corsa, ctx, str(cart), lim)
                layout = layout or lay
                files.append({"file": f"mappe/{cartella_dom}/{p['id']}/{nome}", "valido_utc": utc.strftime("%Y-%m-%dT%H:%MZ")})
                valori.append(quantizza(z, p["scala"], p.get("clip")).reshape(-1))
            (cart_dati / f"{p['id']}.bin").write_bytes(np.stack(valori).tobytes())
            meta = {"titolo": p["titolo"], "unita": p["unita"], "immagini": files, "dati": f"dati/{cartella_dom}/{p['id']}.bin",
                    "scala": p["scala"], "unita_dato": p["unita_dato"], "etichetta_dato": p["etichetta_dato"]}
            if p.get("classi") and p["scala"] == 1 and p["unita_dato"] == "":
                meta["classi_etichette"] = [e.replace("\n", ", ") for e in p["classi"]["etichette"]]
            voce["parametri"][p["id"]] = meta
        # griglia (per trovare il punto sotto il puntatore) e serie orarie (per il meteogramma di un punto)
        np.concatenate([d["lat"].reshape(-1), d["lon"].reshape(-1), d["hgt"].reshape(-1)]).astype("<f4").tofile(cart_dati / "griglia.bin")
        campi = campi_serie(d)
        serie = np.stack([quantizza(arr, sc).reshape(arr.shape[0], -1) for _, _, _, sc, arr in campi])  # [campo, t, punto]
        np.ascontiguousarray(serie.transpose(2, 0, 1)).tofile(cart_dati / "serie.bin")                    # [punto, campo, t]
        luoghi = elenco_luoghi(sf, d["lat"], d["lon"], cand)
        voce.update({
            "layout": {**layout, "estensione": list(vista), "ny": int(ny), "nx": int(nx)},
            "griglia": f"dati/{cartella_dom}/griglia.bin",
            "serie": {"file": f"dati/{cartella_dom}/serie.bin", "n_t": n, "tempi": [quando(t)[0].strftime("%Y-%m-%dT%H:%MZ") for t in d["tempi"]],
                      "campi": [{"id": c[0], "titolo": c[1], "unita": c[2], "scala": c[3]} for c in campi]},
            "luoghi": luoghi})
        try:   # radiosondaggi virtuali (pagina sondaggi.html): se qualcosa va storto le mappe escono lo stesso
            sond = sondaggi.scrivi(a.uscite, dom, d, out, cartella_dom, a.precedente)
            if sond:
                voce["sondaggi"] = sond
        except Exception as e:  # noqa: BLE001
            print("ATTENZIONE: radiosondaggi virtuali non scritti:", e)
        indice["domini"][cartella_dom] = voce
        print(dom, "parametri:", len(parametri), "immagini:", sum(len(v["immagini"]) for v in voce["parametri"].values()))
        salva = {k: v for k, v in d.items() if k != "tempi"}
        np.savez_compressed(out / f"{dom}_tutto.npz", **salva, tempi=np.array(d["tempi"]))
        if dom == DOMINI[0][0]:
            try:
                meteogramma(d, a.corsa, str(out / "meteogramma_nerola.png"))
            except KeyError as e:
                print("meteogramma fisso non disegnato (mancano i dati):", e)
    (out / "indice.json").write_text(json.dumps(indice, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
