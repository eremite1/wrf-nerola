#!/usr/bin/env python3
"""Scrive il namelist.input di WRF per i due domini su Nerola (3 km e 1 km).

Uso:
  namelist.py --corsa 2026102400 --da 0 --a 24 --nlev 15 --nsoil 4 > namelist.input

--corsa  e' l'inizio della previsione (AAAAMMGGHH, UTC)
--da/--a sono ore dall'inizio della corsa. Con --da maggiore di zero il calcolo
         riparte dal file di ripresa (restart) scritto dal blocco precedente.
Per real.exe si usa --da 0 --a (durata totale della previsione).
"""
import argparse
import re
import sys
from datetime import datetime, timedelta

MODELLO = """&time_control
 run_days = 0,
 run_hours = @ORE@,
 run_minutes = 0,
 run_seconds = 0,
 start_year = @SY@, @SY@,
 start_month = @SMO@, @SMO@,
 start_day = @SD@, @SD@,
 start_hour = @SH@, @SH@,
 start_minute = 00, 00,
 start_second = 00, 00,
 end_year = @EY@, @EY@,
 end_month = @EMO@, @EMO@,
 end_day = @ED@, @ED@,
 end_hour = @EH@, @EH@,
 end_minute = 00, 00,
 end_second = 00, 00,
 interval_seconds = 10800,
 input_from_file = .true., .true.,
 history_interval = 60, 60,
 frames_per_outfile = 1, 1,
 restart = @RESTART@,
 restart_interval = @RINT@,
 io_form_history = 2,
 io_form_restart = 2,
 io_form_input = 2,
 io_form_boundary = 2,
 debug_level = 0,
/
&domains
 time_step = 18,
 time_step_fract_num = 0,
 time_step_fract_den = 1,
@ADATTIVO@ max_dom = 2,
 e_we = 85, 73,
 e_sn = 85, 73,
 e_vert = 45, 45,
 p_top_requested = 5000,
 num_metgrid_levels = @NLEV@,
 num_metgrid_soil_levels = @NSOIL@,
 dx = 3000, 1000,
 dy = 3000, 1000,
 grid_id = 1, 2,
 parent_id = 0, 1,
 i_parent_start = 1, 31,
 j_parent_start = 1, 31,
 parent_grid_ratio = 1, 3,
 parent_time_step_ratio = 1, 3,
 feedback = 1,
 smooth_option = 0,
/
&physics
 mp_physics = 6, 6,
 ra_lw_physics = 4, 4,
 ra_sw_physics = 4, 4,
 radt = 10, 6,
 sf_sfclay_physics = 5, 5,
 sf_surface_physics = 2, 2,
 bl_pbl_physics = 5, 5,
 bldt = 0, 0,
 cu_physics = 0, 0,
 cudt = 0, 0,
 num_soil_layers = 4,
 num_land_cat = 21,
 surface_input_source = 1,
 sf_urban_physics = 0, 0,
 icloud = 1,
 isfflx = 1,
 ifsnow = 1,
 slope_rad = 1, 1,
 topo_shading = 1, 1,
/
&dynamics
 hybrid_opt = 2,
 w_damping = 1,
 diff_opt = 2, 2,
 km_opt = 4, 4,
 diff_6th_opt = 0, 0,
 diff_6th_factor = 0.12, 0.12,
 base_temp = 290.,
 damp_opt = 3,
 zdamp = 5000., 5000.,
 dampcoef = 0.2, 0.2,
 khdif = 0, 0,
 kvdif = 0, 0,
 non_hydrostatic = .true., .true.,
 moist_adv_opt = 1, 1,
 scalar_adv_opt = 1, 1,
 gwd_opt = 0, 0,
/
&bdy_control
 spec_bdy_width = 5,
 specified = .true., .false.,
 nested = .false., .true.,
/
&namelist_quilt
 nio_tasks_per_group = 0,
 nio_groups = 1,
/
"""


# terzo dominio (333 m su Nerola, catena "fine"): valore per ogni chiave; le altre ripetono quello del dominio 2
# Posizione (29 novembre 2026): prima partiva dalla cella 27,27 dell'1 km e Nerola finiva nell'angolo in basso a sinistra
# (il riquadro era centrato ~9 km a nord-est). Nerola e' a +1,3 km est e +3,4 km nord dal centro dei domini (42,13 N,
# 12,77 E) e l'1 km inizia a -27 km: partendo da 19,21 il riquadro di 20 km va da -9 a +11 km e da -7 a +13 km.
TERZO = {"e_we": "61", "e_sn": "61", "dx": "333.3333", "dy": "333.3333", "grid_id": "3", "parent_id": "2",
         "i_parent_start": "19", "j_parent_start": "21", "parent_grid_ratio": "3", "parent_time_step_ratio": "3",
         "radt": "2", "starting_time_step": "2", "max_time_step": "4", "min_time_step": "1",
         "specified": ".false.", "nested": ".true."}


def tre_domini(t):
    """Aggiunge il terzo dominio a ogni riga con un valore per dominio, e lo rende un annidamento a senso unico."""
    out = []
    for riga in t.splitlines():
        m = re.match(r"^( *)(\w+)( *= *)(.+?),\s*$", riga)
        if m and m.group(4).count(",") == 2:
            chiave = m.group(2)
            v2 = m.group(4).split(",")[2].strip()
            riga = f"{riga.rstrip().rstrip(',')}, {TERZO.get(chiave, v2)},"
        out.append(riga)
    t = "\n".join(out) + "\n"
    t = t.replace(" max_dom = 3,", " max_dom = 4,").replace(" feedback = 1,", " feedback = 0,")
    t = t.replace(" adaptation_domain = 3,", " adaptation_domain = 4,")
    return t


# metodi di calcolo ("fisica") per il confronto delle varianti: F1 e' quella della catena principale
# Pagella di fine novembre 2026: F1 e' la migliore sulla pioggia con tutti i modelli di partenza, F3 la peggiore sulla
# pioggia ma la migliore sul vento, F4 la migliore sulla temperatura, F2 non e' mai la migliore in niente di importante
# (sospesa; i suoi voti passati restano in pagella). Nuove prove:
#   F5 = F1 + schema dei cumuli Grell-Freitas anche a 3 km (non solo a 9 km):
#        contro la pioggia che manca (tutti i WRF ne fanno meno del radar, soprattutto nelle piogge deboli e diffuse)
#   F6 = microfisica di F1 (la migliore sulla pioggia) + strato limite ACM2 di F3 (il migliore sul vento): serve a
#        capire se il vento migliore di F3 viene dall'ACM2 senza perdere la pioggia di F1
#   G1 = F1 con il dominio esterno a 9 km grande (999 km invece di 666): le perturbazioni entrano gia' "cariche"
FISICHE = {
    "F1": {},                                                                         # WSM6, MYNN, Noah
    "F2": {"mp_physics": "8", "bl_pbl_physics": "1", "sf_sfclay_physics": "1"},       # Thompson, YSU (sospesa)
    "F3": {"mp_physics": "10", "bl_pbl_physics": "7", "sf_sfclay_physics": "1",
           "sf_surface_physics": "4"},                                                # Morrison, ACM2, Noah-MP
    "F4": {"mp_physics": "8", "bl_pbl_physics": "2", "sf_sfclay_physics": "2"},       # Thompson, MYJ
    "F5": {"cu_physics": "3"},                                                        # F1 + Grell-Freitas a 3 km
    # (la convezione bassa "shallow" a parte non serve: lo strato limite MYNN con EDMF la calcola gia' da solo,
    #  e WRF si rifiuta di partire se si attivano tutte e due)
    "F6": {"bl_pbl_physics": "7", "sf_sfclay_physics": "1"},                          # WSM6 + ACM2 + Noah
    "G1": {},                                                                         # F1, dominio esterno grande
}
GRANDE = {"G1"}                       # varianti con il dominio esterno a 9 km di 999 km (cache geo9g)
ESTERNO_GRANDE = {"e_we": "111", "e_sn": "111"}
NIDO_GRANDE = {"i_parent_start": "42", "j_parent_start": "42"}     # (111 - 28) / 2 + 1: il 3 km resta al centro
SINGOLI = {"ishallow"}                # chiavi con un valore solo (non uno per dominio)


def un_dominio(t):
    """Solo il dominio a 3 km (con il suo dominio esterno a 9 km): ogni riga per dominio tiene i primi due valori."""
    out = []
    for riga in t.splitlines():
        m = re.match(r"^( *)(\w+)( *= *)(.+?),\s*$", riga)
        if m and m.group(4).count(",") == 2:
            v = [x.strip() for x in m.group(4).split(",")]
            riga = f"{m.group(1)}{m.group(2)}{m.group(3)}{v[0]}, {v[1]},"
        out.append(riga)
    t = "\n".join(out) + "\n"
    return t.replace(" max_dom = 3,", " max_dom = 2,").replace(" adaptation_domain = 3,", " adaptation_domain = 2,")


# DOMINIO ESTERNO a 9 km (novembre 2026). Il dominio a 3 km era un quadrato di 240 km che riceveva dai bordi, ogni
# 3 ore, solo vento, temperatura e umidita': l'aria entrava senza nubi ne' pioggia e non faceva in tempo a "caricarsi"
# prima di arrivare su Nerola. Risultato: il WRF prevedeva meno di meta' della pioggia caduta. Ora il 3 km e' annidato
# in un dominio a 9 km di 666 km di lato (Italia centrale e mari vicini) che gli passa ai bordi, a ogni passo di tempo,
# anche nubi, pioggia e neve gia' formate. A 9 km i temporali non si vedono da soli: c'e' lo schema di Grell-Freitas,
# che "sa" la propria risoluzione. Il dominio esterno non viene pubblicato: lavora solo dietro le quinte.
# Scrive comunque ogni ora (non ogni 3 ore): con il passo di tempo adattivo WRF fa cadere i passi esattamente sulle ore
# di uscita solo del dominio esterno; con 3 ore le uscite orarie del 3 km scivolavano di qualche decina di secondo
# (es. 05:00:36) e l'ultima ora del blocco finiva oltre la fine della corsa: mancava un istante e la pubblicazione
# veniva bloccata (problema del 27-28 novembre 2026). I file a 9 km si cancellano subito dopo il calcolo.
ESTERNO = {"e_we": "75", "e_sn": "75", "dx": "9000", "dy": "9000", "i_parent_start": "1", "j_parent_start": "1",
           "parent_grid_ratio": "1", "parent_time_step_ratio": "1", "history_interval": "60", "radt": "9",
           "cu_physics": "3", "cudt": "0", "specified": ".true.", "nested": ".false.",
           "starting_time_step": "54", "max_time_step": "108", "min_time_step": "27", "max_step_increase_pct": "5"}
# come cambia il dominio a 3 km, che da principale diventa annidato nel 9 km (centrato: (85-1)/3 = 28 celle da 9 km)
NIDO = {"i_parent_start": "25", "j_parent_start": "25", "parent_grid_ratio": "3", "parent_time_step_ratio": "3",
        "specified": ".false.", "nested": ".true.", "max_step_increase_pct": "51"}


def con_esterno(t):
    """Mette il dominio a 9 km davanti a tutti (diventa d01; il 3 km diventa d02, l'1 km d03)."""
    out = []
    for riga in t.splitlines():
        m = re.match(r"^( *)(\w+)( *= *)(.+?),\s*$", riga)
        if m and m.group(4).count(",") == 1:
            chiave = m.group(2)
            v = [x.strip() for x in m.group(4).split(",")]
            riga = f"{m.group(1)}{chiave}{m.group(3)}{ESTERNO.get(chiave, v[0])}, {NIDO.get(chiave, v[0])}, {v[1]},"
        out.append(riga)
    t = "\n".join(out) + "\n"
    t = t.replace(" time_step = 18,", " time_step = 54,").replace(" max_dom = 2,", " max_dom = 3,")
    return t.replace(" adaptation_domain = 2,", " adaptation_domain = 3,")


def numera(t):
    """grid_id e parent_id in fila: 1, 2, 3... e 0, 1, 2... (ogni dominio e' annidato nel precedente)."""
    n = int(re.search(r"max_dom = (\d+)", t).group(1))
    t = re.sub(r"^ grid_id = .*$", " grid_id = " + ", ".join(str(i + 1) for i in range(n)) + ",", t, flags=re.M)
    return re.sub(r"^ parent_id = .*$", " parent_id = " + ", ".join(str(i) for i in range(n)) + ",", t, flags=re.M)


def con_fisica(t, codice):
    for chiave, valore in FISICHE[codice].items():
        if chiave in SINGOLI:                          # chiave nuova a valore unico: si aggiunge in fondo a &physics
            t = re.sub(r"^ *" + chiave + r" *=.*\n", "", t, flags=re.M)
            t = t.replace("&physics\n", f"&physics\n {chiave} = {valore},\n", 1)
            continue
        t = re.sub(rf"^( *{chiave} *= *)([^\n]*)$", lambda m: m.group(1) + ", ".join([valore] * m.group(2).count(",")) + ",",
                   t, flags=re.M)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corsa", required=True)
    ap.add_argument("--da", type=int, default=0)
    ap.add_argument("--a", type=int, required=True)
    ap.add_argument("--nlev", type=int, default=15)
    ap.add_argument("--nsoil", type=int, default=4)
    ap.add_argument("--fisso", action="store_true",
                    help="passo di tempo fisso (18 s e 6 s) invece di quello adattivo: si usa se l'adattivo fallisce")
    ap.add_argument("--domini", type=int, default=2, choices=(1, 2, 3), help="domini pubblicati: 1 = solo 3 km; 3 = aggiunge il dominio a 333 m su Nerola. In piu' c'e' sempre il dominio esterno a 9 km")
    ap.add_argument("--fisica", default="F1", choices=sorted(FISICHE), help="metodo di calcolo (varianti di confronto)")
    ap.add_argument("--esterno-grande", action="store_true", help="dominio esterno a 9 km grande (999 km): il WRF principale dal 23/12/2026")
    a = ap.parse_args()
    if a.a <= a.da:
        sys.exit("--a deve essere maggiore di --da")
    c = datetime.strptime(a.corsa, "%Y%m%d%H")
    inizio = c + timedelta(hours=a.da)
    fine = c + timedelta(hours=a.a)
    ore = a.a - a.da
    sost = {
        "ORE": ore,
        "SY": inizio.strftime("%Y"), "SMO": inizio.strftime("%m"), "SD": inizio.strftime("%d"), "SH": inizio.strftime("%H"),
        "EY": fine.strftime("%Y"), "EMO": fine.strftime("%m"), "ED": fine.strftime("%d"), "EH": fine.strftime("%H"),
        "RESTART": ".true." if a.da > 0 else ".false.",
        "RINT": ore * 60,          # un file di ripresa alla fine del blocco
        "NLEV": a.nlev, "NSOIL": a.nsoil,
        # passo di tempo ADATTIVO: invece di avanzare sempre di 18 s (3 km) e 6 s (1 km), WRF allunga il passo quando
        # i venti sono deboli e lo accorcia quando sono forti, restando sempre stabile (numero di Courant 1,2).
        # Con tempo normale il calcolo diventa molto piu' veloce; le uscite restano alle ore esatte.
        "ADATTIVO": "" if a.fisso else (
            " use_adaptive_time_step = .true.,\n"
            " step_to_output_time = .true.,\n"
            " target_cfl = 1.2, 1.2,\n"
            " target_hcfl = 0.84, 0.84,\n"
            " max_step_increase_pct = 5, 51,\n"
            " starting_time_step = 18, 6,\n"
            " max_time_step = 36, 12,\n"
            " min_time_step = 9, 3,\n"
            " adaptation_domain = 2,\n"),
    }
    t = MODELLO
    for k, v in sost.items():
        t = t.replace("@" + k + "@", str(v))
    if a.fisica in GRANDE or a.esterno_grande:
        ESTERNO.update(ESTERNO_GRANDE)
        NIDO.update(NIDO_GRANDE)
    t = con_esterno(t)
    if a.domini == 3:
        t = tre_domini(t)
    elif a.domini == 1:
        t = un_dominio(t)
    t = con_fisica(t, a.fisica)
    t = numera(t)
    if "@" in t:
        sys.exit("segnaposto non sostituito: " + t[t.index("@"):t.index("@") + 20])
    sys.stdout.write(t)


if __name__ == "__main__":
    main()
