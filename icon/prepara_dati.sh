#!/bin/bash
# Scarica ICON-EU (DWD opendata, griglia regolare 0.0625°, 74 livelli) e lo porta sulla griglia ICON-LAM del Lazio.
# Uso: prepara_dati.sh CORSA(YYYYMMDDHH) ORE PASSO CARTELLA_GRIGLIA USCITA
set -e
CORSA=$1; ORE=$2; PASSO=$3; G=$4; OUT=$5
HH=${CORSA:8:2}
BASE=https://opendata.dwd.de/weather/nwp/icon-eu/grib/$HH
PRE=icon-eu_europe_regular-lat-lon
mkdir -p $OUT grezzi
lista() {  # $1 ora (FFF)
  f=$1
  for v in u v w t p qv qc qi qr qs; do for l in $(seq 1 74); do
    [ "$v" = w ] && continue
    echo "$BASE/${v}/${PRE}_model-level_${CORSA}_${f}_${l}_${v^^}.grib2.bz2"; done; done
  for l in $(seq 1 75); do echo "$BASE/w/${PRE}_model-level_${CORSA}_${f}_${l}_W.grib2.bz2"; done
}
lista_iniz() {
  for v in t_g qv_s t_snow w_snow rho_snow h_snow freshsnw fr_ice t_ice h_ice z0 w_i; do
    echo "$BASE/${v}/${PRE}_single-level_${CORSA}_000_${v^^}.grib2.bz2"; done
  for l in 0 1 3 9 27 81 243 729; do echo "$BASE/t_so/${PRE}_soil-level_${CORSA}_000_${l}_T_SO.grib2.bz2"; done
  for l in 0 1 3 9 27 81 243; do
    echo "$BASE/w_so/${PRE}_soil-level_${CORSA}_000_${l}_W_SO.grib2.bz2"
    echo "$BASE/w_so_ice/${PRE}_soil-level_${CORSA}_000_${l}_W_SO_ICE.grib2.bz2"; done
  for l in $(seq 1 75); do echo "$BASE/hhl/${PRE}_time-invariant_${CORSA}_000_${l}_HHL.grib2.bz2"; done
}
scarica() {  # file lista -> grezzi/*.grib2
  xargs -P 24 -n 1 wget -q -P grezzi < $1 || true
  ls grezzi/*.bz2 >/dev/null 2>&1 && ls grezzi/*.bz2 | xargs -P 8 -n 1 bunzip2 -f
}
porta() {  # $1 grib in, $2 griglia icon, $3 nc out
  cdo -s -f nc4 -z zip_1 remapdis,$2 -sellonlatbox,9,17,39,46 $1 $3
}
GD=$(ls $G/*_DOM01.nc | grep -v latbc | grep -v parent | grep -v latlon | head -1)
GB=$(ls $G/*_latbc.grid.nc | head -1)
echo "griglia: $GD  bordi: $GB"
# --- condizioni iniziali
lista_iniz > l0.txt; lista 000 >> l0.txt
rm -rf grezzi/*; scarica l0.txt; echo "iniziali: $(ls grezzi | wc -l) file"
cat grezzi/*HHL*.grib2 > hhl.grib2
cat grezzi/*.grib2 > tutto.grib2
porta tutto.grib2 $GD $OUT/iniziali_${CORSA}.nc
# --- condizioni al contorno
for f in $(seq 0 $PASSO $ORE); do
  F=$(printf %03d $f); rm -rf grezzi/*; lista $F > lf.txt
  scarica lf.txt
  cat grezzi/*.grib2 $( [ -f hhl.grib2 ] && echo hhl.grib2 ) > tutto.grib2
  porta tutto.grib2 $GB $OUT/bordi_${CORSA}_${F}.nc
  echo "bordi +$F h: $(ls grezzi | wc -l) file"
done
ls -la $OUT
