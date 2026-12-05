#!/bin/bash
# Scarica ICON-EU (DWD opendata, griglia regolare 0.0625°, 74 livelli) e lo porta sulla griglia ICON-LAM del Lazio.
# Uso: prepara_dati.sh CORSA(YYYYMMDDHH) ORE PASSO CARTELLA_GRIGLIA USCITA
set -e
CORSA=$1; ORE=$2; PASSO=$3; G=$4; OUT=$5
# nuova struttura DWD (2026): weather/nwp/v1/m/icon-eu/p/VAR/[lvt1/TIPO/lv1/LIV/]r/CORSA/s/PTxxxH00M.grib2
B=https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p
R="${CORSA:0:4}-${CORSA:4:2}-${CORSA:6:2}T${CORSA:8:2}%3A00"
mkdir -p $OUT grezzi
ml() { echo "$B/$1/lvt1/150/lv1/$2/r/$R/s/PT$3H00M.grib2"; }
lista() {  # $1 ora (FFF)
  for v in U V T P QV QC QI QR QS; do for l in $(seq 1 74); do ml $v $l $1; done; done
  for l in $(seq 1 75); do ml W $l $1; done
}
lista_iniz() {
  for v in T_G QV_S T_SNOW W_SNOW RHO_SNOW H_SNOW FRESHSNW FR_ICE T_ICE H_ICE Z0 W_I SNOWC; do echo "$B/$v/r/$R/s/PT000H00M.grib2"; done
  for l in 0.0 0.005 0.02 0.06 0.18 0.54 1.62 4.86 14.58; do echo "$B/T_SO/lvt1/106/lv1/$l/r/$R/s/PT000H00M.grib2"; done
  for l in 0.0 0.01 0.03 0.09 0.27 0.81 2.43 7.29; do
    echo "$B/W_SO/lvt1/106/lv1/$l/r/$R/s/PT000H00M.grib2"; echo "$B/W_SO_ICE/lvt1/106/lv1/$l/r/$R/s/PT000H00M.grib2"; done
  for l in $(seq 1 75); do ml HHL $l 000; done
}
scarica() {  # file lista -> grezzi/NNNN.grib2 (nomi univoci: sul server si chiamano tutti PTxxx.grib2)
  n=0; while read u; do n=$((n+1)); echo "$u grezzi/$(printf %05d $n).grib2"; done < $1 > $1.cop
  xargs -P 24 -n 2 sh -c 'wget -q -O "$1" "$0" || rm -f "$1"' < $1.cop || true
  echo "scaricati $(ls grezzi | wc -l) su $(wc -l < $1)"
}
# griglia nativa di ICON-EU (i dati DWD v1 sono sulla griglia a triangoli, non su lat-lon)
if [ ! -f griglia_eu.nc ]; then
  L=$(curl -s -m 60 https://opendata.dwd.de/weather/lib/cdo/ | grep -o 'href="[^"]*"' | sed 's/href=//;s/"//g')
  echo "lib/cdo: $(echo $L | tr '\n' ' ')"
  F=$(echo "$L" | grep -i "0028" | grep -v "minimal\|lonlat\|weights" | head -1)
  [ -z "$F" ] && F=$(echo "$L" | grep -i "icon_grid.*N02" | head -1)
  echo "griglia ICON-EU: $F"
  wget -q https://opendata.dwd.de/weather/lib/cdo/$F -O g.dl
  case $F in *.bz2) bunzip2 -c g.dl > griglia_eu.nc ;; *) mv g.dl griglia_eu.nc ;; esac
fi
porta() {  # $1 grib in, $2 griglia icon di arrivo, $3 nc out
  cdo -s -f nc4 -z zip_1 remapdis,$2 -setgrid,griglia_eu.nc:1 $1 $3
}
GD=$(ls $G/*_DOM01.nc | grep -v latbc | grep -v parent | grep -v latlon | head -1)
GB=$(ls $G/*_latbc.grid.nc | head -1)
echo "griglia: $GD  bordi: $GB"
# --- condizioni iniziali
lista_iniz > l0.txt; lista 000 >> l0.txt
rm -rf grezzi/*; scarica l0.txt
cdo -s select,name=HHL,h grezzi/*.grib2 hhl.grib2 2>/dev/null || grib_copy -w shortName=h grezzi/*.grib2 hhl.grib2 || true
cat grezzi/*.grib2 > tutto.grib2
echo "griglie nei dati:"; cdo -s griddes tutto.grib2 | grep -E "gridtype|gridsize|number|uuid" | sort | uniq -c
grib_ls -p shortName,gridType,numberOfDataPoints,numberOfGridUsed tutto.grib2 | sort | uniq -c | sort -rn | head -30
cdo -s griddes griglia_eu.nc 2>/dev/null | grep -E "gridsize|number" | head; ls -la griglia_eu.nc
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
