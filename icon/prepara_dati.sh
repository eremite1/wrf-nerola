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
  for v in U V T P QV QC QI; do for l in $(seq 1 74); do ml $v $l $1; done; done
  for l in $(seq 1 75); do ml W $l $1; done
}
lista_iniz() {
  for v in T_G QV_S T_SNOW W_SNOW RHO_SNOW H_SNOW T_ICE H_ICE Z0; do echo "$B/$v/r/$R/s/PT000H00M.grib2"; done
  for l in 0.0 0.005 0.02 0.06 0.18 0.54 1.62 4.86 14.58; do echo "$B/T_SO/lvt1/106/lv1/$l/r/$R/s/PT000H00M.grib2"; done
  for l in 0.0 0.01 0.03 0.09 0.27 0.81 2.43 7.29; do
    echo "$B/W_SO/lvt1/106/lv1/$l/r/$R/s/PT000H00M.grib2"; echo "$B/W_SO_ICE/lvt1/106/lv1/$l/r/$R/s/PT000H00M.grib2"; done
  for l in $(seq 1 75); do ml HHL $l 000; done
}
scarica() {  # file lista -> grezzi/NNNN.grib2 (nomi univoci: sul server si chiamano tutti PTxxx.grib2)
  n=0; while read u; do n=$((n+1)); echo "$u grezzi/$(printf %05d $n).grib2"; done < $1 > $1.cop
  for giro in 1 2 3 4; do      # i file che non arrivano si riprovano (un livello mancante ferma ICON)
    while read uu ff; do [ -s "$ff" ] || echo "$uu $ff"; done < $1.cop > $1.manca
    [ -s $1.manca ] || break
    [ $giro -gt 1 ] && { echo "riprovo $(wc -l < $1.manca) file"; sleep 20; }
    xargs -P 24 -n 2 sh -c 'wget -q -T 60 -t 3 -O "$1" "$0" || rm -f "$1"' < $1.manca || true
  done
  echo "scaricati $(ls grezzi | wc -l) su $(wc -l < $1)"
}
# griglia nativa di ICON-EU: costruita dai campi CLAT/CLON pubblicati con i dati (il file della griglia 62 non e' in lib/cdo)
if [ ! -f griglia_eu.txt ]; then
  wget -q "$B/CLAT/r/$R/s/PT000H00M.grib2" -O clat.grib2; wget -q "$B/CLON/r/$R/s/PT000H00M.grib2" -O clon.grib2
  python3 $(dirname $0)/griglia_eu.py clat.grib2 clon.grib2 griglia_eu.txt
fi
porta() {  # $1 grib in, $2 griglia icon di arrivo, $3 nc out
  cdo -s -f nc4 -z zip_1 remapdis,$2 -setgrid,griglia_eu.txt $1 $3
}
GD=$(ls $G/*_DOM01.nc | grep -v latbc | grep -v parent | grep -v latlon | head -1)
GB=$(ls $G/*_latbc.grid.nc | head -1)
echo "griglia: $GD  bordi: $GB"
celle() {  # descrizione della griglia delle CELLE (triangoli, nvertex=3) di un file di griglia ICON
  cdo -s griddes $1 | awk -v out=$2 '/^# gridID/{n++} {print > ("g_" n ".txt")}'
  for f in g_*.txt; do grep -q "nvertex *= *3" $f && { cp $f $2; break; }; done; rm -f g_*.txt
  grep -E "gridsize|nvertex" $2
}
celle $GD dom.txt; celle $GB latbc.txt
GD=dom.txt; GB=latbc.txt
# --- condizioni iniziali
lista_iniz > l0.txt; lista 000 >> l0.txt
rm -rf grezzi/*; scarica l0.txt
cdo -s select,name=HHL,h grezzi/*.grib2 hhl.grib2 2>/dev/null || grib_copy -w shortName=h grezzi/*.grib2 hhl.grib2 || true
cat grezzi/*.grib2 > tutto.grib2
echo "griglie nei dati:"; cdo -s griddes tutto.grib2 | grep -E "gridtype|gridsize|number|uuid" | sort | uniq -c
grib_ls -p shortName,gridType,numberOfDataPoints,numberOfGridUsed tutto.grib2 | sort | uniq -c | sort -rn | head -30
porta tutto.grib2 $GD tmp_i.nc
echo "iniziali: istanti $(cdo -s showtimestamp tmp_i.nc 2>/dev/null)"
# campi di superficie che il nuovo open data DWD non pubblica: sul Lazio niente ghiaccio marino, neve fresca e acqua intercettata nulle
cdo -s -f nc4 -z zip_1 merge tmp_i.nc -expr,'FR_SEAICE=T_G*0;T_ICE=T_G;FRESHSNW=T_G*0;W_I=T_G*0' tmp_i.nc $OUT/iniziali_${CORSA}.nc
cdo -s -f nc4 remapdis,$GD -setgrid,griglia_eu.txt -selname,HHL tutto.grib2 hhl_bordi.nc
# --- condizioni al contorno
for f in $(seq 0 $PASSO $ORE); do
  F=$(printf %03d $f); rm -rf grezzi/*; lista $F > lf.txt
  scarica lf.txt
  cat grezzi/*.grib2 $( [ -f hhl.grib2 ] && echo hhl.grib2 ) > tutto.grib2
  porta tutto.grib2 $GD tmp_b.nc
  B0=$(date -u -d "${CORSA:0:4}-${CORSA:4:2}-${CORSA:6:2}T${CORSA:8:2}:00:00Z" +%s)
  V=$(date -u -d "@$((B0 + f * 3600))" +%Y%m%d%H)
  rm -f $OUT/latbc_${V}.nc
  # nomi dei campi esattamente come li chiama ICON (cosi' il bordo non dipende dal dizionario dei nomi)
  cdo -s -f nc4 -z zip_1 chname,wz,w,t,temp,q,qv,clwmr,qc,QI,qi,HHL,z_ifc -merge tmp_b.nc -settaxis,${V:0:4}-${V:4:2}-${V:6:2},${V:8:2}:00:00 hhl_bordi.nc $OUT/latbc_${V}.nc
  echo "bordi +$F h: $(ls grezzi | wc -l) file, nome $V, istanti nel file: $(cdo -s showtimestamp $OUT/latbc_${V}.nc 2>/dev/null) (grib: $(cdo -s showtimestamp tmp_b.nc 2>/dev/null))"
done
ls -la $OUT
