#!/bin/bash
# Stampa l'ultima corsa ICON-EU delle 00 o delle 12 UTC (AAAAMMGGHH) che arriva almeno a ORE ore ($1, default 48).
F=$(printf %03d ${1:-48})
B=https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/T/lvt1/150/lv1/74/r/
for r in $(curl -s -m 60 $B | grep -o 'href="20[^"]*T\(00\|12\)%3A00[^"]*"' | sed 's/href=//;s/"//g;s#/##' | sort -r); do
  if curl -s -m 60 "$B$r/s/" | grep -q "PT${F}H00M"; then echo $r | sed 's/%3A00//;s/[-T]//g'; exit 0; fi
done
exit 1
