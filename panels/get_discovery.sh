#!/usr/bin/env bash
# Raw files of the 15 discovery panels (about 1 GB). Run from the repository root: bash panels/get_discovery.sh
O=data_raw/ts/z; mkdir -p $O
g(){ curl -sL --retry 2 -m 1800 -A "Mozilla/5.0" -o "$O/$1" "$2"; echo "$1 $(wc -c < "$O/$1")"; }
Z=https://zenodo.org/records
g pedestrian.zip "$Z/4656626/files/pedestrian_counts_dataset.zip?download=1" &
g london.zip "$Z/4656091/files/london_smart_meters_dataset_without_missing_values.zip?download=1" &
g webtraffic.zip "$Z/4656075/files/kaggle_web_traffic_dataset_without_missing_values.zip?download=1" &
g nn5.zip "$Z/4656117/files/nn5_daily_dataset_without_missing_values.zip?download=1" &
g METR-LA.csv "$Z/5146275/files/METR-LA.csv?download=1" &
g PEMS-BAY.csv "$Z/5146275/files/PEMS-BAY.csv?download=1" &
wait
g opsd.csv "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv" &
g beijing.zip "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip" &
for p in 42101 42602 WIND; do g aqs_$p.zip "https://aqs.epa.gov/aqsweb/airdata/hourly_${p}_2023.zip" & done
for s in or pa; do g usgs_$s.rdb "https://waterservices.usgs.gov/nwis/dv/?format=rdb&stateCd=$s&parameterCd=00060&statCd=00003&startDT=2012-01-01&endDT=2022-12-31&siteStatus=active" & done
wait
