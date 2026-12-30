#!/bin/bash
# Progress of the background experiment grid
cd "$(dirname "$0")/.."
DONE=$(awk -F, 'NR>1 && $7!=3' results/summary.csv | wc -l)
echo "grid runs completed (excl. smoke): $DONE"
echo "per model x sensor_config:"
awk -F, 'NR>1 && $7!=3 && $9!="" {print $3, $4}' results/summary.csv | sort | uniq -c | sort -k2
echo "latest runs:"
awk -F, 'NR>1 && $7!=3' results/summary.csv | tail -3
