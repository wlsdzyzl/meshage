#!/bin/bash
find /data/guoqingzhang/meshage-results/MedSDF -mindepth 3 -maxdepth 3 -type d -name coronary_artery_right_d -exec bash -c '
for dir; do
    echo "$dir" to "$(dirname "$dir")/left_coronary_artery"
    mv "$dir" "$(dirname "$dir")/left_coronary_artery"
done
' _ {} +