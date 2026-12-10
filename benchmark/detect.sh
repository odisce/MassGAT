#!/bin/bash
# ionshed -> graph -> MassGAT prediction for every mzML file of a folder, one file at a time (the released model normalises
# over each batch of components, so two files must not share a batch). Each step is skipped when its output exists.
#   bash benchmark/detect.sh <mzml_dir> <work_dir>
# Output: <work_dir>/<file>/{ionshed,graphs,results}; results/*_peaks.tsv holds every node with its probability.
set -euo pipefail
export LC_ALL=C LANG=C

[ $# -eq 2 ] || { echo "usage: $0 <mzml_dir> <work_dir>"; exit 1; }
MZML_DIR="$(cd "$1" && pwd)"
mkdir -p "$2"
WORK="$(cd "$2" && pwd)"
cd "$(dirname "$0")/.."
export MASSGAT_CONFIG="$PWD/benchmark/config_detection.yaml"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

for f in "$MZML_DIR"/*.mzML; do
    name="$(basename "$f" .mzML)"
    out="$WORK/$name"
    mkdir -p "$out/mzml" "$out/ionshed" "$out/graphs" "$out/results"
    ln -sfn "$f" "$out/mzml/$name.mzML"
    echo "== $name"
    ls "$out"/ionshed/*_peak.feather > /dev/null 2>&1 || Rscript scripts/ionshed_batch_processing.R "$out/mzml" "$out/ionshed"
    ls "$out"/graphs/graph_*.pt > /dev/null 2>&1 ||
        python scripts/build_graphs.py --input_dir "$out/ionshed" --output_dir "$out/graphs" --ionization_mode positive --force
    ls "$out"/results/*_peaks.tsv > /dev/null 2>&1 ||
        python scripts/predict.py --folder "$out/graphs" --data_type real --weights weights/model_positive.pth \
            --ionshed_output_dir "$out/ionshed" --output_dir "$out/results" --min_node_prob 0 --min_graph_prob 0 \
            --ionization_mode positive
done
