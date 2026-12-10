#!/bin/bash
# Table 1 from the raw files of Li et al. (2018), then the comparison with the values of the article.
# MassGAT (ionshed, graphs, released positive model) and XCMS centWave are run on the files of both datasets; the 3D-MSNet
# peaks and the asari feature tables come from the data folder of the archive. Steps already done are skipped.
#   bash benchmark/run_table1.sh <raw folder> <data folder> [work folder, default work/table1]
# <raw folder>/TripleTOF_6600/*.mzML and <raw folder>/QE_HF/*.mzML: the 16 centroided files of Li et al. (2018).
set -euo pipefail
export LC_ALL=C LANG=C
[ $# -ge 2 ] || { echo "usage: $0 <raw folder> <data folder> [work folder]"; exit 1; }
RAW="$(cd "$1" && pwd)"
DATA="$(cd "$2" && pwd)"
mkdir -p "${3:-work/table1}"
WORK="$(cd "${3:-work/table1}" && pwd)"
B="$(cd "$(dirname "$0")" && pwd)"

for ds in TripleTOF_6600 QE_HF; do
    # file used to train 3D-MSNet, left out of every method; m/z bin of the alignment; centWave parameters (Table S2)
    if [ $ds = TripleTOF_6600 ]; then exclude=SampleA_1; bin=0.015; cw="ppm=10 mzdiff=0.01 prefilter=4,10"
    else exclude=SA1; bin=0.005; cw="ppm=5 mzdiff=0.005 prefilter=4,100"; fi
    D=$RAW/$ds; W=$WORK/$ds
    mkdir -p $W/peaks $W/aligned
    echo "== $ds: MassGAT"
    bash $B/detect.sh $D $W/massgat
    [ -f $W/peaks/massgat.tsv ] ||
        python $B/table1.py inputs --method massgat --source $W/massgat --mzml_dir $D --exclude $exclude --out $W/peaks/massgat.tsv
    echo "== $ds: XCMS"
    Rscript $B/xcms_centwave.R $D $W/xcms $cw
    [ -f $W/peaks/xcms.tsv ] ||
        python $B/table1.py inputs --method xcms --source $W/xcms --mzml_dir $D --exclude $exclude --out $W/peaks/xcms.tsv
    [ -f $W/peaks/3dmsnet.tsv ] || gzip -dc $DATA/$ds/3dmsnet.tsv.gz > $W/peaks/3dmsnet.tsv
    echo "== $ds: alignment"
    for m in massgat xcms 3dmsnet; do
        [ -f $W/aligned/${m}_maxo.csv ] || Rscript $B/align.R $W/peaks/$m.tsv $D $W/aligned/$m $bin
    done
done

python $B/table1.py table --work $WORK --data $DATA --out $WORK/table1.csv --reference $B/table1_reference.csv
