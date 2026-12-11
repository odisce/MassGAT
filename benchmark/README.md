# Reproducing Table 1 of the article

This folder recomputes **Table 1** of the MassGAT article (peak detection on the spiked mixtures of Li et al., 2018) from the raw files, with the released MassGAT model, and checks the result against the published values.

MassGAT and XCMS are run from the raw files, so the scripts below show exactly how each of them was used. 3D-MSNet and asari need their own (heavy) installations: their outputs are provided in the data archive instead. All methods then go through the same xcms alignment and the same matching rule.

---

## Table of Contents
- [Requirements](#requirements)
- [Data](#data)
- [Run](#run)
- [What the scripts do](#what-the-scripts-do)
- [Outputs](#outputs)

## Requirements

The environment of the [main README](../README.md): clone the repository, then

```bash
pixi install -e cpu --locked
pixi run -e cpu install-ionshed
```

`install-ionshed` also installs xcms, which is used here for the XCMS peak detection and for the alignment. The scripts are written in bash, so on Windows run them from Git Bash (Linux is recommended).

## Data

Two folders are needed:

1. **The raw files** of Li et al. (2018): the 16 centroided mzML files from the Google Drive folder given in their article (https://drive.google.com/drive/folders/1PRDIvihGFgkmErp2fWe41UR2Qs2VY_5G), placed as follows:
    ```text
    raw/
    ├── TripleTOF_6600/
    │   ├── 20170326-960MIX_SampleA_1.mzML
    │   └── ...
    └── QE_HF/
        ├── SA1.mzML
        └── ...
    ```
    The file `SampleA_1` (`SA1` for the QE HF) was used to train 3D-MSNet, so it is left out of every method.

2. **The data folder of the archive** ([Zenodo, 10.5281/zenodo.25088636]): the ground truth of Li et al., and the outputs of the two methods that are not rerun.
    ```text
    data/
    ├── ground_truth/            tripletof.csv, qe_hf.csv
    ├── TripleTOF_6600/
    │   ├── 3dmsnet.tsv.gz       3D-MSNet peaks of each file (parameters of Table S2)
    │   └── asari/               asari 1.18.5 feature table
    └── QE_HF/                   same content
    ```

## Run

From the root of the repository:

```bash
pixi run -e cpu bash benchmark/run_table1.sh raw data
```

A third argument changes the work folder (default `work/table1`). Steps that are already done are skipped, so the command can be run again after an interruption.

The last lines compare the result with the article and end with `same values as the article`, or list the rows that differ.

On one CPU core, MassGAT takes about 2 minutes per TripleTOF 6600 file and 6 minutes per QE HF file; XCMS and the alignments take a few minutes per dataset.

## What the scripts do

| File | Content |
|---|---|
| [`run_table1.sh`](run_table1.sh) | Runs all the steps below for both datasets, then compares the result with the article |
| [`detect.sh`](detect.sh) | MassGAT on each file: ionshed segmentation, graph building and prediction with `weights/model_positive.pth` |
| [`config_detection.yaml`](config_detection.yaml) | ionshed and graph parameters of the detection benchmark (Table S2) |
| [`xcms_centwave.R`](xcms_centwave.R) | XCMS peak detection with centWave (parameters of Table S2) |
| [`align.R`](align.R) | The alignment shared by MassGAT, XCMS and 3D-MSNet: xcms PeakDensity grouping (no retention time correction) and gap filling; the features without missing values form the consensus table |
| [`table1.py`](table1.py) | `inputs`: per-file peak tables in the format of `align.R` (MassGAT peaks with a probability above 0.5). `table`: Table 1 |
| [`table1_reference.csv`](table1_reference.csv) | Values of Table 1 in the article |

**Matching rule.** A compound of the ground truth is found when a consensus feature has its median m/z within 10 ppm (TripleTOF 6600) or 5 ppm (QE HF) and its median retention time within 0.3 min, as in Li et al. (2018). asari aligns the files by itself: its features detected in at least half of the files are used.

**Columns of Table 1.**
- Found compounds, with a 95% bootstrap interval over the compounds (1,000 draws, the same for every method).
- Paired exact McNemar test of MassGAT against each other method, with the Holm correction over the 6 tests of both datasets.
- 13C: percentage of the found compounds whose 13C isotope is also a consensus feature, with the expected intensity within 30%.
- Total number of consensus features.

## Outputs

In the work folder:
- `<dataset>/massgat/`: ionshed traces, graphs and MassGAT predictions of each file.
- `<dataset>/xcms/`: XCMS peaks of each file.
- `<dataset>/peaks/` and `<dataset>/aligned/`: per-file peak tables and consensus tables of each method.
- **`table1.csv`**: Table 1, one row per dataset and method.
