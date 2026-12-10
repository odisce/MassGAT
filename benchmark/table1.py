#!/usr/bin/env python3
"""Table 1 of the article: peak detection on the spiked mixtures of Li et al. (2018), TripleTOF 6600 and QE HF.

Every method goes through the same steps: a per-file peak table ('inputs'), the same xcms alignment (align.R), and the same
matching rule: a compound is found when a consensus feature has its median m/z within the tolerance (10 ppm TripleTOF 6600,
5 ppm QE HF) and its median retention time within 0.3 min (Li et al., 2018). asari aligns by itself: its features found in at
least half of the files are used.

    python benchmark/table1.py inputs --method massgat --source <work> --mzml_dir <mzml> --exclude SampleA_1 --out peaks/massgat.tsv
    python benchmark/table1.py table --work <work> --data <data> --out table1.csv

<work>/<dataset>/aligned/<method>_maxo.csv are the consensus tables of align.R for the datasets TripleTOF_6600 and QE_HF;
<data> is the data folder of the archive (ground_truth/, and <dataset>/asari/ with the asari feature tables).

Columns of Table 1: found compounds with a 95% bootstrap interval over the compounds (1,000 draws, the same for every method),
paired exact McNemar test of MassGAT against each other method (Holm correction over the tests of both datasets), percentage
of the found compounds whose 13C isotope is a consensus feature with the expected intensity (within 30%), number of consensus
features.
"""

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

RT_TOL = 0.3                                    # min
C13, C13_ABUNDANCE, C13_TOL = 1.00335, 0.011, 0.3
PEAK_COLS = ["mz", "mzmin", "mzmax", "rt", "rtmin", "rtmax", "into", "maxo", "sample", "file"]
DATASETS = {"TripleTOF_6600": ("tripletof.csv", 10.0), "QE_HF": ("qe_hf.csv", 5.0)}   # ground truth, m/z tolerance (ppm)
LABELS = {"xcms": "XCMS", "asari": "asari", "3dmsnet": "3D-MSNet", "massgat": "MassGAT"}


def read_truth(path):
    """Ground truth of Li et al.: m/z, RT (min) and formula (';' separated, decimal commas)."""
    d = pd.read_csv(path, sep=";", encoding="latin-1")
    for col in ("m/z", "RT (min)"):
        d[col] = pd.to_numeric(d[col].astype(str).str.replace(",", "."), errors="coerce")
    return d.dropna(subset=["m/z", "RT (min)"]).reset_index(drop=True)


def read_table(path, **kw):
    """A table, or its compressed copy path.gz."""
    path = Path(path)
    return pd.read_csv(path if path.exists() else Path(f"{path}.gz"), **kw)


def mzml_names(mzml_dir, exclude):
    return [n for n in sorted(p.stem for p in Path(mzml_dir).glob("*.mzML")) if not n.endswith(tuple(exclude))]


def read_method(method, source, name, threshold):
    """Peak table of one file: MassGAT predictions (detect.sh) or XCMS centWave peaks (xcms_centwave.R)."""
    source = Path(source)
    if method == "xcms":
        return pd.read_csv(source / f"{name}_peaks.csv")
    d = pd.read_csv(next((source / name / "results").glob("*_peaks.tsv")), sep="\t")
    return d[d.node_prob > threshold]


def cmd_inputs(a):
    """Per-file peak tables of one method, in the format of align.R."""
    parts = []
    for i, name in enumerate(mzml_names(a.mzml_dir, a.exclude), start=1):
        d = read_method(a.method, a.source, name, a.threshold).assign(sample=i, file=f"{name}.mzML")
        parts.append(d[PEAK_COLS])
        print(i, name, len(d), "peaks")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(a.out, sep="\t", index=False)


def found_and_isotope(truth, feats, ppm):
    """Per compound: found among the features, and its 13C isotope found with the expected mean intensity (within 30%)."""
    mz, rt = feats.mzmed.values, feats.rtmed.values / 60
    files = [c for c in feats.columns if c.lower().endswith(".mzml")]
    mean = feats[files].values.mean(1) if files else None
    found, iso = np.zeros(len(truth), bool), np.zeros(len(truth), bool)
    for i, (m, r, formula) in enumerate(zip(truth["m/z"], truth["RT (min)"], truth["Compound formula"])):
        dppm = np.abs(mz - m) / m * 1e6
        hit = np.flatnonzero((dppm <= ppm) & (np.abs(rt - r) <= RT_TOL))
        if not len(hit):
            continue
        found[i] = True
        if mean is None:
            continue
        c = re.search(r"C(\d*)", str(formula))
        n_carbons = (int(c.group(1)) if c.group(1) else 1) if c else 0
        expected = mean[hit[np.argmin(dppm[hit])]] * n_carbons * C13_ABUNDANCE
        peaks = np.flatnonzero((np.abs(mz - m - C13) / (m + C13) * 1e6 <= ppm) & (np.abs(rt - r) <= RT_TOL))
        iso[i] = expected > 0 and bool((np.abs(mean[peaks] - expected) / expected <= C13_TOL).any())
    return found, iso


def asari_features(folder):
    """asari preferred features detected in at least half of the files, with the columns of the consensus tables."""
    t = read_table(next(Path(folder).glob("preferred_Feature_table.tsv*")), sep="\t")
    samples = list(t.columns[t.columns.get_loc("detection_counts") + 1:])
    kept = t[(t[samples] > 0).sum(axis=1) >= math.ceil(0.5 * len(samples))]
    return pd.DataFrame({"mzmed": kept.mz.values, "rtmed": kept.rtime.values})


def mcnemar_exact(b, c):
    """Two-sided exact p from the discordant counts: min(1, 2 P(X <= min(b, c))), X ~ Binomial(b + c, 1/2)."""
    return 1.0 if b + c == 0 else float(min(1.0, 2 * binom.cdf(min(b, c), b + c, 0.5)))


def holm(p):
    """Holm step-down adjusted p-values, in the order of the input."""
    p = np.asarray(p, float)
    adjusted, running = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p <= 0.05 else "ns"


def cmd_table(a):
    """Table 1 (both datasets)."""
    rows = []
    for ds, (truth_file, ppm) in DATASETS.items():
        truth = read_truth(Path(a.data) / "ground_truth" / truth_file)
        feats = {m: read_table(Path(a.work) / ds / "aligned" / f"{m}_maxo.csv") for m in a.methods}
        if (Path(a.data) / ds / "asari").exists():
            feats["asari"] = asari_features(Path(a.data) / ds / "asari")
        res = {m: found_and_isotope(truth, f, ppm) for m, f in feats.items()}
        idx = np.random.default_rng(a.seed).integers(0, len(truth), size=(a.n_boot, len(truth)))
        ref = res["massgat"][0]
        for m in [m for m in LABELS if m in res]:
            found, iso = res[m]
            lo, hi = np.percentile(found[idx].sum(1), [2.5, 97.5])
            rows.append(dict(dataset=ds, method=LABELS[m], found=int(found.sum()), ci_low=int(lo), ci_high=int(hi),
                             recall=round(100 * found.mean(), 1), massgat_only=int((ref & ~found).sum()),
                             method_only=int((~ref & found).sum()),
                             c13=round(100 * iso.sum() / found.sum(), 1) if m != "asari" else None, features=len(feats[m])))
    t = pd.DataFrame(rows)
    others = t.method != "MassGAT"
    t.loc[others, "p_holm"] = holm([mcnemar_exact(b, c) for b, c in zip(t.massgat_only[others], t.method_only[others])])
    t["significance"] = [stars(p) if pd.notna(p) else "" for p in t.p_holm]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    print(t.to_string(index=False))
    if a.reference:                             # the published values
        keys, cols = ["dataset", "method"], ["found", "ci_low", "ci_high", "c13", "features", "significance"]
        ref = pd.read_csv(a.reference, dtype=str, keep_default_na=False).set_index(keys)[cols]
        new = pd.read_csv(a.out, dtype=str, keep_default_na=False).set_index(keys)[cols].reindex(ref.index)
        same = (new == ref).all(axis=1)
        print("\nsame values as the article" if same.all() else f"\ndifferent from the article:\n{new[~same]}\narticle:\n{ref[~same]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inputs", help=cmd_inputs.__doc__)
    p.add_argument("--method", required=True, choices=["massgat", "xcms"])
    p.add_argument("--source", required=True, help="work folder of detect.sh or output folder of xcms_centwave.R")
    p.add_argument("--mzml_dir", required=True)
    p.add_argument("--exclude", nargs="*", default=[], help="file name endings left out (SampleA_1: file used to train 3D-MSNet)")
    p.add_argument("--threshold", type=float, default=0.5, help="MassGAT: keep the peaks with a probability above this")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_inputs)
    p = sub.add_parser("table", help=cmd_table.__doc__)
    p.add_argument("--work", required=True, help="folder with TripleTOF_6600/aligned and QE_HF/aligned")
    p.add_argument("--data", required=True, help="data folder of the archive (ground truth, asari tables)")
    p.add_argument("--methods", nargs="+", default=["xcms", "3dmsnet", "massgat"], help="<method>_maxo.csv tables of align.R")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--reference", help="table1.csv of the article, to compare with")
    p.set_defaults(func=cmd_table)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
