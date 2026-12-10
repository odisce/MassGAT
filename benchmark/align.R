#!/usr/bin/env Rscript
# The same xcms alignment for every per-file peak table (MassGAT, XCMS, 3D-MSNet): the peaks are injected as chromPeaks, then
# PeakDensity grouping (no retention time correction), fillChromPeaks, and the consensus features (no missing value after filling).
#   Rscript benchmark/align.R <peaks.tsv> <mzml_dir> <out_prefix> <binSize> [bw=5] [minFrac=0.5]
# peaks.tsv: mz, mzmin, mzmax, rt, rtmin, rtmax, into, maxo, sample, file (benchmark/table1.py inputs).
# Writes <out_prefix>_maxo.csv: median m/z and retention time of the consensus features, apex intensity in each file.
suppressPackageStartupMessages({
    library(xcms)
    library(MSnbase)
    library(BiocParallel)
})
register(SerialParam())

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) stop("usage: align.R <peaks.tsv> <mzml_dir> <out_prefix> <binSize> [bw] [minFrac]")
bin <- as.numeric(args[4])
bw <- if (length(args) >= 5) as.numeric(args[5]) else 5
min_frac <- if (length(args) >= 6) as.numeric(args[6]) else 0.5

peaks <- read.delim(args[1])
files <- unique(peaks[order(peaks$sample), c("sample", "file")])
stopifnot(all(files$sample == seq_len(nrow(files))))
peaks$sn <- 10
cols <- c("mz", "mzmin", "mzmax", "rt", "rtmin", "rtmax", "into", "maxo", "sn", "sample")
m <- apply(as.matrix(peaks[, cols]), 2, as.numeric)
m <- m[complete.cases(m), , drop = FALSE]
rownames(m) <- NULL

x <- as(readMSData(file.path(args[2], files$file), mode = "onDisk"), "XCMSnExp")
chromPeaks(x) <- m
x <- groupChromPeaks(x, param = PeakDensityParam(sampleGroups = rep(1, nrow(files)), binSize = bin, bw = bw, minFraction = min_frac))
x <- fillChromPeaks(x)
keep <- apply(featureValues(x, value = "into", method = "medret"), 1, function(v) !any(is.na(v)))
meta <- as.data.frame(featureDefinitions(x)[keep, c("mzmed", "rtmed")])
mx <- featureValues(x, value = "maxo", method = "medret")[keep, , drop = FALSE]
write.csv(cbind(meta, mx), paste0(args[3], "_maxo.csv"), row.names = FALSE)
cat(nrow(files), "files,", nrow(m), "peaks,", sum(keep), "consensus features\n")
