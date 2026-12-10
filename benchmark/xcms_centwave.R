#!/usr/bin/env Rscript
# XCMS peak detection (centWave) of every mzML file of a folder, with the parameters of Table S2; one <file>_peaks.csv per file.
#   Rscript benchmark/xcms_centwave.R <mzml_dir> <out_dir> [ppm=5] [mzdiff=0.005] [prefilter=4,100] [peakwidth=5,30] [snthresh=10] [noise=0]
# Table 1: ppm=10 mzdiff=0.01 prefilter=4,10 for the TripleTOF 6600 data, the defaults for the QE HF data.
suppressPackageStartupMessages({
    library(xcms)
    library(MSnbase)
    library(BiocParallel)
})
register(SerialParam())

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: xcms_centwave.R <mzml_dir> <out_dir> [key=value ...]")
p <- list(ppm = 5, mzdiff = 0.005, prefilter = c(4, 100), peakwidth = c(5, 30), snthresh = 10, noise = 0)
for (a in args[-(1:2)]) {
    kv <- strsplit(a, "=")[[1]]
    p[[kv[1]]] <- as.numeric(strsplit(kv[2], ",")[[1]])
}
cwp <- CentWaveParam(ppm = p$ppm, peakwidth = p$peakwidth, snthresh = p$snthresh, mzdiff = p$mzdiff, prefilter = p$prefilter,
                     noise = p$noise)
dir.create(args[2], showWarnings = FALSE, recursive = TRUE)
for (f in sort(list.files(args[1], pattern = "\\.mzML$", full.names = TRUE))) {
    out <- file.path(args[2], sub("\\.mzML$", "_peaks.csv", basename(f)))
    if (file.exists(out)) next
    d <- as.data.frame(chromPeaks(findChromPeaks(readMSData(f, mode = "onDisk"), param = cwp)))
    write.csv(d, out, row.names = FALSE)
    cat(basename(f), ":", nrow(d), "peaks\n")
}
