# Task composition and workload effects in EEG alpha/beta ratios (COG-BCI reanalysis)

Analysis code and derived data for the manuscript by Ykylas Nurkhan and Alina Gutoreva,
"Task Composition Can Mimic Workload Effects in EEG Alpha/Beta Ratios".

The analysis uses version 4 of the public COG-BCI dataset (Hinss et al., 2023;
https://doi.org/10.5281/zenodo.7413650): 28 distinct participants and 82 sessions.
Raw EEG is not redistributed here.

**Dataset versions matter.** In version 4, participant 27 is a copy of participant 17, and the
first session of participant 28 is identical to that of participant 25 (both sessions are excluded).
Version 1 contains more copies and some wrong electrode labels. The earlier analysis in `v1/`
used version 1 and is superseded.

## Contents

| Path | What it is |
|---|---|
| `code/check_versions.py` | finds duplicated recordings and changed labels in the archive |
| `code/download_raw.py` | downloads the needed recordings from Zenodo |
| `code/raw_check.py` | preprocessing (ICA + ICLabel) and power spectra |
| `code/raw_stats.py` | band power, 1/f fit, frontal theta tests |
| `code/raw_flanker.py` | alpha/beta ratio with and without the Flanker task |
| `code/raw_ratio.py` | descriptive tests by task |
| `code/raw_robustness.py` | participant subsets and leave-one-out |
| `code/figures.py` | figures and supplementary tables |
| `results/raw_features.csv` | log band power and artefact indicators per participant, session, task and level |
| `results/6*.csv`, `results/7*.csv` | statistical results |

## Reproduce the statistics (no raw data needed)

    pip install -r code/requirements.txt
    python code/raw_ratio.py results
    python code/raw_flanker.py results
    python code/raw_robustness.py results
    python code/figures.py results figures tables

## Reproduce everything from the raw recordings

    python code/download_raw.py raw
    python code/raw_check.py raw spectra
    python code/raw_stats.py spectra results

then run the commands above.

## License

Code: MIT (see `LICENSE`). The derived data come from COG-BCI, which is distributed under CC BY 4.0;
please cite Hinss et al. (2023), https://doi.org/10.1038/s41597-022-01898-y.
