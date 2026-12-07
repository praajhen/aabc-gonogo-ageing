# aabc-gonogo-ageing

Code for "Ageing, frontal stability, TPJ decline and cardiac response during Go/NoGo fMRI" (Santhana Gopalan and Lenartowicz).
It analyses Go/NoGo (CARIT) task fMRI and pulse recordings from the Aging Adult Brain Connectome (AABC) Release 2.

## Overview

Region-based analysis of NoGo > Go activation in 379 regions (HCP-MMP1.0 cortical areas plus subcortical structures), its change with age,
equivalence tests against a ±0.20 SD bound, links to false alarms, and the heart rate response to Go and NoGo stimuli (FIR model).
Robustness checks, the discovery and replication subsamples, supplementary tables and the figure panels are included.

## Requirements

Python 3.11 with the packages in `requirements.txt` (versions as in the manuscript). Connectome Workbench is needed only to draw the brain maps
(Figure 2a and 3a) from `A1_maps_all.dscalar.nii`.

## Data

The data are not included. AABC Release 2 is available from BALSA (https://balsa.wustl.edu/project?project=AABC) under the AABC Data Use Terms,
which do not allow redistribution. Download the visit 1 task fMRI (CARIT, preprocessed and unprocessed) and the non-imaging tables.
Set the project folder with the environment variable `AABC_ROOT` (default: the repository folder). The scripts expect
`data/`, `derivatives/` and `results/` inside it; they are created as needed and are not tracked by git.
Group-level results for all 379 regions and the whole-brain maps are in `group_level_results/`.

## Usage

Scripts are in `code/`, in four folders that are run in order (cell by cell in Spyder, or `python <script>.py` from its folder).
`code/aabc_common.py` holds the shared paths, settings and helper functions. Every script starts with a short description of its inputs and outputs.

| Folder | Script | What it does | Paper |
|---|---|---|---|
| `01_preparation` | `s01_extract_region_timeseries.py` | Checks the downloaded zips, extracts the CARIT files and reduces each run to 379 region time series | Methods |
| | `s02_physio_qc_trials.py` | Timing checks, pulse quality and trial tables | Methods |
| | `s03_save_first_set.py`, `s04_save_second_set.py` | Save the processing-order sets (first, second, third) for the discovery and replication subsamples | Split-sample check |
| `02_main_analysis` | `s05_fmri_region_glm.py` | First-level GLM per region, NoGo > Go group maps | Results |
| | `s06_heart_rate_response.py`, `s07_heart_rate_followup.py` | Heart rate FIR curves, early NoGo slowing, Go rise, false-alarm response, age effects | Heart rate results |
| | `s08_age_inhibition_activation.py` | Age effects in all regions and ROIs, equivalence tests, brain and behaviour, cortical map | Main fMRI results |
| | `s09_exclusions.py`, `s10_demographics_task.py` | Exclusion counts, Table 1, task details | Methods, Table 1 |
| `03_robustness_and_supplement` | `s11_physio_noise_robustness.py`, `s12_age_robustness.py`, `s13_final_checks.py`, `s14_motion_robustness.py` | Robustness checks (noise regressors, HRF shape, covariates, ROI selection sample, age coding, spline, framewise displacement) | Supplementary Methods 3 and 4, Figure S1 |
| | `s15_mediation.py` | Age, right TPJ activation and false alarms | Run, not reported in the paper |
| | `s16_table_s1.py`, `s17_subsample_interaction.py`, `s18_check_tpj_selection_sample.py` | Subsample comparison, age x subsample tests, check that the TPJ selection sample lies in the discovery subsample | Table S1, Methods |
| | `s19_table_s3_and_group_results.py` | Table S3 and the group-level results files | Table S3, Data availability |
| `04_figures` | `s20_figures.py` | Figure panels | Figures 1, 2b, 2c, 3b, 4 and S1 |

Table S2 (ROI areas) is the `ROIS` dictionary in `s05_fmri_region_glm.py`.
Figure panels are saved as `Fig1_task_design`, `Fig2b_roi_effects`, `Fig2c_age_equivalence`, `Fig2_age_effects` (Figure 3b), `Fig3_heart_rate` (Figure 4) and `FigS1_robustness`.
The brain maps and the final layout of the figures were made outside Python.

## Key parameters

| Parameter | Value |
|---|---|
| fMRI inclusion | at least 70% Go hits, mean relative displacement at most 0.30 mm |
| Heart rate inclusion | at least 70% Go hits, correct timing, usable pulse (no motion limit) |
| First-level model | 0.6 s events, canonical SPM HRF, 12 motion regressors, cosine drift below 0.008 Hz, AR(1) |
| Age model | activation ~ age + age² + sex + site + motion (z-scored); Holm across 7 ROIs x 3 contrasts, FDR across 379 regions |
| Equivalence test | TOST, bound ±0.20 SD of activation per SD of age |
| Heart rate | FIR 0 to 6 s in 0.25 s steps; NoGo slowing 1.0 to 1.5 s, Go rise 2.0 to 3.0 s, relative to 0 to 0.5 s |
| Mediation (not reported in the paper) | 5000 bootstrap resamples |

## Notes

- Set `SAMPLE = "all"` in `s06`, `s07`, `s08`, `s11`, `s12` and `s15` for the full-sample results reported in the paper (this is the default here).
- The discovery and replication subsamples follow the order in which participants were processed. The ID lists are written to `derivatives/sample_split/` and stay local because the AABC terms do not allow sharing participant-level information.
- The trial tables from `s02` also carry cardiac and respiratory phase columns; these are not used in the paper.
- The scripts were developed in Spyder and use `# %%` cells.
- The scripts in this repository are the analysis code at the time of the first release. The figure panels in the paper (including Figure 2c and the statistics inside Figure 4b) were made with a slightly later version of `s20_figures.py`, and results folders may be named `exploratory` instead of `heart_rate`. The numbers in the paper come from the analysis scripts.

## Citation

yet to update

## License

MIT, see `LICENSE`.

## Contact

Praghajieeth Raajhen Santhana Gopalan, University of Jyväskylä, praghajieeth.santhana@jyu.fi
