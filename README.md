# SAIG: code and result package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25651435.svg)](https://doi.org/10.5281/zenodo.25651435)

Code, frozen protocols, per-run logs and per-sequence numbers for the paper

> **Center bias confounds attention-derived edit masks in training-free video editing: a position-controlled audit**
> Kun Zhi, Linchun Bao, Jin-whan Kim. Manuscript submitted to *Signal Processing: Image Communication*.

Release v2.0 accompanied an earlier version of the manuscript; its per-sequence files are kept unchanged here and are used by the current one.

**Version 2.1 (2026-12-26)** adds the files behind the revised, full-length manuscript *Center bias confounds attention-derived edit masks in training-free video editing: a position-controlled audit* (Kun Zhi, Linchun Bao, Jin-whan Kim; submitted to *Signal Processing: Image Communication*): `data/spic_analysis/` (16-sequence position table, crossover offset with bootstrap, leave-one-out, Theil–Sen and permutation checks, map–prior decoupling, subject-area covariate, exact paired tests with Holm correction, Wan2.1 off-center multiplicity), `code/spic_analysis/` (scripts that compute them from the v2.0 files) and `figures/spic/` (gnuplot scripts and data for Figures 2–4 and S1–S8, Inkscape SVG layout sources of Figures 1 and 5; `final/` holds the submitted figure files, Figures 1 and 5 and the graphical abstract redrawn in Figma). No result value of v2.0 changed; see `CHANGES_v2.1.md`. Arm names: B1-gate = attention gate, B1-center = prior gate in the SPIC manuscript.

The study replaces only the mask source of the training-free video editor FADE (CogVideoX-5b backbone) with a gate built from early-layer first-frame attention mass (g_id), fixes the pass lines before the runs, and compares the gate with a parameter-free centered Gaussian prior, also in shifted copies. The result is negative, and this repository is organized so that every number in the paper can be traced to a file here.

## Headline numbers (all recomputed by `verify_numbers.py`)

| quantity | value | file |
|---|---|---|
| Gate metric, AUROC(g_id), 8 DAVIS-2017 sequences | 0.617 (pass line 0.75) | `data/auroc_gate_metric.csv` |
| Centered prior, same metric | 0.914 | same |
| Paired difference g_id − prior | −0.297, 95% CI [−0.337, −0.252] | same, `data/confidence_intervals.csv` |
| Prior score vs subject offset from the center | Pearson r = −0.987 | `data/posthoc/prior_position.csv` |
| ID-S, B0 / B1-gate / B1-center | 0.462 / 0.859 / 0.786 | `data/metrics_all.csv` |
| Gate − center (ID-S) | +0.073 [+0.035, +0.116]; gate ahead on 7/8 sequences; sign test one-sided p = 0.035, two-sided p = 0.070; exact Wilcoxon W− = 1, p = 0.016 | same |
| Net change of the subject above the background floor, B0 / gate / center | 15.7 / 1.6 / 3.6 gray levels | `data/posthoc/netchange_A.csv` |
| Ground-truth mask (M6) vs B0 on the same machine and inversion | +0.160 ID-S on camel, no gain on the other two sequences | `data/posthoc/m56_ids.csv`, `data/posthoc/metrics_p05_*.csv` |
| Middle-frame gate vs first-frame gate | at most +0.016 ID-S | `data/posthoc/metrics_mid_*.csv` |
| Wan2.1-T2V-1.3B, first-frame mass (frozen primary cell) | 0.331 vs prior 0.914 | `data/wan/SUMMARY.txt` |
| Wan2.1, cross-attention to the subject noun | 0.936 centered (n.s.), 0.778 vs prior 0.603 off-center | same |

The gate raises identity similarity because it suppresses the edit, not because it selects the target. Values produced on different machines are not interchangeable: between the machine of the main runs and the A800 used for the revision, ID-S differs by up to 0.172 (B0) for the same sequence (note to Table 12 of the paper). Within one machine, runs are deterministic.

## Layout

| folder | content |
|---|---|
| `code/fade_patch/` | `fade_diff.patch` (all changes to FADE at commit `28203df998fb2803ebb662d3dc10f266d27be1dd`) and the scripts that apply it |
| `code/gid/` | g_id export (single forward pass, layers {2,3}), q/k capture, 42-layer capture, gate maps, middle-frame gate |
| `code/control_arms/` | M3/M5/M6 masks and run scripts; middle-frame gate run |
| `code/eval/` | gate metric (AUROC, null models), ID-S / Sem-T, subject-crop CLIP, net change, pixel agreement, sweeps, bootstrap intervals |
| `code/seed_repeat/` | bear rerun and three-seed repeat (scheduler, seeded inversion, metrics, environment record) |
| `code/wan/` | second backbone (Wan2.1-T2V-1.3B) read-out under the second frozen protocol |
| `data/` | per-sequence tables of the main study; `data/posthoc/` revision experiments; `data/wan/` second backbone; `data/spic_analysis/` analyses added for the current manuscript |
| `gid/` | g_id arrays (`saig_out/*_gid.npy`, 13 × 1350) and 60 × 90 gate maps (`masks/gid_*.npy`), including the centered Gaussian, the off-center set and the seed repeats |
| `logs/` | `runlog_b0.csv`, `runlog_b1.csv` (main runs), `runlog_r2.csv` (bear rerun and seed repeats), `env.txt`, `pip_freeze.txt`, `wan/` |
| `protocol/` | `FREEZE_v3.json`, the second frozen protocol (Table 20 of the paper); the first protocol is Table 2 of the paper |
| `figures/spic/` | figure sources (gnuplot scripts and data, Inkscape layouts) and `final/`, the figure files as submitted |
| `code/spic_analysis/` | crossover, robustness, decoupling and paired-test analyses of the current manuscript |
| `docs/` | `REPRODUCE.md` (how to rerun), `DATA.md` (the separately released video bundle) |

`data/README.md` maps every table and figure of the paper to its file.

## Quick check (no GPU)

```bash
python verify_numbers.py          # recomputes the headline numbers from data/
sha256sum -c CHECKSUMS.sha256     # verifies every tracked file
```

## Data and models

Experiments use the 480p release of DAVIS-2017 (https://davischallenge.org) only. No raw footage is redistributed in this repository. CogVideoX-5b, Wan2.1-T2V-1.3B and FADE are public and are not redistributed. Rendered videos are in the release bundle described in `docs/DATA.md`.

## Citation

See `CITATION.cff`. Please cite the archived version: https://doi.org/10.5281/zenodo.25651435 (release v2.1). All versions: https://doi.org/10.5281/zenodo.25115639; release v2.0: https://doi.org/10.5281/zenodo.25115640.

## License

MIT for the code in this repository (see `LICENSE`); third-party notices in `NOTICE`.
