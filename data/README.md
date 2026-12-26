# Data

Every number in the paper comes from a file in this folder, in `gid/` or in `logs/`.
`verify_numbers.py` (repository root) re-reads them and checks the values printed in the paper.
Table and figure numbers below refer to the earlier (v2.0) version of the manuscript; the analyses added for the current manuscript are in `spic_analysis/`.

## Where each table and figure comes from

| Paper | File(s) |
|---|---|
| Table 1 (pipeline configuration), Table 2 (frozen protocol), Table 3 (environment, three modifications) | stated in the paper; environment in `../logs/env.txt`, `../logs/pip_freeze.txt` |
| Table 4, Fig. 2 (B0 cost per clip) | `../logs/runlog_b0.csv`, `../logs/runlog_b1.csv` |
| Table 5, Fig. 3 (gate metric vs null models) | `auroc_gate_metric.csv`, `confidence_intervals.csv`, `bootstrap_n8.json`; arrays in `../gid/` |
| Table 6 (four protocol variants, attention contrast) | `sensitivity_variants.csv`, `posthoc/m7_altmap.csv` |
| Section 4.4.1 (off-center set, 8 sequences) | `posthoc/m2_recheck.csv`; arrays `../gid/saig_out/<seq>_gid.npy` |
| Table 7, Fig. 4 (ID-S, Sem-T) and subject-crop CLIP | `metrics_all.csv`, `posthoc/table_values.csv`, `posthoc/m6_crop_clip.csv` |
| Table 8, Fig. 6 (pixel agreement) | `pixel_metrics.csv`, `posthoc/pixel_per_t.csv` |
| Table 9, Fig. 7 (gate-strength sweep) | `alpha_summary.csv` |
| Table 10, Fig. 8 (108-cell sweep, 42-layer read-out, time-distance control) | `sweep_agg.csv`, `posthoc/m1_layers.csv`, `posthoc/m1_layers.L0-3.csv`, `posthoc/m4_matched.csv` |
| Table 11, Fig. 9 (middle-frame vs first-frame gate, A800) | `metrics_middle_frame_*.csv` (row `mid`), `posthoc/r2_metrics.csv` (seed `orig`: B0, gate, prior) |
| Table 12, Fig. 10 (control arms M3/M5/M6) | `metrics_control_*.csv`, `posthoc/m56_ids.csv`, `posthoc/m3_m56_metrics.csv`, `posthoc/metrics_m56_{cows,elephant,goat,rhino}.csv`, `posthoc/r2_metrics.csv` |
| Note to Table 12 (three inversion seeds, cross-machine differences) | `posthoc/r2_metrics.csv`, `posthoc/r2_auroc.csv`, `metrics_rerun_camel.csv`, `posthoc/metrics_a800_camel.csv`, `../logs/runlog_r2.csv` |
| Table 13 (Wan2.1-T2V-1.3B) | `wan/SUMMARY.txt`, `wan/SUMMARY_cells.csv`, `wan/<seq>.csv`; protocol `../protocol/FREEZE_v3.json` |
| Table 14, Fig. 11(a) (prior vs subject position) | `posthoc/prior_position.csv` |
| Table 15, Fig. 11(b) (prior width and shift) | `posthoc/prior_shift.csv` |
| Table 16, Fig. 12 (net change in the subject) | `posthoc/netchange_A.csv`, `posthoc/netchange8_per_t.csv`, `posthoc/edit_magnitude.csv` |
| Table 18 (A800 environment) | `../logs/env.txt` |
| Table 19 (bear rerun) | rows `bear` of `posthoc/r2_metrics.csv` and `posthoc/r2_auroc.csv` |
| Table 20 (second frozen protocol) | `../protocol/FREEZE_v3.json` (SHA-256 `a1724fb0…88dd`, also in `../logs/wan/freeze_sha.txt`) |
| Fig. 5 (qualitative frames) | videos in the release bundle (`../docs/DATA.md`) |

## Files and row counts (data rows, header excluded)

| File | Rows | Content |
|---|---|---|
| `auroc_gate_metric.csv` | 8 | per sequence: AUROC of g_id against the subject mask, reverse direction, centered Gaussian, full frame, permuted gate, margin |
| `confidence_intervals.csv` | 8 | sequence-paired bootstrap intervals (B = 20,000, seed 20261121) |
| `bootstrap_n8.json` | – | raw bootstrap output behind `confidence_intervals.csv` |
| `sensitivity_variants.csv` | 4 | gate AUROC under four protocol variants |
| `metrics_all.csv` | 24 | ID-S and Sem-T, 8 sequences × 3 arms (b0 / gate / center) |
| `pixel_metrics.csv` | 45 | MAE, PSNR, SSIM, fraction of pixels with \|Δ\| > 15 and > 30, per arm pair and time point |
| `alpha_summary.csv` | 12 | ID-S and Sem-T at α = 0.3 / 0.5 / 0.7 and B0, 3 sequences |
| `sweep_agg.csv` | 108 | 4 layers × 3 reference frames × 3 head aggregations × 3 sequences |
| `metrics_middle_frame_{camel,dog,flamingo}.csv` | 4 each | b0, gate, center, mid |
| `metrics_rerun_camel.csv` | 4 | camel: b0, gate, center from the main runs and the gate rerun on the A800 (row `a800`), cross-machine check |
| `metrics_control_{camel,dog,flamingo}.csv` | 6 each | b0, gate, center, nomask (M5), gtmask (M6), refine (M3) |
| `posthoc/m1_layers.csv` | 126 | 42 layers × 3 sequences, frozen read-out, with the prior |
| `posthoc/m1_layers.L0-3.csv` | 12 | layers 0–3 re-read through the 42-layer hook (reproduces Table 10) |
| `posthoc/m2_recheck.csv` | 8 | off-center set: offsets, AUROC of g_id and prior on the full and cropped grid |
| `posthoc/m4_matched.csv` | 6 | first-frame reference vs same-frame reference (time-distance control) |
| `posthoc/m7_altmap.csv` | 8 | attention-contrast variants vs g_id and prior |
| `posthoc/m6_crop_clip.csv` | 32 | subject-crop CLIP score per sequence and arm |
| `posthoc/table_values.csv` | 8 | rounded per-sequence values used by `code/eval/bootstrap_ci.py` |
| `posthoc/pixel_per_t.csv` | 45 | per-time-point pixel agreement (Fig. 6) |
| `posthoc/m56_ids.csv` | 9 | M3/M5/M6 on camel, dog, flamingo: ID-S, Sem-T, crop CLIP, net change |
| `posthoc/m3_m56_metrics.csv` | 20 | ID-S and Sem-T of the control arms |
| `posthoc/metrics_m56_{cows,elephant,goat,rhino}.csv` | 5 each | M5/M6 and the two gates on four further sequences |
| `posthoc/metrics_a800_camel.csv` | 3 | camel b0 / gate / center from a separate rerun, cross-machine check |
| `posthoc/r2_metrics.csv` | 32 | bear rerun and three inversion seeds: ID-S, Sem-T, crop CLIP, net change |
| `posthoc/r2_auroc.csv` | 15 | AUROC of g_id and prior per sequence and seed |
| `posthoc/netchange_A.csv` | 120 | net change, 8 sequences × 5 frames × 3 arms |
| `posthoc/netchange8_per_t.csv` | 120 | same at the paper time points (t = 2–10 s) |
| `posthoc/edit_magnitude.csv` | 45 | subject change above the background floor, 3 sequences × 5 times × 3 arms |
| `posthoc/prior_position.csv` | 8 | centroid offset and prior AUROC per sequence |
| `posthoc/prior_shift.csv` | 4 | shifted prior: mean, min and max AUROC |
| `wan/<seq>.csv` | 372 each | 16 sequences: one row per noise level × layer × read-out |
| `wan/SUMMARY_cells.csv` | 744 | mean over sequences per cell, main and off-center set |

## Conventions

- ID-S: DINOv2 CLS cosine between source and edited subject crops (DAVIS box enlarged by 10%), mean of 13 frames. Higher means the subject is better preserved.
- Sem-T: CLIP image-text cosine between the edited frame and the target prompt.
- AUROC: Mann-Whitney statistic with tied ranks averaged; g_id at 60 × 90 against the first-frame subject mask.
- Arm keys: `b0` external mask, `gate` attention gate (B1-gate), `center`/`centre` centered Gaussian prior (B1-center), `nomask` M5, `gtmask` M6, `refine` M3, `mid` middle-frame gate. Some older files use the key `centre`; it means the same arm.
- Values from different machines are not interchangeable (note to Table 12 of the paper). In `metrics_middle_frame_*.csv` and `metrics_control_*.csv` the rows b0, gate and center come from the machine of the main runs, and the rows mid, nomask, gtmask and refine from the A800; Tables 11 and 12 of the paper therefore take B0, gate and prior from `posthoc/r2_metrics.csv` (A800, seed `orig`). Row `a800` of `metrics_rerun_camel.csv` and the `posthoc/` files starting with `r2_`, `m56`, `metrics_m56_` and `m1_layers` are A800 runs.
