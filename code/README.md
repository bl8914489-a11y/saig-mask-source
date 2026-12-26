# Code

| Folder | Scripts |
|---|---|
| `fade_patch/` | `fade_diff.patch` (all changes to FADE at commit 28203df), `apply_saig_patches.py` (offload, layer tags, RoPE frame count, q/k hooks), `patch_fade_saig.py` (q/k hooks only), `patch_guider_saig_gate.py` (gate injection) |
| `gid/` | `export_gid.py` (g_id, single forward pass, layers {2,3}), `build_gate_masks.py` (60 × 90 gate maps), `gatemap_r2.py` (same mapping, used by the seed repeat), `capture_qk.py` (per-layer q/k for the sweep), `cap_all_layers.py` (42-layer capture), `build_middle_frame_gid.py` (middle-frame gate), `inspect_gid.py` (protocol variants of Table 6) |
| `control_arms/` | `build_control_masks.py` (M3/M5/M6 masks), `m56_masks.py` (M5/M6 masks for further sequences), `p05.sh` (control-arm runs), `mid_edit.sh` (middle-frame gate runs) |
| `eval/` | `auroc_gid.py` (gate metric and null models), `m1_auroc.py` (42-layer read-out), `m2_auroc.py`, `m2_recheck.py` (off-center set), `sweep108.py` (108-cell sweep), `metrics_compare.py` (ID-S, Sem-T), `m6.py` (subject-crop CLIP, net change), `netchange_per_t.py`, `edit_magnitude.py`, `pixel_compare.py`, `paper_per_t.py`, `pixel_per_t.py`, `ci_table.py`, `bootstrap_ci.py`, `make_tables.py` |
| `seed_repeat/` | bear rerun and three inversion seeds: `prep_a800.sh`, `run_a800.sh`, `r2_sched.py`, `inv_r2.py`, `metrics_r2.py`, `env_a800.sh` |
| `wan/` | second backbone: `run_wan.sh`, `wan_gate.py`, `wan_summary.py`, `FREEZE_v3.json` (identical to `protocol/FREEZE_v3.json`) |
| `spic_analysis/` | analyses of the current manuscript; see `spic_analysis/README.md` |

Paths are placeholders (`<FADE>`, `<DATA>`, `<MODEL>`, `<OUT>`, `<HOME>`, `<REPO>`); see `docs/REPRODUCE.md`.
