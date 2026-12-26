# Reproducing the experiments

Main runs: one NVIDIA A100-SXM4-80GB. Revision runs (control arms, middle-frame gate, 42-layer read-out, off-center set, bear rerun, seed repeats): one NVIDIA A800-SXM4-80GB (`logs/env.txt`). Second backbone: one A800-SXM4-80GB with its own environment (`logs/wan/env.txt`). Ubuntu 22.04, driver 595.71.05.

Within one machine, runs are deterministic: the same inputs give byte-identical outputs. Across machines they are not. Between the machine of the main runs and the A800, ID-S differs by up to 0.172 for B0 and 0.098 for B1-center; B1-gate differs by at most 0.008 on camel, dog and flamingo and by up to 0.029 on the other sequences; AUROC(g_id) reproduces to three decimals. Compare arms only within one machine (note to Table 12 of the paper).

Paths in the scripts are written as placeholders: `<FADE>` (FADE checkout), `<DATA>` (folder holding `DAVIS/`), `<MODEL>` (model weights), `<OUT>` (outputs), `<HOME>` (any scratch folder), `<REPO>` (this repository). Replace them before running a script.

## 0. Check the numbers without a GPU

```bash
python verify_numbers.py          # expects: RESULT: ALL NUMBERS VERIFIED
sha256sum -c CHECKSUMS.sha256     # expects: every line OK
```

## 1. Environment (CogVideoX-5b / FADE)

```bash
python3.10 -m venv venv310 && . venv310/bin/activate
pip install -r requirements.txt
```

The exact package list of the A800 runs is `logs/pip_freeze.txt` (Python 3.10.12, torch 2.5.1+cu124, diffusers 0.31.0, transformers 4.46.2, timm 1.0.31).

| Asset | Source |
|---|---|
| FADE | `git clone https://github.com/EternalEvan/FADE && cd FADE && git checkout 28203df998fb2803ebb662d3dc10f266d27be1dd` |
| CogVideoX-5b | Hugging Face `zai-org/CogVideoX-5b` |
| DAVIS-2017 480p | https://davischallenge.org (trainval, 480p) |
| SAM ViT-H weights | `sam_vit_h_4b8939.pth` from the Segment Anything release |

## 2. Patch FADE

Either apply the full diff:

```bash
cd FADE && git apply <REPO>/code/fade_patch/fade_diff.patch
```

or apply the patches step by step (same result):

```bash
cd FADE
python <REPO>/code/fade_patch/apply_saig_patches.py      # offload, layer tags, RoPE frame count, q/k hooks
python <REPO>/code/fade_patch/patch_guider_saig_gate.py  # gate injection at the single mask consumption point
python -m py_compile edit.py diffusion_core/guiders/*.py
```

Expected output: `PATCHES_OK` with counts `offload1 / tag1 / rope1 / sink2`, then `RESULT: PATCH_OK` from the gate patch (pass `--file <FADE>/diffusion_core/guiders/guidance_editing_cogvideo.py`).

## 3. Export g_id and score the gate metric

```bash
cd FADE
export SAIG_CAPTURE=1
python <REPO>/code/gid/export_gid.py --video input/camel.mp4 --out saig_out/camel_gid.npy --frames 13
unset SAIG_CAPTURE
python <REPO>/code/gid/build_gate_masks.py --gid_dir saig_out --mask_dir mask --out_dir masks
python <REPO>/code/eval/auroc_gid.py --gid_dir saig_out --ann <DATA>/DAVIS/Annotations/480p --out auroc_gid.csv
```

Expected over the 8 sequences: `MEAN_AUC_GID 0.6171`, `MEAN_MARGIN -0.2973`, `GATE_AUROC FAIL`. The arrays used in the paper are in `gid/`, so step 3 can be checked without a GPU from `gid/saig_out/`.

## 4. Video-level arms and metrics

Edits are run with FADE's `edit.py` with the external mask (B0), with `SAIG_GID=<FADE>/masks/gid_<seq>.npy` (B1-gate) and with `SAIG_GID=<FADE>/masks/gid_center.npy` (B1-center); The gate strength α = 0.5 of the frozen protocol is the constant in `mask * (1.0 - 0.5 * _gt)` of the patch; the gate-strength sweep (Table 9) sets it to 0.3 and 0.7.

```bash
python <REPO>/code/eval/metrics_compare.py --seq camel --src input/camel.mp4 \
  --ann <DATA>/DAVIS/Annotations/480p/camel --init "a camel" --target "a horse" \
  --videos b0=output/b0_camel.mp4 gate=output/b1_camel.mp4 center=output/b1c_camel.mp4 \
  --out metrics_camel.csv
```

Expected for camel on the machine of the main runs: b0 0.3919, gate 0.9195, center 0.8184 (`data/metrics_middle_frame_camel.csv`).

Revision experiments:

| Experiment | Scripts |
|---|---|
| control arms M3/M5/M6 | `code/control_arms/build_control_masks.py`, `code/control_arms/m56_masks.py`, `code/control_arms/p05.sh` |
| middle-frame gate | `code/gid/capture_qk.py`, `code/gid/build_middle_frame_gid.py`, `code/control_arms/mid_edit.sh` |
| 108-cell sweep, 42-layer read-out, time-distance control | `code/gid/capture_qk.py`, `code/gid/cap_all_layers.py`, `code/eval/sweep108.py`, `code/eval/m1_auroc.py` |
| off-center set | `code/eval/m2_auroc.py`, `code/eval/m2_recheck.py` |
| subject-crop CLIP, net change | `code/eval/m6.py`, `code/eval/netchange_per_t.py`, `code/eval/edit_magnitude.py` |
| pixel agreement | `code/eval/pixel_compare.py`, `code/eval/paper_per_t.py`, `code/eval/pixel_per_t.py` |
| bear rerun, three inversion seeds | `code/seed_repeat/prep_a800.sh`, `code/seed_repeat/run_a800.sh` (runs `r2_sched.py`, `inv_r2.py`, `metrics_r2.py`, `env_a800.sh`) |
| bootstrap intervals | `python code/eval/bootstrap_ci.py data/posthoc/table_values.csv` (B = 20,000, seed 20261121) |

## 5. Second backbone (Wan2.1-T2V-1.3B)

Separate environment: torch 2.13.0+cu132, diffusers 0.35.2 (`logs/wan/env.txt`); weights from the Diffusers release `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`.

```bash
WAN_MODEL=<MODEL>/Wan2.1-T2V-1.3B-Diffusers DAVIS_ROOT=<DATA>/DAVIS OUT=<OUT>/wan bash code/wan/run_wan.sh
```

The runner prints the SHA-256 of `FREEZE_v3.json` first; it must be `a1724fb097ebab572d3ccefe7a3112f8d88b44fbc365ffe68b8758d6544588dd`. Expected summary: `data/wan/SUMMARY.txt` (outcome A).

## 6. Figures

The manuscript's Figures 2–4 and S1–S8 are drawn by the gnuplot scripts in `figures/spic/gnuplot/` from the data files in `figures/spic/data/` (from `figures/spic/`: `mkdir -p out/supp && gnuplot gnuplot/<script>.gp`). The submitted figure files are in `figures/spic/final/`.

## 7. Six reproducibility pitfalls (Appendix A of the paper)

1. **Frame count of the rotary position encoding.** It must read the true number of latent frames; otherwise 17,550 and 4,050 cannot correspond (Table 3, Modification 1).
2. **Out-of-memory without CPU offload.** `pipe.enable_model_cpu_offload()` must be enabled; otherwise the run fails at 78.90 GiB (Modification 2). The error comes from the frequency branch of FADE and is unrelated to attention.
3. **Out-of-memory without expandable segments.** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` must be set; otherwise the run fails at 78.96 GiB (Modification 3).
4. **FADE bypasses the nn.Module hooks.** Capturing attention requires instrumenting both `patched_forward` sites at once; with one site the log shows `CAPTURED=0`.
5. **The input frames are resized, not cropped.** The video loader resizes each 854×480 frame to 720×480 (an anisotropic 0.84× stretch of the width), so annotations must be resized the same way. Re-aligning outputs by this stretch leaves an outside-mask difference of 7–12 gray levels, against 19–38 under a center-crop assumption.
6. **Inversion is the only stochastic step, and results depend on the machine.** Editing uses a fixed seed (0) with deterministic kernels and draws no random numbers while denoising; the only stochastic step is the VAE latent sampling in DDIM inversion, so run-to-run variation is measured by repeating inversion with seeds 1 and 2 (`code/seed_repeat/inv_r2.py`). Arms run on different machines are not interchangeable (see the top of this file).

Two implementation details that are not pitfalls of FADE but matter for these scripts: the gate must be applied as a float multiply before FADE's `mask.bool()` (handled by `patch_guider_saig_gate.py`), and DAVIS annotations are palette images, so read raw indices rather than `convert('L')` (handled in `auroc_gid.py`).
