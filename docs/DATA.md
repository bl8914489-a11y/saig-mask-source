# Video bundle (released separately)

The repository holds code, protocols, logs, result tables and the g_id arrays (`gid/`).
Rendered videos and the Wan2.1 attention maps are too large for git and are attached to the
GitHub release `v2.0` as one archive. The Zenodo record of release v2.0 archives the repository
itself; the archive below is checked by its SHA-256:

| Item | Value |
|---|---|
| File | `saig_results_v2.0.tgz` |
| Size | 70,055,703 bytes (70.1 MB) |
| SHA-256 | `b8fe587adf1ef66cb2e184d715b69a5ffc58674d443e8f8ed248cf935c7d681c` |

## Contents (exact)

```
saig_results_v2.0/
  SHA256SUMS                    SHA-256 of every file below
  output/   32 videos (CogVideoX-5b + FADE, main runs, 8 sequences:
                       bear camel cows dog elephant flamingo goat rhino)
            b0_<seq>.mp4          B0, external mask, object edit      (8)
            b2_<seq>_style.mp4    B0, external mask, style edit       (8)
            b1_<seq>.mp4          B1-gate, attention gate             (8)
            b1c_<seq>.mp4         B1-center, centered Gaussian prior  (8)
  saig_out/  8 x <seq>_gid.npy     g_id, 13 x 1350 (same as gid/saig_out/ in the repository)
  masks/     9 x gid_<seq>.npy     60 x 90 gate maps incl. gid_center.npy (same as gid/masks/)
  metrics/  10 csv                per-sequence ID-S / Sem-T of the three arms and the gate-metric table
                                  (metrics_<seq>.csv, metrics_all.csv, auroc_gid.csv)
  wan_maps/ 16 x <seq>_maps.npz   Wan2.1-T2V-1.3B read-out maps of the 16 sequences (Table 13)
```

Videos of the revision arms (middle-frame gate, M3/M5/M6, seed repeats, bear rerun) are not in the
bundle; their per-video metrics are in `data/` and `data/posthoc/`, and they can be regenerated with
`code/control_arms/` and `code/seed_repeat/`.

The earlier bundle attached to release v1.5.1 (`saig_results.tgz`) is superseded by this one.

## Check

```bash
sha256sum saig_results_v2.0.tgz
tar xzf saig_results_v2.0.tgz && cd saig_results_v2.0 && sha256sum -c SHA256SUMS
```

## License note

The videos are derived from DAVIS-2017 and are provided for reproducibility only. The DAVIS terms of
use continue to apply to any reuse of the underlying footage; the videos are not relicensed by the MIT
license of this repository.
