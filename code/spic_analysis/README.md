# SPIC analyses (added in v2.1)

Scripts behind the position-control and multiplicity analyses of the Signal Processing: Image Communication manuscript
(crossover offset with bootstrap interval, leave-one-out / Theil-Sen / permutation checks, map-prior decoupling,
subject-area covariate, exact paired tests with Holm correction, Wan2.1 off-center BH/Holm multiplicity).

They were run cell by cell in an interactive analysis session and are kept as run. They read the per-sequence files
of release v2.0 (the `saig_results_v2.0.tgz` release asset and `data/`) and the tables in `data/spic_analysis/`;
outputs are the CSV files in `data/spic_analysis/` (`saig_crossover_paired_tests.py`: crossover bootstrap, off-center paired tests, Holm; `saig_spic_r7b_analysis.py`: crossover robustness, map-prior decoupling, area covariate). Their plotting cells drew draft figures only; the submitted figures are in `figures/spic/final/`. `CS_WORKDIR` is the working folder of that session (defaults to `.`).
No GPU is needed. Result values of v2.0 are unchanged.
