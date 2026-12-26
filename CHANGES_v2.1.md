# v2.1 (2026-12-26)
Adds the files behind the Signal Processing: Image Communication manuscript. Result values of v2.0 are unchanged.
- data/spic_analysis/: position table over 16 sequences, position dependence, paired tests with Holm correction, Wan off-center multiplicity (BH/Holm), crossover bootstrap and robustness (LOO, Theil-Sen, permutation), map-prior decoupling, subject-area covariate, ID-S vs edit gain.
- code/spic_analysis/: scripts that compute them from the v2.0 per-sequence files.
- figures/spic/: gnuplot scripts + data files for Figures 2-4 and S1-S8, Inkscape SVG sources for Figure 1 and Figure 5 layout.
- figures/spic/final/: the figure files exactly as submitted (Figures 1-5, graphical abstract). Figures 1 and 5 and the graphical abstract were redrawn in Figma from the Inkscape layouts (same panels, frames and numbers; fonts converted to outlines), so `inkscape/` and `gnuplot/graphical_abstract.gp` are the earlier layout sources, not the submitted files. Figures 2-4 are the gnuplot output.
- code/spic_analysis/saig_crossover_paired_tests.py: crossover bootstrap, off-center paired tests and Holm correction; its plotting cells drew early draft figures (`draft_figs/`) that the manuscript does not use.
