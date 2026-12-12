"""Inversion wrapper: enable determinism and an optional seed (SAIG_INV_SEED), then run FADE's ddim_inversion.py unchanged.
Without SAIG_INV_SEED no manual_seed is called, so the torch default seed is used, as in the main-set inversion."""
import os, sys, random, runpy
import numpy as np, torch
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
s = os.environ.get("SAIG_INV_SEED")
if s:
    s = int(s); random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
print("INV_SEED", s if s is not None else "torch-default(%d)" % torch.initial_seed(), flush=True)
sys.argv = ["ddim_inversion.py"] + sys.argv[1:]
sys.path.insert(0, os.getcwd())
runpy.run_path("ddim_inversion.py", run_name="__main__")
