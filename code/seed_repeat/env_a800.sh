#!/bin/bash
# Record the run environment -> <OUT>/results_r2/env.txt
V=python; o=<OUT>/results_r2/env.txt; mkdir -p <OUT>/results_r2
{ echo "# env $(date '+%F %T %Z') machine: cloud instance, 1× NVIDIA A800-SXM4-80GB"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  $V -c "import torch,diffusers,transformers,timm,numpy,PIL,sys;print('python',sys.version.split()[0]);print('torch',torch.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version());print('diffusers',diffusers.__version__,'transformers',transformers.__version__,'timm',timm.__version__,'numpy',numpy.__version__,'Pillow',PIL.__version__)"
  echo "FADE $(cd <FADE> && git rev-parse HEAD) + SAIG patch (SAIG_GATE_APPLIED)"
  echo "ffmpeg: $(ffmpeg -version | head -1)"
  echo "Determinism: CUBLAS_WORKSPACE_CONFIG=:4096:8; edit.py use_deterministic() fixes seed=0; inv_r2.py: cudnn.deterministic=True, benchmark=False, use_deterministic_algorithms(True, warn_only=True)"
  echo "Seeds: inversion seed SAIG_INV_SEED (orig = original main-set inversion; 1/2 = torch.manual_seed)"
  echo; echo "## runlog_r2.csv"; cat <OUT>/results_r2/runlog_r2.csv 2>/dev/null
} > $o
$V -m pip freeze > <OUT>/results_r2/pip_freeze.txt
