#!/bin/bash
# SAIG FREEZE_v3 runner. Usage: bash run_wan.sh   (SMOKE_ONLY=1 for camel only)
set -u
R=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-/workspace/saig_wan/out}; mkdir -p $OUT/logs
PY=${PY:-python}
sha256sum $R/FREEZE_v3.json | tee $OUT/logs/freeze_sha.txt
$PY -c "import torch,diffusers;print('torch',torch.__version__,'diffusers',diffusers.__version__,torch.cuda.get_device_name(0))" | tee $OUT/logs/env.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv >> $OUT/logs/env.txt
SEQS_MAIN="camel bear cows dog elephant flamingo goat rhino"
SEQS_OFF="soccerball car-turn rollerblade crossing soapbox drift-chicane horsejump-high paragliding"
[ "${SMOKE_ONLY:-0}" = "1" ] && SEQS_MAIN="camel" && SEQS_OFF=""
for s in $SEQS_MAIN; do $PY $R/wan_gate.py --seq $s --set main --out $OUT > $OUT/logs/$s.log 2>&1; echo "$s rc=$?"; tail -2 $OUT/logs/$s.log; done
for s in $SEQS_OFF; do $PY $R/wan_gate.py --seq $s --set offcentre --out $OUT > $OUT/logs/$s.log 2>&1; echo "$s rc=$?"; tail -2 $OUT/logs/$s.log; done
$PY $R/wan_summary.py $OUT | tee $OUT/SUMMARY.txt
